"""ALFWorld 0.4.2 native TextWorld runner."""
import asyncio
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from uuid import uuid4

from rsiforteaching.data.trajectory import Trajectory
from rsiforteaching.evaluation.metrics import require_valid_report
from rsiforteaching.integrations.inference import Student
from rsiforteaching.interaction.alfworld_rollout import run_rollout
from rsiforteaching.interaction.controller import choose
from rsiforteaching.state import append, read, rows, write
from rsiforteaching.teacher.harness import Teacher, teaching_view
from rsiforteaching.teacher.memory import Memory
from rsiforteaching.teacher.skills import load_skills


def environment(game, limit):
    import textworld.gym
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

    infos = textworld.EnvInfos(won=True, extras=["gamefile"])
    env_id = textworld.gym.register_games([str(game)], infos, batch_size=1, asynchronous=False,
        max_episode_steps=limit, wrappers=[AlfredDemangler(shuffle=False), AlfredInfos])
    return textworld.gym.make(env_id)


# Fast Downward's PDDL translator mutates process-wide argv, stdout and options.
# Each episode owns a spawned worker. Teacher and model clients stay in the parent.
_native = None


def _reset(game, limit):
    global _native
    _native = environment(game, limit)
    observations, _ = _native.reset()
    return observations[0]


def _step(actions):
    observations, scores, dones, infos = _native.step(actions)
    return observations, scores, dones, {"won": infos["won"]}


def _close():
    if _native is not None:
        _native.close()


async def trial(root, output, config, phase, n, task, game, view):
    limits = config["teaching" if phase == "teaching" else "evaluation"]
    uid = uuid4().hex
    directory = output / uid
    checkpoint = read(root / "state.json")["student"]
    report = dict(id=uid, trial=uid, runner="alfworld", task=task, task_path=str(game), phase=phase,
                  round=n, directory=str(directory), student=checkpoint, teacher_version=view["version"] if view else None)
    pool = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
    loop = asyncio.get_running_loop()
    try:
        try:
            initial = await loop.run_in_executor(pool, _reset, game, limits["max_steps"])
            write(directory / "task.json", dict(task_id=task, instruction=initial, student=checkpoint,
                  teacher_version=report["teacher_version"], memory_after=view["memory_after"] if view else None,
                  memory_through=view["memory_through"] if view else None,
                  memory_ids=[e["id"] for e in view["history"]] if view else []))
            prompts = Path(config["assets"]) / "student/prompts"
            system = "\n".join((prompts / p).read_text(encoding="utf8") for p in ("system.md", config["benchmark"]["prompt"]))
            history = [dict(role="system", content=system), dict(role="user", content=initial)]
            student = Student(config["student"], checkpoint)
            teacher = Teacher(root, config, view, n, uid) if view else None
            mode = config["method"] if view else "base"
            agent = await run_rollout(history, config["student"], checkpoint, limits,
                lambda actions: loop.run_in_executor(pool, _step, actions),
                lambda request: choose(mode, request, student, teacher), Trajectory(directory))
        finally:
            try:
                await loop.run_in_executor(pool, _close)
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
    except (Exception, asyncio.CancelledError) as error:
        write(directory / "failure.json", {**report, "exception": repr(error)})
        raise
    write(directory / "agent.json", agent)
    report.update(task_success=agent["won"], status="passed" if agent["won"] else "failed", agent=agent)
    write(directory / "result.json", report)
    return report


def batch_view(root, config, n, i, tasks):
    path = root / "batches" / f"round-{n:03}-batch-{i:03}.json"
    if not path.exists():
        view = teaching_view(root, config, config["method"])
        write(path, dict(batch=i, tasks=tasks, teacher_version=view["version"],
                         memory_after=view["memory_after"], memory_through=view["memory_through"]))
        return view
    saved = read(path)
    if saved["tasks"] != tasks:
        raise ValueError(f"Task list changed for {path}")
    after = saved.get("memory_after", 0)
    version, through = saved["teacher_version"], saved["memory_through"]
    return dict(version=version, skills=load_skills(root, version) if version is not None else {},
                memory_after=after, memory_through=through,
                history=Memory(root).history(through, config["learning"]["history_chars"], after=after))


async def run_job(root, config, phase, round_no, learning=None):
    teaching = phase == "teaching"
    bench = config["benchmark"]
    split = "train" if teaching else phase
    prefix = "train" if teaching else "valid_seen"
    manifest = Path(bench["splits"][split])
    data = Path(bench["data_root"]).resolve()
    tasks = {}
    for entry in manifest.read_text(encoding="utf8").splitlines():
        p = Path(entry)
        game = (data / p).resolve(strict=True)
        if not game.is_relative_to(data / prefix) or p.name != "game.tw-pddl" or p != game.relative_to(data):
            raise ValueError(f"Invalid ALFWorld game in {manifest}: {entry}")
        key = p.parent.as_posix()
        if key in tasks:
            raise ValueError(f"Duplicate task {key}")
        tasks[key] = game
    if len(tasks) != (64 if teaching else 32):
        raise ValueError(f"Unexpected pilot manifest size: {len(tasks)}")
    output = root / "rollouts" if teaching else root / "evaluations" / phase / f"{phase}-round-{round_no:03}" / "rollouts"
    completed = {}
    for path in output.glob("*/result.json"):
        r = read(path)
        if (r["phase"], r["round"]) == (phase, round_no):
            require_valid_report(r)
            if r["task"] in completed or r["task_path"] != str(tasks[r["task"]]):
                raise ValueError(f"Inconsistent saved result {path}")
            completed[r["task"]] = r
    indexed = {r["id"] for r in rows(root / "demonstrations/index.jsonl")}
    capacity = asyncio.Semaphore(config["teaching" if teaching else "evaluation"]["concurrency"])

    async def collect(task, view):
        async with capacity:
            if task not in completed:
                completed[task] = await trial(root, output, config, phase, round_no, task, tasks[task], view)
            r = completed[task]
            if teaching and r["task_success"] and r["id"] not in indexed:
                append(root / "demonstrations/index.jsonl", r)
                indexed.add(r["id"])
            reflection = Path(r["directory"]) / "reflection.json"
            if learning and (not reflection.exists() or "experience_ids" not in read(reflection)):
                learning.submit_reflection(r)

    size = config["learning"]["batch"] if teaching else len(tasks)
    order = list(tasks)
    for start in range(0, len(tasks), size):
        group = order[start:start + size]
        view = batch_view(root, config, round_no, start // size + 1, group) if teaching else None
        async with asyncio.TaskGroup() as tg:
            for task in group:
                tg.create_task(collect(task, view))
        if learning:
            await learning.drain_pending()
    return [completed[key] for key in order]
