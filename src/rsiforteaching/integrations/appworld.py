"""Shared text-task scheduling and the isolated AppWorld worker."""
import asyncio
import json
import logging
import os
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from uuid import uuid4

from rsiforteaching.config import is_v4, is_v6, paired_version, student_first, paired_protocol, round_teaching
from rsiforteaching.teacher.appworld_v2 import frozen, select
from rsiforteaching.data.manifests import manifest_tasks, task_order
from rsiforteaching.data.trajectory import Trajectory
from rsiforteaching.evaluation.metrics import require_valid_report
from rsiforteaching.integrations.alfworld import batch_view
from rsiforteaching.integrations.inference import Student
from rsiforteaching.interaction.appworld_rollout import run_rollout
from rsiforteaching.interaction.controller import choose
from rsiforteaching.state import append, read, rows, write
from rsiforteaching.teacher.harness import Teacher


def task_context(report):
    """Whitelist public fields separately from metadata stored in task.json."""
    task = read(Path(report["directory"]) / "task.json")
    if report.get("runner") == "webshop":
        return dict(initial_observation=task["initial_observation"]), []
    supervisor = task["supervisor"]
    public = dict(task_instruction=task["instruction"], public_context=dict(supervisor=supervisor))
    name = " ".join(str(supervisor.get(k) or "") for k in ("first_name", "last_name")).strip()
    return public, [*supervisor.values(), name, report["task"]]


class WorkerStepError(RuntimeError):
    """A step lost its worker pipe. Only session cleanup can confirm exit."""

    def __init__(self, directory, reason):
        super().__init__(f"Worker disconnected during step ({reason}), see {directory / 'worker.log'}")
        self.directory = directory
        self.reaped_returncode = None


async def _reap_worker(proc, directory, *, failure):
    """One bounded cleanup pass for this trial's direct child."""
    async def wait(seconds):
        if proc.returncode is None:
            try:
                async with asyncio.timeout(seconds):
                    await proc.wait()
            except TimeoutError:
                # The child can exit while wait() is still waiting for pipe EOF.
                pass

    if failure is not None:
        await wait(10)
    allowed = {0}
    actions = []
    for action, send, codes in (("terminate", proc.terminate, (-15, 143)), ("kill", proc.kill, (-9,))):
        if proc.returncode is not None:
            break
        try:
            send()
        except ProcessLookupError:
            pass
        else:
            actions.append(action)
            allowed.update(codes)
        await wait(5)
    # A lost step has no score to keep. A crashed child can exit nonzero
    # just before or just after EOF, and in either case it has exited.
    if proc.returncode is None or (not isinstance(failure, WorkerStepError) and proc.returncode not in allowed):
        raise RuntimeError(f"AppWorld process_exit rc={proc.returncode} actions={actions}, see {directory / 'worker.log'}")
    return ",".join(actions) or "none"


@asynccontextmanager
async def session(config, directory):
    repo = Path(config["project"])
    world = (directory / "world").resolve()
    world.mkdir(parents=True)
    env = {key: os.environ[key] for key in
           ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "LD_LIBRARY_PATH") if key in os.environ}
    env.update(WORK=os.environ["WORK"], IMAGE=os.environ["IMAGE"], REPO=str(repo),
               APPWORLD_ROOT=config["benchmark"]["data_root"])
    with (directory / "worker.log").open("ab") as log:
        proc = await asyncio.create_subprocess_exec(
            "bash", str(repo / "scripts/appworld/worker.sh"), str(world), cwd=repo, env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log, limit=1024 * 1024)

        async def request(op, **fields):
            payload = (json.dumps(dict(op=op, **fields), allow_nan=False) + "\n").encode()
            try:
                proc.stdin.write(payload)
                await proc.stdin.drain()
                line = await proc.stdout.readline()
            except (BrokenPipeError, ConnectionResetError) as error:
                if op == "step":
                    raise WorkerStepError(directory, repr(error)) from error
                raise
            if not line:
                if op == "step":
                    raise WorkerStepError(directory, "EOF")
                raise RuntimeError(f"Worker exited during {op}, see {directory / 'worker.log'}")
            reply = json.loads(line)
            if reply.pop("op") != op:
                raise ValueError(f"Unexpected worker reply during {op}")
            return reply

        failure = stage = None
        stdin_closed = exit_timeout = False
        try:
            yield request
            stage = "close_ack"
            async with asyncio.timeout(30):
                await request("close")
            stage = "process_exit"
            proc.stdin.close()
            stdin_closed = True
            if proc.returncode is None:
                try:
                    async with asyncio.timeout(60):
                        await proc.wait()
                except TimeoutError:
                    exit_timeout = True
                    timeout_rc = proc.returncode
            if not exit_timeout and proc.returncode != 0:
                raise RuntimeError(f"AppWorld process_exit rc={proc.returncode}, see {directory / 'worker.log'}")
        except BaseException as error:
            failure = error
            raise
        finally:
            cleanup_ok = True
            if not stdin_closed:
                try:
                    proc.stdin.close()
                except Exception as error:
                    cleanup_ok = False
                    failure.add_note(f"Closing worker stdin failed: {error!r}")
            if exit_timeout or (failure is not None and proc.returncode is None):
                # Shield just the remaining bounded waits. Cancellation must
                # propagate after this same cleanup task, never restart it.
                cleanup = asyncio.create_task(_reap_worker(proc, directory, failure=failure))
                try:
                    actions = await asyncio.shield(cleanup)
                except asyncio.CancelledError as cancelled:
                    try:
                        await cleanup
                    except (Exception, asyncio.CancelledError) as error:
                        cancelled.add_note(f"Worker cleanup failed: {error!r}")
                    raise
                except Exception as error:
                    if failure is None:
                        error.add_note(f"AppWorld process_exit rc={proc.returncode}, see {directory / 'worker.log'}")
                        raise
                    cleanup_ok = False
                    failure.add_note(f"Worker cleanup failed: {error!r}")
                else:
                    if exit_timeout:
                        logging.getLogger(__name__).warning(
                            "appworld_worker_exit_timeout rollout_id=%s pid=%s timeout_rc=%s actions=%s final_rc=%s",
                            directory.name, proc.pid, timeout_rc, actions, proc.returncode)
            if isinstance(failure, WorkerStepError) and cleanup_ok:
                failure.reaped_returncode = proc.returncode
            if failure is not None and stage:
                failure.add_note(f"AppWorld {stage} rc={proc.returncode}, see {directory / 'worker.log'}")


async def trial(root, output, config, phase, n, task, checkpoint, view, *, worker_session=None, uid=None):
    uid = uid or uuid4().hex
    directory = output / uid
    limits = config["teaching" if phase == "teaching" else "evaluation"]
    runner = config["benchmark"]["runner"]
    report = dict(id=uid, trial=uid, runner=runner, task=task, phase=phase, round=n,
                  directory=str(directory), student=checkpoint, teacher_version=view["version"] if view else None)
    try:
        async with (worker_session or session)(config, directory) as worker:
            if student_first(config) and phase == "teaching":
                from rsiforteaching.interaction.intervention import teach
                student = None if config["method"] == "expert_sft" else Student(config["student"], checkpoint)
                teacher = None if config["method"] == "self_training" else Teacher(root, config, view, n, uid)
                agent = await teach(report, config, worker, student, teacher)
            else:
                agent = await text_trial(root, config, phase, n, task, checkpoint, view, worker, report, directory, limits)
            if type(agent["success"]) is not bool:
                raise ValueError("Missing environment verdict")
        if not student_first(config) or not (directory / "agent.json").exists():
            write(directory / "agent.json", agent)
        report.update(task_success=agent["success"], status="passed" if agent["success"] else "failed", agent=agent)
        write(directory / "result.json", report)
    except (Exception, asyncio.CancelledError) as error:
        write(directory / "failure.json", {**report, "exception": repr(error)})
        raise
    return report


async def text_trial(root, config, phase, n, task, checkpoint, view, worker, report, directory, limits):
    runner, uid = report["runner"], report["id"]
    if runner == "webshop":
        public = await worker("start", task_id=task)
        first = public["initial_observation"]
    else:
        public = await worker("start", task_id=task, trial=uid, max_steps=limits["max_steps"],
                              command_timeout_sec=limits["command_timeout_sec"],
                              output_chars=config["interaction"]["tool_output_chars"])
        report["scenario_id"] = public.pop("scenario_id")
        if report["scenario_id"] != task.split("_")[0]:
            raise ValueError("Worker returned the wrong scenario")
        if not isinstance(public["instruction"], str) or not isinstance(public["supervisor"], dict):
            raise ValueError("Invalid AppWorld task description")
        first = json.dumps(public, ensure_ascii=False)
    write(directory / "task.json", dict(task_id=task, **public, student=checkpoint,
          teacher_version=report["teacher_version"], memory_after=view["memory_after"] if view else None,
          memory_through=view["memory_through"] if view else None,
          memory_ids=[e["id"] for e in view["history"]] if view else []))
    prompts = Path(config["assets"]) / "student/prompts"
    system = ("\n".join(config[paired_version(config) + "_inputs"]["solver"]) if student_first(config) else
              "\n".join((prompts / p).read_text(encoding="utf8") for p in ("system.md", config["benchmark"]["prompt"])))
    bound = config.get("v4_inputs") or config.get("v2_inputs")
    if bound and system != "\n".join(bound["solver"]):
        raise ValueError("Student instructions changed after initialization")
    history = [dict(role="system", content=system), dict(role="user", content=first)]
    mode = config["method"] if view else "base"
    student = None if mode == "expert_sft" else Student(config["student"], checkpoint)
    teacher = Teacher(root, config, view, n, uid) if view else None
    # A context stop can precede the first decision.
    for name in ("trajectory.jsonl", "teaching_log.jsonl"):
        (directory / name).touch()
    async def decide(request, *budget):
        if budget:
            return await select(request, student, teacher, *budget)
        return await choose(mode, request, student, teacher)

    return await run_rollout(history, config, checkpoint, phase, decide, worker, Trajectory(directory))


async def run_job(root, config, phase, round_no, learning=None, *, checkpoint=None, tasks=None, eval_dir=None):
    teaching = phase == "teaching"
    if not teaching or config["method"] != "ours":
        learning = None
    if tasks is None:
        manifest = None if paired_protocol(config) else manifest_tasks(config["benchmark"], phase)
        tasks = task_order(manifest, config, phase, round_no)
    checkpoint = checkpoint or read(root / "state.json")["student"]
    eval_dir = eval_dir or root / "evaluations" / phase / f"{phase}-round-{round_no:03}"
    output = (root if teaching else eval_dir) / "rollouts"
    interactive = teaching and student_first(config) and config["method"] in ("ours", "static_teaching")
    ids = {}
    if interactive or teaching and is_v6(config):
        ids = {task: f"r{round_no:03}t{i:03}" for i, task in enumerate(tasks, 1)}
    completed = {}
    for path in output.glob("*/result.json"):
        r = read(path)
        if (r["phase"], r["round"]) != (phase, round_no):
            if path.parent.name in ids.values():
                raise ValueError(f"Unexpected task identity at {path}")
            continue
        require_valid_report(r)
        if (r["student"] != checkpoint or r["task"] not in tasks or r["task"] in completed
                or r["task_success"] is not (r["status"] == "passed") or r["id"] != path.parent.name):
            raise ValueError(f"Inconsistent saved result at {path}")
        if student_first(config):
            if (Path(r["directory"]) != path.parent or r["agent"]["success"] is not r["task_success"]
                    or ids and ids[r["task"]] != r["id"]
                    or interactive and not is_v6(config) and r["task_success"] is not (
                        r["student_success"] or r["demo_success"])):
                raise ValueError(f"Inconsistent WebShop result at {path}")
            if is_v6(config) and teaching and config["method"] != "expert_sft":
                valid = (r["student_success"] if config["method"] == "self_training" else
                         r["decision"] == "retain" and r["student_success"] or r["demo_success"] is True)
                if r["task_success"] != valid:
                    raise ValueError(f"Inconsistent V6 admission at {path}")
            if not teaching and r["teacher_version"] is not None:
                raise ValueError(f"Expected independent evaluation at {path}")
        completed[r["task"]] = r

    index = root / "demonstrations/index.jsonl"
    indexed = {r["id"] for r in rows(index)} if teaching else set()
    concurrency = config["teaching" if teaching else "evaluation"]["concurrency"]
    capacity = asyncio.Semaphore(concurrency)
    options = {}

    async def collect(task, view):
        async with capacity:
            if task not in completed:
                try:
                    trial_options = dict(options, uid=ids[task]) if ids else options
                    completed[task] = await trial(root, output, config, phase, round_no, task, checkpoint,
                                                  view, **trial_options)
                except WorkerStepError as error:
                    if error.reaped_returncode is None:
                        raise
                    failures.append(f"{error.directory} (rc={error.reaped_returncode})")
                    return
            r = completed[task]
            if student_first(config):
                (output / r["id"] / "failure.json").unlink(missing_ok=True)
            if teaching and is_v4(config) and config["method"] in ("static_teaching", "ours"):
                from rsiforteaching.workflows.v4 import select_targets
                public, _ = task_context(r)
                await select_targets(root, config, round_no, r, public, view["skills"]["teaching"])
            eligible = r["demo_success"] if interactive and not is_v6(config) else r["task_success"]
            if teaching and eligible and r["id"] not in indexed:
                append(index, r)
                indexed.add(r["id"])
            if learning:
                reflection = Path(r["directory"]) / "reflection.json"
                if not reflection.exists() or "experience_ids" not in read(reflection):
                    learning.submit_reflection(r)

    per_round = teaching and round_teaching(config)
    if per_round:
        learning = None
        if is_v6(config):
            from rsiforteaching.teacher import v6
            view = v6.frozen(root, config, round_no)
        elif student_first(config):
            from rsiforteaching.teacher import v5
            view = v5.frozen(root, config, round_no)
        else:
            view = frozen(root, config["method"], round_no)
        if any(r["teacher_version"] != view["version"] for r in completed.values()):
            raise ValueError("Mismatched frozen teacher")
    size = config["learning"]["batch"] if teaching and not per_round else len(tasks)
    for start in range(0, len(tasks), size):
        group = tasks[start:start + size]
        failures = []
        if not per_round:
            view = batch_view(root, config, round_no, start // size + 1, group) if teaching else None
        async with AsyncExitStack() as stack, asyncio.TaskGroup() as tg:
            if config["benchmark"]["runner"] == "webshop":
                from rsiforteaching.integrations.webshop import pool
                options["worker_session"] = pool(concurrency, stack)
            for task in group:
                tg.create_task(collect(task, view))
        if learning:
            await learning.drain_pending()
        missing = sum(task not in completed for task in group)
        if missing:
            raise RuntimeError(
                f"Incomplete {phase} round {round_no}: {missing}/{len(group)} missing results. "
                f"Failed rollouts: {', '.join(failures)}. Check worker.log and resume the same run.")
    return [completed[task] for task in tasks]
