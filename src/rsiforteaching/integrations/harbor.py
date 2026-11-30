"""Harbor owns trials, environments and verifier execution."""
from pathlib import Path
from uuid import uuid4

import yaml
from harbor.agents.base import BaseAgent
from harbor.job import Job
from harbor.models.job.config import JobConfig

from rsiforteaching.data.trajectory import Trajectory
from rsiforteaching.integrations.inference import Student
from rsiforteaching.interaction.controller import choose
from rsiforteaching.interaction.rollout import run_rollout
from rsiforteaching.state import append, read, rows, write


class RSIHarborAgent(BaseAgent):
    def __init__(self, logs_dir, *, run_root, phase, output, **kwargs):
        super().__init__(logs_dir=logs_dir, **kwargs)
        self.root, self.phase, self.output = Path(run_root), phase, Path(output)

    @staticmethod
    def name():
        return "rsiforteaching"

    def version(self):
        return "0.1.0"

    async def setup(self, environment):
        """This host-side agent requires no task-container installation."""

    async def run(self, instruction, environment, context):
        config = yaml.safe_load((self.root / "config.yaml").read_text(encoding="utf-8"))
        state = read(self.root / "state.json")
        directory = self.output / str(self.context_id)
        mode = config["method"] if self.phase == "teaching" else "base"
        teacher, view = None, None
        if mode != "base":
            from rsiforteaching.teacher.harness import Teacher, teaching_view
            view = teaching_view(self.root, config, mode)
            teacher = Teacher(self.root, config, view)
        write(directory / "task.json", {"instruction": instruction, "student": state["student"],
              "teacher_version": view["version"] if view else None,
              "memory_ids": [x["id"] for x in view["history"]] if view else [],
              "memory_through": view["memory_through"] if view else None})
        assets = Path(config["assets"]) / "student/prompts"
        system = "\n".join((assets / name).read_text(encoding="utf-8")
                           for name in ("system.md", config["benchmark"]["prompt"]))
        history = [{"role": "system", "content": system}, {"role": "user", "content": instruction}]
        student = Student(config["student"])
        async def choose_step(request):
            selected = await choose(mode, request, student, teacher)
            calls = [selected.proposal.model_dump()] if selected.proposal else []
            calls.extend(value for value in selected.private.values() if isinstance(value, dict) and "usage" in value)
            for call in calls:
                for key, attr in (("prompt_tokens", "n_input_tokens"), ("completion_tokens", "n_output_tokens")):
                    if key in call["usage"]:
                        setattr(context, attr, (getattr(context, attr) or 0) + call["usage"][key])
            return selected
        limits = config["teaching" if self.phase == "teaching" else "evaluation"]
        await run_rollout(history, config["student"], state["student"], limits, environment,
                          choose_step, Trajectory(directory))
        context.metadata = read(directory / "agent.json")


def task_paths(benchmark, split):
    all_splits = {}
    for name, manifest in benchmark["splits"].items():
        if not manifest:
            continue
        file = Path(manifest)
        if not file.is_absolute():
            raise ValueError("Set absolute split manifest paths")
        names = [line.strip() for line in file.read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
        paths = [(file.parent / p).resolve() for p in names]
        if len(set(paths)) != len(paths) or any(set(paths).intersection(v) for v in all_splits.values()):
            raise ValueError("Duplicate task in or across split manifests")
        all_splits[name] = paths
    tasks = all_splits.get(split, [])
    if not tasks or any(not (p / "task.toml").is_file() for p in tasks):
        raise ValueError(f"Configure a nonempty {split} manifest of Harbor task directories")
    return tasks


def verdict(result, benchmark):
    verifier = result.get("verifier_result")
    rewards = (verifier or {}).get("rewards") or {}
    error = result.get("exception_info")
    if error:
        name = error.get("exception_type", "")
        timing = result.get("verifier") or {}
        at = error.get("occurred_at")
        in_verifier = (at and timing.get("started_at") and at >= timing["started_at"]
                       and (not timing.get("finished_at") or at <= timing["finished_at"]))
        return None, "verifier_error" if "verif" in name.lower() or in_verifier else "infrastructure_error"
    reward = rewards.get(benchmark["reward_key"])
    if not isinstance(reward, (int, float)) or reward not in benchmark["valid_rewards"]:
        return None, "unknown_verifier_result"
    passed = reward == benchmark["success_value"]
    return passed, "passed" if passed else "failed"


async def run_job(root, config, phase, round_no, learning=None):
    split = "train" if phase == "teaching" else phase
    tasks = task_paths(config["benchmark"], split)
    batch = f"{phase}-round-{round_no:03}"
    output = root / "rollouts" if phase == "teaching" else root / "evaluations" / phase / batch / "rollouts"
    options = config["teaching" if phase == "teaching" else "evaluation"]
    reports = [read(p) for p in output.glob("*/result.json")]
    reports = [r for r in reports if r["phase"] == phase and r["round"] == round_no]
    completed = {r["task_path"] for r in reports}
    if not completed.issubset({str(p) for p in tasks}) or len(completed) != len(reports):
        raise ValueError("Saved trial results disagree with the task manifest")
    indexed = {r["id"] for r in rows(root / "demonstrations/index.jsonl")}

    def after_teaching(report):
        directory = Path(report["directory"])
        if phase != "teaching" or not (directory / "trajectory.jsonl").exists():
            return
        if report["task_success"] is True and report["id"] not in indexed:
            append(root / "demonstrations/index.jsonl", report)
            indexed.add(report["id"])
        reflection = directory / "reflection.json"
        if learning and (not reflection.exists() or "experience_ids" not in read(reflection)):
            learning.submit_reflection(report)

    for report in reports:
        after_teaching(report)
    remaining = [p for p in tasks if str(p) not in completed]
    if not remaining:
        return reports
    if not any(config["benchmark"]["environment"].get(k) for k in ("type", "import_path")):
        raise ValueError("Configure benchmark.environment.type or import_path")
    job_name = batch if not (root / "harbor" / batch).exists() else f"{batch}-{uuid4().hex[:8]}"
    job = await Job.create(JobConfig.model_validate({
        "jobs_dir": root / "harbor", "job_name": job_name, "tasks": [{"path": p} for p in remaining],
        "environment": config["benchmark"]["environment"], "n_concurrent_trials": options["concurrency"],
        "agents": [{"import_path": RSIHarborAgent.import_path(), "kwargs": {
            "run_root": str(root), "phase": phase, "output": str(output)}}]}))

    async def ended(event):
        trial = event.result.model_dump(mode="json")
        directory = output / str(event.trial_id)
        task = read(directory / "task.json") if (directory / "task.json").exists() else {}
        agent = read(directory / "agent.json") if (directory / "agent.json").exists() else {}
        success, status = verdict(trial, config["benchmark"])
        report = {"id": str(event.trial_id), "task": event.task_name, "trial": event.trial_name,
                  "task_path": str(event.config.task.path.resolve()),
                  "phase": phase, "round": round_no, "directory": str(directory),
                  "agent": agent, "task_success": success, "status": status, "verifier": trial["verifier_result"],
                  "exception": trial["exception_info"], "student": task.get("student"),
                  "teacher_version": task.get("teacher_version")}
        write(directory / "result.json", report)
        reports.append(report)
        after_teaching(report)

    job.on_trial_ended(ended)
    await job.run()
    if len(reports) != len(tasks):
        raise RuntimeError(f"Received {len(reports)} END results for {len(tasks)} tasks. Inspect {root / 'harbor' / batch}")
    return reports
