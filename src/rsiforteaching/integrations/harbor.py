"""Harbor owns trials, environments and verifier execution."""
from pathlib import Path
from uuid import uuid4

from harbor.agents.base import BaseAgent
from harbor.job import Job
from harbor.models.job.config import JobConfig

from rsiforteaching.data.trajectory import Trajectory
from rsiforteaching.evaluation.metrics import require_valid_report, verdict
from rsiforteaching.integrations.inference import Student
from rsiforteaching.interaction.controller import choose
from rsiforteaching.interaction.rollout import run_rollout
from rsiforteaching.state import append, read, rows, write


class RSIHarborAgent(BaseAgent):
    def __init__(self, logs_dir, *, run_root, phase, output, experiment_config, **kwargs):
        super().__init__(logs_dir=logs_dir, **kwargs)
        self.config = experiment_config
        self.root, self.phase, self.output = Path(run_root), phase, Path(output)

    @staticmethod
    def name():
        return "rsiforteaching"

    def version(self):
        return "0.1.0"

    async def setup(self, environment):
        benchmark = self.config["benchmark"]
        if benchmark["name"] == "swebench-verified" and benchmark.get("git_history_cleanup"):
            from rsiforteaching.integrations.git_cleanup import clean_trial
            print(await clean_trial(environment), flush=True)

    async def run(self, instruction, environment, context):
        config = self.config
        state = read(self.root / "state.json")
        directory = self.output / str(self.context_id)
        mode = config["method"] if self.phase == "teaching" else "base"
        teacher, view = None, None
        if mode != "base":
            from rsiforteaching.teacher.harness import Teacher, teaching_view
            view = teaching_view(self.root, config, mode)
            teacher = Teacher(self.root, config, view, state["round"], self.context_id)
        write(directory / "task.json", {"instruction": instruction, "student": state["student"],
              "teacher_version": view["version"] if view else None,
              "memory_ids": [x["id"] for x in view["history"]] if view else [],
              "memory_after": view["memory_after"] if view else None,
              "memory_through": view["memory_through"] if view else None})
        assets = Path(config["assets"]) / "student/prompts"
        system = "\n".join((assets / name).read_text(encoding="utf-8")
                           for name in ("system.md", config["benchmark"]["prompt"]))
        history = [{"role": "system", "content": system}, {"role": "user", "content": instruction}]
        student = Student(config["student"], state["student"])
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
                          choose_step, Trajectory(directory),
                          format_corrections=config["interaction"].get("format_corrections", 0),
                          tool_output_chars=config["interaction"].get("tool_output_chars", 10000),
                          command_setup=config["benchmark"].get("command_setup"))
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


async def run_job(root, config, phase, round_no, learning=None):
    split = "train" if phase == "teaching" else phase
    tasks = task_paths(config["benchmark"], split)
    batch = f"{phase}-round-{round_no:03}"
    output = root / "rollouts" if phase == "teaching" else root / "evaluations" / phase / batch / "rollouts"
    options = config["teaching" if phase == "teaching" else "evaluation"]
    reports = [read(p) for p in output.glob("*/result.json")]
    reports = [r for r in reports if r["phase"] == phase and r["round"] == round_no]
    for report in reports:
        require_valid_report(report)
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
        if learning:
            saved = read(reflection) if reflection.exists() else {}
            if "experience_ids" not in saved or "experiences" not in saved or "error" in saved:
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
        "agents": [{"import_path": RSIHarborAgent.import_path(), "override_timeout_sec": options["timeout_sec"], "kwargs": {
            "experiment_config": config, "run_root": str(root), "phase": phase, "output": str(output)}}]}))

    aborting = False

    async def ended(event):
        nonlocal aborting
        trial = event.result.model_dump(mode="json")
        directory = output / str(event.trial_id)
        task = read(directory / "task.json") if (directory / "task.json").exists() else {}
        agent = read(directory / "agent.json") if (directory / "agent.json").exists() else {}
        success, status = verdict(trial, config["benchmark"])
        if config["benchmark"].get("git_history_cleanup") and not task:
            # A setup failure precedes run() and must never become a scored model answer.
            success, status = None, "infrastructure_error"
        if agent.get("stop") in ("environment_error", "runtime_error") or (
            agent.get("stop") == "cancelled"
            and any(e.exception_type == "CancelledError" for e in event.result.recorded_exceptions())
        ):
            success, status = None, "infrastructure_error"
        report = {"id": str(event.trial_id), "task": event.task_name, "trial": event.trial_name,
                  "task_path": str(event.config.task.path.resolve()),
                  "phase": phase, "round": round_no, "directory": str(directory),
                  "agent": agent, "task_success": success, "status": status, "verifier": trial["verifier_result"],
                  "exception": trial["exception_info"], "student": task.get("student"),
                  "teacher_version": task.get("teacher_version")}
        if success is None:
            trial_dir = root / "harbor" / job_name / event.trial_name
            write(directory / "failure.json", {**report, "harbor_trial": str(trial_dir)})
            if not aborting:
                aborting = True
                raise RuntimeError(f"Invalid {phase} trial {event.trial_name}: {status}. See {trial_dir}")
            return
        write(directory / "result.json", report)
        reports.append(report)
        after_teaching(report)

    job.on_trial_ended(ended)
    await job.run()
    if len(reports) != len(tasks):
        raise RuntimeError(f"Received {len(reports)} END results for {len(tasks)} tasks. Inspect {root / 'harbor' / batch}")
    return reports
