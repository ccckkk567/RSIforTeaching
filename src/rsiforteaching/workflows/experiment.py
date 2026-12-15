import shutil
from pathlib import Path

import yaml

from rsiforteaching.attempts import attempt
from rsiforteaching.config import check_ancestors, required, run_dir
from rsiforteaching.data.dataset import export_sft_dataset
from rsiforteaching.evaluation.feedback import diagnostics, summarize_interaction, summarize_sft_data
from rsiforteaching.evaluation.metrics import evaluation, read_evaluation, require_valid_report, summarize
from rsiforteaching.integrations.service import StudentService
from rsiforteaching.integrations.slime import train_student
from rsiforteaching.integrations.teacher_provider import teacher_session
from rsiforteaching.integrations.swanlab import reporting
from rsiforteaching.state import read, update, write
from rsiforteaching.student.harness import require_training_thinking
from rsiforteaching.teacher.skills import snapshot
from rsiforteaching.workflows.learning import TeacherLearning
from rsiforteaching.workflows.sources import resolve_sources, workflow_config


def initialize(root, config):
    root.mkdir(parents=True, exist_ok=True)
    model = required(config["student"], "model_path")
    required(config["benchmark"], "version")
    if not Path(model).is_absolute():
        raise ValueError("student.model_path must be an absolute HF directory")
    if config["rounds"] < 1:
        raise ValueError("rounds must be positive")
    if config["method"] in ("ours", "static_teaching"):
        seed = config.get("teacher", {}).get("seed_skills_dir")
        source = Path(seed) if seed is not None else Path(config["assets"]) / "teacher/seed/skills"
        if seed is not None and (not seed or not source.is_dir() or not any(p.is_file() for p in source.rglob("*"))):
            raise ValueError(f"Expected a nonempty teacher.seed_skills_dir: {seed!r}")
        shutil.copytree(source, snapshot(root, 0), dirs_exist_ok=True)
    (root / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    write(root / "state.json", {"method": config["method"], "student": model, "round": 0, "stage": "baseline",
          "version": 0, "reflections": 0, "consumed_reflections": 0, "consumed_memory": 0, "previous_dev": None})


def scientific_config(config):
    result = config.copy()
    result["learning"] = {"budget_corrections": 2, **config.get("learning", {})}
    result["teacher"] = {"seed_skills_dir": None, "prompt_cache": "legacy", **config.get("teacher", {})}
    for section, fields in (("tracking", ("mode", "project", "workspace")), ("inference", ("startup_timeout",))):
        values = {k: v for k, v in config.get(section, {}).items() if k not in fields}
        if values or section != "tracking":
            result[section] = values
        else:
            result.pop(section, None)
    return result


def open_run(config, resume):
    if config["method"] != "base":
        require_training_thinking(config["student"])
        if config["benchmark"].get("runner") == "appworld":
            required(config["inference"], "python")
            required(config["training"], "slime_path")
            required(config["training"], "python")
    root = run_dir(config)
    if (root / "state.json").exists():
        if not resume:
            raise ValueError(f"Run already exists: {root}. Use --resume or choose another experiment name.")
        saved = workflow_config(root)
        resolve_sources(config, saved)
        if scientific_config(saved) != scientific_config(config):
            raise ValueError("Resume with the saved experiment configuration")
    elif resume:
        raise FileNotFoundError(f"Cannot resume without {root / 'state.json'}")
    else:
        check_ancestors(root, config["output_root"])
        resolve_sources(config)
        initialize(root, config)
    return root


def job_runner(config):
    runner = config.get("benchmark", {}).get("runner", "harbor")
    if runner == "appworld":
        from rsiforteaching.integrations.appworld import run_job
    elif runner == "alfworld":
        from rsiforteaching.integrations.alfworld import run_job
    else:
        from rsiforteaching.integrations.harbor import run_job
    return run_job


async def evaluate_student(root, config, split, n, checkpoint):
    run_job = job_runner(config)
    directory = root / "evaluations" / split / f"{split}-round-{n:03}"
    path = directory / "metrics.json"
    if path.exists():
        result = read_evaluation(path)
        if result["student"] != checkpoint:
            raise ValueError("Existing evaluation used another checkpoint")
        if config["benchmark"].get("runner") != "appworld":
            return result
    reports = await run_job(root, config, split, n)
    result = {**evaluation(reports, checkpoint, benchmark=config["benchmark"], split=split), "split": split, "round": n}
    write(path, result)
    return result


async def run_teaching(root, config, n, service, checkpoint):
    run_job = job_runner(config)
    learning = TeacherLearning(root, config) if config["method"] == "ours" else None
    try:
        if learning:
            learning.recover_reflections(n)
            await learning.recover_pending_evolutions()
        await service.activate(checkpoint)
        reports = await run_job(root, config, "teaching", n, learning)
    except BaseException as error:
        if learning:
            try:
                await learning.drain_pending()
            except BaseException as cleanup_error:
                error.add_note(f"Draining pending teacher work also failed: {cleanup_error!r}")
        raise
    if learning:
        await learning.finish_teaching_round()
    return reports


def advance_round(root, config, n, **fields):
    if n < config["rounds"] and config["method"] != "base":
        update(root, stage="teaching", round=n + 1, **fields)
    else:
        update(root, stage="test" if config.get("evaluation", {}).get("run_test", True) else "done", **fields)


@teacher_session()
async def run_experiment(root, config, stop_after=None, resume_training=False):
    with attempt(root, config):
        for path in root.glob("evaluations/*/*/metrics.json"):
            read_evaluation(path)
        for path in root.glob("rollouts/*/result.json"):
            require_valid_report(read(path))
        with reporting(root, config) as reporter:
            return await _run_stages(root, config, stop_after, resume_training, reporter)


async def _run_stages(root, config, stop_after, resume_training, reporter):
    service = StudentService(root, config)
    try:
        while True:
            state = read(root / "state.json")
            stage, n, current = state["stage"], state["round"], state["student"]
            if stage == "done":
                break
            dataset_path = root / "datasets" / f"round_{n:03}" / "dataset.json"
            checkpoint_path = root / "checkpoints" / f"round_{n:03}" / "checkpoint.json"
            if stage in ("baseline", "dev", "test"):
                await service.activate(current)
            publish_ready = False
            if stage == "baseline":
                await evaluate_student(root, config, "dev", 0, current)
                advance_round(root, config, 0, previous_dev=0)
                publish_ready = True
            elif stage == "teaching":
                reports = await run_teaching(root, config, n, service, current)
                if config["benchmark"].get("runner") in ("alfworld", "appworld"):
                    print(f"Teaching finished: {len(reports)} tasks, {sum(r['task_success'] for r in reports)} successful", flush=True)
                update(root, stage="export")
            elif stage == "export":
                dataset = export_sft_dataset(root, config, n)
                batch = config["training"]["batch"]
                updates = dataset["samples"] // batch * config["training"]["epochs"]
                print(f"SFT: {len(dataset['sources'])} successful tasks, {dataset['samples']} samples, "
                      f"{updates} expected updates", flush=True)
                if not updates:
                    raise ValueError(f"Insufficient successful demonstration steps for batch {batch}")
                update(root, stage="train")
            elif stage == "train":
                await service.stop()
                await train_student(root, config, read(dataset_path), n, resume_training)
                resume_training = False
                update(root, stage="activate")
            elif stage == "activate":
                checkpoint = read(checkpoint_path)["inference_model_path"]
                await service.activate(checkpoint)
                update(root, student=checkpoint, stage="dev")
            elif stage == "dev":
                await evaluate_student(root, config, "dev", n, current)
                if state["method"] == "ours":
                    update(root, stage="feedback")
                else:
                    advance_round(root, config, n, previous_dev=n)
                    publish_ready = True
            elif stage == "feedback":
                def dev(i):
                    return read(root / "evaluations/dev" / f"dev-round-{i:03}" / "metrics.json")
                data = read(dataset_path)
                versions = sorted({s["teacher_version"] for s in data["sources"] if s["teacher_version"] is not None})
                feedback = {"round": n, "before": dev(state["previous_dev"]), "after": dev(n),
                            "training": read(checkpoint_path), "dataset": data, "teacher_versions": versions}
                feedback["teaching_summary"] = {"interaction": summarize_interaction(root, n),
                                                "sft_data": summarize_sft_data(data)}
                if "dev_feedback_case_limit" in config["learning"]:
                    feedback["diagnostics"] = diagnostics(feedback["before"], feedback["after"],
                        config["benchmark"]["splits"]["dev"], config["learning"]["dev_feedback_case_limit"],
                        config["learning"]["dev_feedback_max_chars"])
                write(root / "evaluations/dev" / f"feedback_{n:03}.json", feedback)
                await TeacherLearning(root, config).learn_from_student(feedback)
                advance_round(root, config, n, previous_dev=n)
                publish_ready = True
            elif stage == "test":
                await evaluate_student(root, config, "test", n, current)
                update(root, stage="done")
                publish_ready = True
            else:
                raise ValueError(f"Unknown run stage {stage}")
            if reporter and reporter.enabled and publish_ready:
                reporter.publish(summarize(root), round_no=n, include_round=stage != "test", include_test=stage == "test")
            if stop_after == stage:
                break
    finally:
        await service.stop()
    return read(root / "state.json")
