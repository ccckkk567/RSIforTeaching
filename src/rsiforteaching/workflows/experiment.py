import shutil
from collections import Counter
from pathlib import Path

import yaml

from rsiforteaching.attempts import attempt
from rsiforteaching.config import (check_ancestors, comparable_config, is_v2, is_v4, is_v6, paired_version, student_first,
                                   paired_protocol, round_teaching, required, run_dir)
from rsiforteaching.evaluation.v2 import behavior, expected_splits, origin as point_origin, reuse
from rsiforteaching.data.dataset import export_sft_dataset
from rsiforteaching.data.expert import expert_data
from rsiforteaching.data.manifests import bind_v2_inputs, manifest_tasks
from rsiforteaching.evaluation.feedback import diagnostics, summarize_interaction, summarize_sft_data
from rsiforteaching.evaluation.metrics import (baseline_brief, evaluation, read_evaluation, require_valid_report,
                                               saved_score, summarize)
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
    if is_v6(config) and config["method"] in ("ours", "static_teaching"):
        from rsiforteaching.teacher.v6 import publish
        publish(root, 0, config["v6_inputs"]["documents"])
    elif student_first(config) and config["method"] in ("ours", "static_teaching"):
        from rsiforteaching.teacher.v5 import publish
        publish(root, 0, config["v5_inputs"]["policy"])
    elif config["method"] in ("ours", "static_teaching"):
        seed = config.get("teacher", {}).get("seed_skills_dir")
        source = Path(seed) if seed is not None else Path(config["assets"]) / "teacher/seed/skills"
        if seed is None and round_teaching(config):
            key = "v4_root" if is_v4(config) else "v2_root"
            source = Path(config["teacher"][key]) / "skills"
        if seed is not None and (not seed or not source.is_dir() or not any(p.is_file() for p in source.rglob("*"))):
            raise ValueError(f"Expected a nonempty teacher.seed_skills_dir: {seed!r}")
        if round_teaching(config):
            for slot, budget in config["learning"]["skills_budget"].items():
                text = (source / slot / "SKILL.md").read_text(encoding="utf8")
                if not text.strip() or len(text) > budget:
                    raise ValueError(f"Invalid initial {slot} skill at {source}")
        shutil.copytree(source, snapshot(root, 0), dirs_exist_ok=True)
    (root / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    skip = config.get("evaluation", {}).get("skip_r0", False)
    stage, first = ("teaching", 1) if skip else ("baseline", 0)
    if paired_protocol(config):
        stage, first = ("test", 0) if config["method"] == "base" else ("teaching", 1)
    if config.get("reuse_v3"):
        stage, first = "test", config["resolved_source"]["student"]["round"]
    write(root / "state.json", {"method": config["method"], "student": model,
          "round": first, "stage": stage,
          "version": 0, "reflections": 0, "consumed_reflections": 0, "consumed_memory": 0, "previous_dev": None})


def scientific_config(config):
    config = comparable_config(config)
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
    skip = config.get("evaluation", {}).get("skip_r0", False)
    if skip and (not is_v2(config) or config["method"] != "expert_sft" or config["evaluation"].get("shared_r0_run")):
        raise ValueError("--skip-r0 requires AppWorld v2 expert_sft without --shared-r0")
    if student_first(config) and config.get("reuse_v3"):
        raise ValueError("Student-first workflows cannot reuse V3")
    if not student_first(config):
        bind_v2_inputs(config)
    if is_v2(config) and config["method"] != "base" and not skip:
        required(config["evaluation"], "shared_r0_run")
    if config.get("reuse_v3"):
        from rsiforteaching.workflows.v4 import bind_v3_source
        bind_v3_source(config)
    elif round_teaching(config) and config["method"] == "expert_sft":
        required(config["training"], "expert_root")
    if config.get("training", {}).get("expert_root") and config["method"] != "expert_sft":
        raise ValueError("Shared demonstrations require expert_sft")
    if config["method"] != "base" and not config.get("reuse_v3"):
        require_training_thinking(config["student"])
        if config["benchmark"].get("runner") in ("appworld", "webshop"):
            required(config["inference"], "python")
            required(config["training"], "slime_path")
            required(config["training"], "python")
    root = run_dir(config)
    if (root / "state.json").exists():
        if not resume:
            raise ValueError(f"Run already exists: {root}. Use --resume or choose another experiment name.")
        saved = workflow_config(root)
        resolve_sources(config, saved)
        if student_first(config):
            bind_v2_inputs(config)
        if scientific_config(saved) != scientific_config(config):
            raise ValueError("Resume with the saved experiment configuration")
    elif resume:
        raise FileNotFoundError(f"Cannot resume without {root / 'state.json'}")
    else:
        check_ancestors(root, config["output_root"])
        resolve_sources(config)
        if student_first(config):
            bind_v2_inputs(config)
        initialize(root, config)
    return root


def job_runner(config):
    runner = config.get("benchmark", {}).get("runner", "harbor")
    if runner in ("appworld", "webshop"):
        from rsiforteaching.integrations.appworld import run_job
    elif runner == "alfworld":
        from rsiforteaching.integrations.alfworld import run_job
    else:
        from rsiforteaching.integrations.harbor import run_job
    return run_job


def shared_score(config, split, checkpoint):
    origin = Path(config["evaluation"]["shared_r0_run"])
    base = comparable_config(workflow_config(origin))
    config = comparable_config(config)
    if base.get("protocol") != config.get("protocol") or is_v2(config) and (
            base["output_root"] != config["output_root"] or split not in ("dev", "official_dev")):
        raise ValueError(f"Wrong Base protocol or root: {origin}")
    if (base["method"] != "base" or read(origin / "state.json")["stage"] not in ("test", "done")
            or any(base.get(key) != config.get(key) for key in
                   ("name", "seed", "student", "benchmark", "interaction", "assets"))
            or base["evaluation"] != {k: v for k, v in config["evaluation"].items() if k != "shared_r0_run"}):
        raise ValueError(f"Incompatible or unfinished shared Base: {origin}")
    path = origin / "evaluations" / split / f"{split}-round-000" / "metrics.json"
    report = saved_score(path, split, 0, checkpoint)
    tasks = manifest_tasks(config["benchmark"], split)
    if report.get("data_source") != config["benchmark"]["data"]["sources"][split]:
        raise ValueError(f"Wrong shared {split} data source")
    if report["total"] != len(tasks) or [t["task"] for t in report["tasks"]] != list(tasks):
        raise ValueError(f"Shared Base does not match {split} manifest")
    for task in report["tasks"]:
        if Path(task["result"]).resolve().parent.parent != path.parent / "rollouts":
            raise ValueError(f"Expected Base rollout for {task['task']}")
        trial = read(task["result"])
        if (trial["task"], trial["student"], trial["phase"], trial["round"], trial["status"]) != (
                task["task"], checkpoint, split, 0, task["status"]):
            raise ValueError(f"Inconsistent shared result: {task['result']}")
    if is_v2(config):
        if report.get("source_kind") != "self" or Path(report["origin_metrics_path"]).resolve() != path.resolve():
            raise ValueError(f"Invalid Base source {path}")
        return dict(report, source_kind="shared_r0", shared_from=str(origin))
    return dict(report, shared_from=str(origin))


async def evaluate_student(root, config, split, n, checkpoint, service=None, *, side=None, tasks=None):
    run_job = job_runner(config)
    label = f"{split}_{side}" if side else split
    directory = root / "evaluations" / label / f"{label}-round-{n:03}"
    path = directory / "metrics.json"
    if (n == 0 and split in ("dev", "official_dev") and "standalone" not in config
            and config.get("evaluation", {}).get("shared_r0_run")):
        result = shared_score(config, split, checkpoint)
        if path.exists():
            if saved_score(path, split, n, checkpoint) != result:
                raise ValueError(f"Conflicting shared evaluation at {path}")
        else:
            write(path, result)
        return result
    if path.exists() and paired_protocol(config):
        result = saved_score(path, label, n, checkpoint)
        if student_first(config):
            expected = tasks if tasks is not None else config[paired_version(config) + "_inputs"]["splits"][split]
            if result["total"] != len(expected) or side and [r["task"] for r in result["tasks"]] != list(expected):
                raise ValueError(f"Wrong WebShop evaluation manifest at {path}")
        return result
    if path.exists():
        result = read_evaluation(path)
        if result["student"] != checkpoint:
            raise ValueError("Existing evaluation used another checkpoint")
        if config["benchmark"].get("runner") != "appworld":
            return result
    if origin := config.get("reuse_v3"):
        from rsiforteaching.evaluation.v2 import metrics_path
        prior = metrics_path(Path(origin), split, n)
        if prior.is_file():
            result = saved_score(prior, split, n, checkpoint)
            if result["total"] != len(config["v4_inputs"]["splits"][split]):
                raise ValueError(f"Wrong V3 test size at {prior}")
            result = dict(result, shared_from=origin)
            write(path, result)
            return result
    if is_v2(config) and "standalone" not in config:
        if path.exists():
            return saved_score(path, split, n, checkpoint)
        if prior := reuse(root, split, n, checkpoint):
            write(path, prior)
            return prior
    if service is not None and round_teaching(config):
        await service.activate(checkpoint)
    options = dict(checkpoint=checkpoint, tasks=tasks, eval_dir=directory) if paired_protocol(config) else {}
    reports = await run_job(root, config, split, n, **options)
    if student_first(config):
        expected = tasks if tasks is not None else config[paired_version(config) + "_inputs"]["splits"][split]
        if [r["task"] for r in reports] != list(expected):
            raise ValueError("Incomplete or reordered WebShop evaluation")
    result = {**evaluation(reports, checkpoint, benchmark=config["benchmark"], split=split), "split": label, "round": n}
    if is_v2(config):
        wins = Counter(r["scenario_id"] for r in reports if r["task_success"])
        result.update(point_origin(root, config, path, n), behavior=behavior(reports, research=True),
                      scenarios_passed=sum(v == 3 for v in wins.values()))
    if n == 0 and config.get("evaluation", {}).get("independent_dev") and split in ("dev", "official_dev"):
        result["diagnostics"] = baseline_brief(reports)
    write(path, result)
    return result


async def run_teaching(root, config, n, service, checkpoint):
    if config.get("training", {}).get("expert_root"):
        info, selected = expert_data(config, n)
        print(f"Shared Expert R{n}: {len(selected)}/{info['total']} successful", flush=True)
        return None
    run_job = job_runner(config)
    learning = TeacherLearning(root, config) if config["method"] == "ours" and not round_teaching(config) else None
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
    if is_v6(config) and n:
        from rsiforteaching.integrations.b1 import retire_v6_state
        retire_v6_state(root, n)


@teacher_session()
async def run_experiment(root, config, stop_after=None, resume_training=False, *, through_round=None):
    with attempt(root, config):
        for path in root.glob("evaluations/*/*/metrics.json"):
            if paired_protocol(config) and config["method"] != "ours" and path.parents[1].name.startswith("dev"):
                continue
            read_evaluation(path)
        for path in root.glob("rollouts/*/result.json"):
            require_valid_report(read(path))
        with reporting(root, config) as reporter:
            return await _run_stages(root, config, stop_after, resume_training, reporter, through_round)


async def _run_stages(root, config, stop_after, resume_training, reporter, through_round=None):
    service = StudentService(root, config)
    paired = paired_protocol(config)
    frozen = round_teaching(config)
    try:
        while True:
            state = read(root / "state.json")
            stage, n, current = state["stage"], state["round"], state["student"]
            if stage == "done":
                break
            if through_round is not None and n > through_round:
                print(f"R{through_round} complete. R{n} not started.", flush=True)
                break
            dataset_path = root / "datasets" / f"round_{n:03}" / "dataset.json"
            checkpoint_path = root / "checkpoints" / f"round_{n:03}" / "checkpoint.json"
            evaluation_config = config.get("evaluation", {})
            dual = evaluation_config.get("independent_dev")
            if not frozen and (stage in ("dev", "test")
                                      or stage == "baseline" and not evaluation_config.get("shared_r0_run")):
                await service.activate(current)
            publish_ready = False
            if stage == "baseline":
                splits = expected_splits(config, 0) if is_v2(config) else (["dev", "official_dev"] if dual else ["dev"])
                for split in splits:
                    if split == "test":
                        continue
                    score = await evaluate_student(root, config, split, 0, current, service)
                    if dual and state["method"] == "base":
                        print(f"R0 {split}: n={score['total']} success={score['success_rate']:.2%} "
                              f"{score['diagnostics']}", flush=True)
                advance_round(root, config, 0, previous_dev=0)
                publish_ready = True
            elif stage == "teaching":
                reports = await run_teaching(root, config, n, service, current)
                if reports is not None and config["benchmark"].get("runner") in ("alfworld", "appworld", "webshop"):
                    print(f"Teaching finished: {len(reports)} tasks, {sum(r['task_success'] for r in reports)} successful", flush=True)
                update(root, stage="export")
            elif stage == "export":
                dataset = export_sft_dataset(root, config, n)
                batch = config["training"]["batch"]
                updates = dataset["samples"] // batch * config["training"]["epochs"]
                print(f"SFT: {len(dataset['sources'])} source trajectories, {dataset['samples']} samples, "
                      f"{updates} expected updates", flush=True)
                if not updates and not frozen:
                    raise ValueError(f"Insufficient successful demonstration steps for batch {batch}")
                update(root, stage="train")
            elif stage == "train":
                await service.stop()
                await train_student(root, config, read(dataset_path), n, resume_training)
                resume_training = False
                update(root, stage="activate")
            elif stage == "activate":
                checkpoint = read(checkpoint_path)["inference_model_path"]
                if not frozen:
                    await service.activate(checkpoint)
                if paired and state["method"] != "ours":
                    advance_round(root, config, n, student=checkpoint)
                    publish_ready = True
                else:
                    update(root, student=checkpoint, stage="feedback" if paired else "dev")
            elif stage == "dev":
                splits = expected_splits(config, n) if is_v2(config) else (["dev", "official_dev"] if dual else ["dev"])
                for split in splits:
                    if split == "test":
                        continue
                    score = await evaluate_student(root, config, split, n, current, service)
                    if dual:
                        print(f"R{n} {split}: n={score['total']} success={score['success_rate']:.2%}", flush=True)
                if state["method"] == "ours":
                    update(root, stage="feedback")
                else:
                    advance_round(root, config, n, previous_dev=n if "dev" in splits else state["previous_dev"])
                    publish_ready = True
            elif stage == "feedback" and frozen:
                replay = False
                if student_first(config):
                    from rsiforteaching.workflows.improvement import event_path, learn
                    replay = event_path(root, n).exists()
                else:
                    from rsiforteaching.workflows.appworld_v2 import learn
                previous = 0 if student_first(config) else state["previous_dev"]
                pair = None
                if paired and not replay:
                    from rsiforteaching.workflows.v4 import round_feedback
                    pair = await round_feedback(root, config, n, read(checkpoint_path), previous,
                                                evaluate_student, service)
                await learn(root, config, n, pair=pair)
                advance_round(root, config, n, previous_dev=previous if paired and not pair else n)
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
                if stop_after == "before_test":
                    print(f"R{n} ready for final Test.", flush=True)
                    break
                for split in evaluation_config.get("final_splits", ["test"]):
                    await evaluate_student(root, config, split, n, current, service)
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
