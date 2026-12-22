"""V4 additions to the existing round workflow. The caller supplies public task fields."""
from pathlib import Path

from rsiforteaching.data.manifests import task_order
from rsiforteaching.evaluation.metrics import saved_score
from rsiforteaching.evaluation.v2 import metrics_path
from rsiforteaching.state import read, write
from .appworld_v2 import checked_call, timeline


async def select_targets(root, cfg, n, report, public_task, teaching_skill):
    """Call after the trajectory has an official outcome, for Static and Ours only."""
    path = Path(report["directory"]) / "learning_selection.json"
    if path.exists():
        return read(path)
    # This view includes the actual response, source and observation. It omits
    # private Post notes and rejected drafts. No independent replay of events.
    run = timeline(report, teaching=False)
    eligible = [s["step"] for s in run["timeline"] if not s["unexecuted"] and s["content"]]
    if eligible:
        body = dict(**public_task, **run, eligible_steps=eligible, skills={"teaching": teaching_skill})

        def check(value):
            # The common decoder has already validated types and required keys.
            steps = set(value["target_steps"])
            if not steps.issubset(eligible):
                raise ValueError("Use only indices from eligible_steps")
            value["target_steps"] = sorted(steps)
            if not value["rationale"].strip():
                raise ValueError("Give a short private reason")
            return value

        value, _ = await checked_call(root, cfg, n, report["id"], "learning_selection", body, check)
    else:
        value = dict(target_steps=[], rationale=None)
    write(path, value)
    return value


async def feedback_pair(training, tasks, previous_after, evaluate):
    """Only called inside Ours. evaluate(side, checkpoint, tasks) returns saved metrics."""
    if not training["actual_updates"]:
        return None
    source = training["source_student_checkpoint"]
    before = previous_after
    if (before is None or before["student"] != source
            or [row["task"] for row in before["tasks"]] != list(tasks)):
        before = await evaluate("before", source, tasks)
    after = await evaluate("after", training["inference_model_path"], tasks)
    for point, checkpoint in ((before, source), (after, training["inference_model_path"])):
        if point["student"] != checkpoint or [row["task"] for row in point["tasks"]] != list(tasks):
            raise ValueError("Feedback checkpoint or task order mismatch")
    return before, after


async def round_feedback(root, cfg, n, training, previous, evaluate_student, service):
    if not training["actual_updates"]:
        return None

    async def evaluate(side, checkpoint, tasks):
        return await evaluate_student(root, cfg, "dev", n, checkpoint, service, side=side, tasks=tasks)

    tasks = task_order(None, cfg, "dev", n)
    prior = saved_score(metrics_path(root, "dev_after", previous), "dev_after", previous) if previous else None
    return await feedback_pair(training, tasks, prior, evaluate)


def bind_v3_source(cfg):
    """Reuse only fixed reference baselines. Keep V3 manifests and results read-only."""
    from .sources import workflow_config, round_finished

    if cfg["protocol"] != "appworld_v4" or cfg["method"] not in ("base", "expert_sft"):
        raise ValueError("Only AppWorld Base and Expert SFT can reuse V3 final results")
    root = Path(cfg["reuse_v3"])
    old = workflow_config(root)
    n = 0 if cfg["method"] == "base" else cfg["rounds"]
    source = {"student": dict(run=str(root), round=n)}
    if (old.get("protocol") != "appworld_v3" or old["method"] != cfg["method"]
            or not round_finished(read(root / "state.json"), n) or cfg.get("source", source) != source):
        raise ValueError(f"Expected a finished matching V3 baseline: {root}")

    def settings(c, inputs):
        student = c["student"]
        result = [c["seed"], c["benchmark"]["version"], inputs["solver"], c["interaction"],
                  c["evaluation"]["max_steps"], c["evaluation"]["timeout_sec"],
                  c["evaluation"]["command_timeout_sec"],
                  {k: student[k] for k in ("variant", "generation", "context_length",
                                           "enable_thinking", "preserve_history_cot")},
                  {k: inputs["splits"][k] for k in cfg["v4_inputs"]["splits"]}]
        if n:
            teacher = c["teacher"]
            result.extend([inputs["rounds"], c["teaching"]["max_steps"], teacher["model"], teacher["provider"],
                           teacher["stages"]["expert"], teacher["expert_format"],
                           {k: v for k, v in c["training"].items()
                            if k not in ("expert_root", "slime_path", "python")}])
        return result

    if settings(old, old["v2_inputs"]) != settings(cfg, cfg["v4_inputs"]):
        raise ValueError(f"Incompatible V3 data, solver or training settings: {root}")
    cfg["source"] = source
