"""AppWorld v2 planned points and aggregate measurements from executed steps."""
import itertools
from collections import Counter
from pathlib import Path
from statistics import mean, median

from rsiforteaching.state import read, rows


def expected_splits(config, n):
    milestones = config.get("protocol") == "appworld_v3" and config["method"] in ("expert_sft", "static_teaching")
    result = ["dev"] if not milestones or n in (0, 3, 6, 9) else []
    if n in config["evaluation"]["official_dev_rounds"]:
        result.append("official_dev")
    if config["method"] == "base" or n == config["rounds"]:
        result.append("test")
    return result


def metrics_path(root, split, n):
    return root / "evaluations" / split / f"{split}-round-{n:03}/metrics.json"


def origin(root, config, path, n):
    return dict(source_kind="self", origin_run_id=root.relative_to(config["output_root"]).as_posix(),
                origin_round=n, origin_metrics_path=str(path.resolve()))


def reuse(root, split, n, checkpoint):
    from rsiforteaching.evaluation.metrics import saved_score
    if not n or split not in ("dev", "official_dev"):
        return None
    for k in range(n, 0, -1):
        if read(root / f"checkpoints/round_{k:03}/checkpoint.json")["actual_updates"]:
            break
        path = metrics_path(root, split, k-1)
        if path.is_file():
            record = saved_score(path, split, k-1)
            actual = saved_score(Path(record["origin_metrics_path"]), split, record["origin_round"])
            if actual["source_kind"] != "self" or actual["tasks"] != record["tasks"]:
                raise ValueError(f"Invalid evaluation origin {path}")
            return dict(record, source_kind="reused", round=n, student=checkpoint)
    return None


def behavior(reports, *, research=False):
    c = Counter()
    lengths, reasoning = [], []
    for r in reports:
        directory = Path(r["directory"])
        events = list(rows(directory / "trajectory.jsonl"))
        decisions = {e["step_index"]: e for e in events if e["event"] == "decision"}
        executed = [e for e in events if e["event"] == "observation"]
        obs = [e["result"] for e in executed]
        actions = [o["action"].strip() for o in obs]
        errors = [bool(o["execution_error"]) for o in obs]
        longest = max((len(list(g)) for b, g in itertools.groupby(errors) if b), default=0)
        c["recovery_opportunities"] += any(errors[:-1])
        c["longest_error_chain"] = max(c["longest_error_chain"], longest)
        lengths.append(len(obs))
        c.update(tasks=1, steps=len(obs), completed=int(r["agent"]["completed"]),
                 submitted_passed=int(r["agent"]["completed"] and r["task_success"]),
                 passed=int(r["task_success"]), execution_error=sum(errors), ge10_consec_error=int(longest >= 10),
                 repeated_action=int(len(set(actions)) < len(actions)), pairs=max(0, len(obs)-1),
                 consecutive_repeat=sum(a == b for a, b in itertools.pairwise(actions)),
                 errors_with_next=sum(errors[:-1]), error_after_error=sum(a and b for a, b in itertools.pairwise(errors)))
        c[r["agent"]["stop"] + "_stops"] += 1
        for e in executed:
            d = decisions[e["step_index"]]
            reasoning.append(len(d["accepted"].get("reasoning") or ""))
            c[d["source"]] += 1
            if r["task_success"]:
                c["successful_" + d["source"]] += 1
        posts = [x["post"] for x in rows(directory / "teaching_log.jsonl") if "post" in x]
        for kind, name in (("generation_limit", "generation_limit"), ("format", "format_error")):
            c[name] += any(d.get("issue_kind") == kind for d in decisions.values())
            c["draft_" + name] += any((p.get("proposal_issue") or {}).get("kind") == kind for p in posts)
        valid = [p for p in posts if p.get("decision") in ("accept", "revise")]
        c["unassisted_passed"] += int(bool(valid) and r["task_success"] and all(p["decision"] == "accept" for p in valid))
        for p in valid:
            c["post"] += 1
            c["accept"] += p["decision"] == "accept"
            c["post_revise"] += p["decision"] == "revise"
            c["forced_revise"] += p["must_revise"]
            c["optional"] += not p["must_revise"]
            c["autonomous_revise"] += not p["must_revise"] and p["decision"] == "revise"
    metrics = dict(median_steps=median(lengths) if lengths else None,
                   median_reasoning_chars=median(reasoning) if reasoning else None)
    for key in ("success", "completed", "step_limit", "context_limit", "time_limit", "ge10_consec_error",
                "repeated_action", "generation_limit", "format_error", "draft_generation_limit", "draft_format_error",
                "execution_error", "error_after_error", "consecutive_repeat", "accept", "revise", "forced_revise",
                "autonomous_revise", "submission_precision"):
        denom = dict(execution_error="steps", error_after_error="errors_with_next", consecutive_repeat="pairs",
                     accept="post", revise="post", forced_revise="post", autonomous_revise="optional",
                     submission_precision="completed").get(key, "tasks")
        num = dict(success="passed", submission_precision="submitted_passed", revise="post_revise").get(key, key)
        if key in ("step_limit", "context_limit", "time_limit"):
            num += "_stops"
        name = key if key == "submission_precision" else key + "_rate"
        metrics[name] = c[num]/c[denom] if c[denom] else None
        metrics[name + "_counts"] = [c[num], c[denom]]
    metrics["counts"] = dict(c)
    metrics["errors_with_next_tasks"] = c["recovery_opportunities"]
    if research:
        counts = [r["agent"].get("assertion_counts", {}) for r in reports]
        for label in ("all", "no_op_pass", "no_op_fail"):
            records = [x if label == "all" else x.get(label, {}) for x in counts]
            valid = [x["passed"]/x["total"] for x in records if x.get("total")]
            metrics["assertions_" + label] = dict(macro=mean(valid) if valid else None, tasks=len(valid),
                                                  passed=sum(x.get("passed", 0) for x in records),
                                                  total=sum(x.get("total", 0) for x in records))
    return metrics
