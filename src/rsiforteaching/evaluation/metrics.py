from collections import Counter, defaultdict
from pathlib import Path

from rsiforteaching.state import read, rows


def verdict(result, benchmark):
    if result.get("reward_valid", False):
        verifier = result.get("verifier_result") or {}
        rewards = verifier.get("rewards") or {}
        reward = rewards.get(benchmark["reward_key"])
        if not isinstance(reward, (int, float)) or reward not in benchmark["valid_rewards"]:
            return None, "unknown_verifier_result"
        passed = reward == benchmark["success_value"]
        return passed, "passed" if passed else "failed"

    error = result.get("exception_info")
    if error:
        name = error.get("exception_type", "")
        timing = result.get("verifier") or {}
        at = error.get("occurred_at")
        in_verifier = (at and timing.get("started_at") and at >= timing["started_at"]
                       and (not timing.get("finished_at") or at <= timing["finished_at"]))
        return None, "verifier_error" if "verif" in name.lower() or in_verifier else "infrastructure_error"
    return None, "unknown_verifier_result"


def require_valid_report(report):
    if report["status"] not in ("passed", "failed") or report.get("task_success") is None:
        raise ValueError(f"Invalid trial {report['task']} ({report['status']}). Start a new run.")


def read_evaluation(path):
    result = read(path)
    counts = result["statuses"]
    if counts.keys() - {"passed", "failed"} or result["total"] != sum(counts.values()) or not result["total"]:
        raise ValueError(f"Invalid evaluation in {path}. Start a new run.")
    return result


def appworld_tasks(benchmark, phase):
    split = "train" if phase == "teaching" else phase
    path = Path(benchmark["splits"][split])
    tasks = [line.strip() for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    if not tasks or len(tasks) != len(set(tasks)):
        raise ValueError(f"Empty or duplicate AppWorld tasks in {path}")
    if any(not t.partition("_")[0].isalnum() or t.partition("_")[2] not in ("1", "2", "3") for t in tasks):
        raise ValueError(f"Invalid AppWorld task IDs in {path}")
    return tasks


def appworld_scores(reports, manifest):
    tasks = [r["task"] for r in reports]
    if not tasks or len(set(tasks)) != len(tasks) or Counter(tasks) != Counter(manifest):
        raise ValueError("AppWorld evaluation must cover the manifest exactly once")
    groups = defaultdict(list)
    for report in reports:
        scenario = report["scenario_id"]
        if report["task"].partition("_")[0] != scenario or report["task_success"] is not (report["status"] == "passed"):
            raise ValueError("Inconsistent AppWorld scenario or verdict")
        groups[scenario].append(report["task_success"])
    if any(len(scores) != 3 for scores in groups.values()):
        raise ValueError("AppWorld metrics require three tasks per scenario")
    # AppWorld 0.1.3.post1 Metric rounds the fraction before the displayed percentage.
    def percent(passed, total):
        return round(100 * round(passed / total, 4), 1)

    return dict(tgc_percent=percent(sum(r["task_success"] for r in reports), len(tasks)),
                sgc_percent=percent(sum(all(scores) for scores in groups.values()), len(groups)),
                scenarios=len(groups))


def evaluation(reports, checkpoint, *, benchmark=None, split=None):
    if not reports:
        raise ValueError("Empty evaluation")
    for report in reports:
        require_valid_report(report)
    statuses = Counter(r["status"] for r in reports)
    result = dict(student=checkpoint, total=len(reports), statuses=dict(statuses),
                  success_rate=statuses["passed"] / len(reports))
    if benchmark and benchmark.get("runner") == "appworld":
        result.update(appworld_scores(reports, appworld_tasks(benchmark, split)))
        result["data_source"] = {"dev": "train_feedback", "test": "test_normal"}.get(split, split)
        if split in ("test", "test_normal", "test_challenge"):
            return result
    result["tasks"] = [{"task": r["task"], "status": r["status"], "result": str(Path(r["directory"]) / "result.json")}
                       for r in reports]
    return result


SOURCES = ("student", "teacher_act", "revise")


def _round(n):
    return {
        "round": n, "student_performance": {"dev": None, "test": None},
        "teaching": dict(total=0, passed=0, failed=0, invalid=0, demonstrations=0),
        "behavior": {"counts": dict.fromkeys(SOURCES, 0), "expert_responses": 0},
        "teacher_evolution": dict(experiences=0, evolutions=0, adopted=0, no_op=0, failed=0, running=0, interrupted=0,
                                  versions_used=Counter()),
        "data": None, "training": None, "usage": {},
    }


def _count(ledger, kind, reply):
    if not reply or "usage" not in reply:
        return
    usage = reply["usage"]
    stats = ledger.setdefault(kind, {"calls": 0})
    stats["calls"] += 1
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "seconds"):
        if usage.get(key) is not None:
            stats[key] = stats.get(key, 0) + usage[key]
    if any(usage.get(k) is None for k in ("prompt_tokens", "completion_tokens")):
        stats["missing_token_usage_calls"] = stats.get("missing_token_usage_calls", 0) + 1


def summarize(root):
    state = read(root / "state.json")
    rounds, usages, actions = {}, {}, Counter()

    def bucket(n):
        if n not in rounds:
            rounds[n] = _round(n)
        return rounds[n]

    def count_log(directory, entry, phase):
        for item in rows(directory / "teaching_log.jsonl"):
            proposal = item.get("proposal")
            _count(usages, "student", proposal)
            continuation = item.get("continuation")
            if continuation and continuation.get("usage"):
                _count(usages, "student", continuation)
            if entry is not None:
                ledger = entry["usage"]
                _count(ledger, "student." + phase, proposal)
                if continuation and continuation.get("usage"):
                    _count(ledger, f"student.{phase}.continuation", continuation)
                if phase == "teaching":
                    for key in ("pre", "post"):
                        _count(ledger, "teacher.teaching", item.get(key))
                    _count(ledger, "teacher.expert", item.get("expert"))

    for directory in (root / "rollouts").glob("*/"):
        if (directory / "failure.json").exists():
            continue
        result_path = directory / "result.json"
        result = read(result_path) if result_path.exists() else {}
        entry = None
        if result.get("phase") == "teaching":
            entry = bucket(result["round"])
            teaching = entry["teaching"]
            teaching["total"] += 1
            status = result["status"]
            teaching[status if status in ("passed", "failed") else "invalid"] += 1
            version = result.get("teacher_version")
            if version is not None and version != "":
                entry["teacher_evolution"]["versions_used"][str(version)] += 1
        count_log(directory, entry, "teaching")
        for event in rows(directory / "trajectory.jsonl"):
            if event["event"] != "decision":
                continue
            source = event["source"]
            if event["accepted"]:
                actions[source] += 1
            if entry is not None and event["accepted"] is not None and not event.get("issue"):
                if source == "expert":
                    entry["behavior"]["expert_responses"] += 1
                elif source in SOURCES:
                    entry["behavior"]["counts"][source] += 1

    evaluations = []
    for batch in sorted((root / "evaluations").glob("*/*/")):
        path = batch / "metrics.json"
        report = read(path) if path.exists() else None
        if report is not None:
            split = report["split"]
            brief = {k: v for k, v in report.items() if k != "tasks"}
            evaluations.append(brief)
            statuses = report["statuses"]
            invalid = report["total"] - statuses.get("passed", 0) - statuses.get("failed", 0)
            bucket(report["round"])["student_performance"][split] = {
                **brief, "invalid": invalid, "metrics_path": str(path)}
        for log in batch.glob("rollouts/*/teaching_log.jsonl"):
            if (log.parent / "failure.json").exists():
                continue
            trial = report
            result_path = log.parent / "result.json"
            if trial is None and result_path.exists():
                trial = read(result_path)
            entry = bucket(trial["round"]) if trial is not None else None
            count_log(log.parent, entry, batch.parent.name)

    logs = root / "logs"
    for path in [logs / "teacher_calls.jsonl", *sorted(logs.glob("attempts/*/teacher_calls.jsonl"))]:
        for call in rows(path):
            _count(usages, "teacher." + call["purpose"], call)
    demo_ids = {}
    teaching_successes = 0
    for demo in rows(root / "demonstrations/index.jsonl"):
        teaching_successes += 1
        demo_ids.setdefault(demo["round"], set()).add(demo["id"])
    for n, ids in demo_ids.items():
        bucket(n)["teaching"]["demonstrations"] = len(ids)

    for experience in rows(root / "memory/experiences.jsonl"):
        bucket(experience["round"])["teacher_evolution"]["experiences"] += 1
    for pattern in ("rollouts/*/reflection.json", "evaluations/dev/learning_*.json"):
        for path in root.glob(pattern):
            reflection = read(path)
            ledger = bucket(reflection["round"])["usage"]
            for attempt in [*reflection.get("previous_attempts", []), reflection]:
                _count(ledger, "teacher.reflection", attempt["call"])
    evolutions = []
    for path in sorted(root.glob("evolution/evolution_*.json")):
        record = read(path)
        entry = bucket(record["round"])
        status = record["status"]
        evolutions.append(status)
        entry["teacher_evolution"]["evolutions"] += 1
        entry["teacher_evolution"][status] += 1
        for attempt in record["attempts"]:
            _count(entry["usage"], "teacher.evolution", attempt)

    samples, training = {}, []
    for path in sorted(root.glob("datasets/*/dataset.json")):
        data = read(path)
        samples[path.parent.name] = data["samples"]
        bucket(data["round"])["data"] = {
            "samples": data["samples"], "pool": data["pool"], "path": data["path"],
            "trajectories": len({s["rollout"] for s in data["sources"]}), "supervised_target_tokens": None}
    for path in sorted(root.glob("checkpoints/*/checkpoint.json")):
        checkpoint = read(path)
        brief = {k: checkpoint[k] for k in ("round", "seconds", "source_student_checkpoint", "inference_model_path")}
        training.append(brief)
        bucket(checkpoint["round"])["training"] = {**brief, "iteration": checkpoint["iteration"]}

    for n, entry in rounds.items():
        teaching = entry["teaching"]
        teaching["success_rate"] = teaching["passed"] / teaching["total"] if teaching["total"] else None
        counts = entry["behavior"]["counts"]
        total = sum(counts.values())
        entry["behavior"]["fractions"] = {key: count / total if total else None for key, count in counts.items()}
        if n == 0:
            entry["complete"] = entry["student_performance"]["dev"] is not None
        else:
            entry["complete"] = n < state["round"] or (n == state["round"] and state["stage"] in ("test", "done"))

    return {"run": str(root), "method": state["method"], "stage": state["stage"], "version": state["version"],
            "teaching_successes": teaching_successes, "actions": dict(actions), "usage": usages,
            "rollout_reflections": state["reflections"], "evolutions": evolutions,
            "sft_samples": samples, "training": training, "evaluations": evaluations,
            "rounds": [rounds[n] for n in sorted(rounds)]}
