from collections import Counter, defaultdict
from pathlib import Path

import yaml

from rsiforteaching.config import is_v2, is_v6, student_first, paired_protocol
from rsiforteaching.state import read, rows
from rsiforteaching.workflows.sources import record_teacher_version, round_finished, student_at, teacher_at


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


def saved_score(path, split, n, checkpoint=None):
    report = read_evaluation(path)
    if (report["split"] != split or report["round"] != n or not 0 <= report["success_rate"] <= 1
            or checkpoint is not None and checkpoint != report["student"]):
        raise ValueError(f"Inconsistent evaluation in {path}")
    return report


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


def baseline_brief(reports):
    counts = Counter()
    for report in reports:
        decisions, actions = [], []
        for event in rows(Path(report["directory"]) / "trajectory.jsonl"):
            if event["event"] == "decision":
                decisions.append(event.get("issue_kind"))
            elif action := event["result"].get("action"):
                actions.append(action.strip())
        counts["first_generation_limit"] += decisions[:1] == ["generation_limit"]
        counts["any_generation_limit"] += "generation_limit" in decisions
        counts["format"] += "format" in decisions
        counts["context_limit"] += report["agent"]["stop"] == "context_limit"
        counts["repeated_action"] += len(actions) != len(set(actions))
    return {k: {"tasks": v, "rate": v / len(reports)} for k, v in counts.items()}


def evaluation(reports, checkpoint, *, benchmark=None, split=None):
    if not reports:
        raise ValueError("Empty evaluation")
    for report in reports:
        require_valid_report(report)
    statuses = Counter(r["status"] for r in reports)
    result = dict(student=checkpoint, total=len(reports), statuses=dict(statuses),
                  success_rate=statuses["passed"] / len(reports))
    sources = (benchmark or {}).get("data", {}).get("sources", {})
    if split in sources:
        result["data_source"] = sources[split]
        if benchmark["runner"] == "alfworld":
            groups = defaultdict(list)
            for r in reports:
                kind = read(Path(r["task_path"]).with_name("traj_data.json"))["task_type"]
                groups[kind].append(r["task_success"])
            result["by_type"] = {k: dict(total=len(v), passed=sum(v), success_rate=sum(v) / len(v))
                                 for k, v in groups.items()}
            if split == "test":
                return result
    if benchmark and benchmark.get("runner") == "webshop":
        result["sr_percent"] = 100 * result["success_rate"]
        result["score"] = 100 * sum(r["agent"]["reward"] for r in reports) / len(reports)
        if split == "test":
            return result
    if benchmark and benchmark.get("runner") == "appworld":
        result.update(appworld_scores(reports, appworld_tasks(benchmark, split)))
        result["data_source"] = sources.get(split, {"dev": "train_feedback", "test": "test_normal"}.get(split, split))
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


USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens", "cache_write_tokens", "seconds")
COST_KEYS = ("round", "stage", "reasoning_effort", "max_tokens", "purpose", "phase", "provider", "deployment", "cache_mode")


def _count(ledger, kind, reply):
    if not reply or "usage" not in reply:
        return
    usage = reply["usage"] or {}
    stats = ledger.setdefault(kind, {"calls": 0})
    stats["calls"] += 1
    for key in USAGE_FIELDS:
        if usage.get(key) is not None:
            stats[key] = stats.get(key, 0) + usage[key]
            stats[key + "_calls"] = stats.get(key + "_calls", 0) + 1
    if any(usage.get(k) is None for k in ("prompt_tokens", "completion_tokens")):
        stats["missing_token_usage_calls"] = stats.get("missing_token_usage_calls", 0) + 1


def teacher_costs(root, usages, bucket=None):
    costs = {}
    for path in sorted(root.glob("logs/attempts/*/teacher_calls.jsonl")):
        for call in rows(path):
            call.setdefault("usage", {})
            kind = "teacher." + call["purpose"]
            _count(usages, kind, call)
            if bucket and call.get("round") is not None:
                _count(bucket(call["round"])["usage"], kind, call)
            if "stage" not in call and call["purpose"] != "teaching":
                call.pop("phase", None)
            key = tuple(call.get(field) for field in COST_KEYS)
            stats = costs.setdefault(key, dict(zip(COST_KEYS, key), calls=0, failures=0))
            _count(costs, key, call)
            stats["failures"] += int(bool(call.get("issue") or call.get("issue_kind")))
            if call.get("retry") or call.get("retry_of"):
                stats["retries"] = stats.get("retries", 0) + 1
    return costs


def summarize(root, config=None):
    state = read(root / "state.json")
    rounds, usages, actions = {}, {}, Counter()

    def bucket(n):
        if n not in rounds:
            rounds[n] = _round(n)
        return rounds[n]

    identity = {}
    attempts = defaultdict(list)
    if config is None and (root / "config.yaml").is_file():
        config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf8"))
    v2 = config and is_v2(config) and "standalone" not in config
    if config and "standalone" not in config:
        identity = dict(run_id=root.relative_to(config["output_root"]).as_posix(), experiment=config["name"],
                        benchmark=config["benchmark"]["name"], student=config["student"]["variant"],
                        condition=config.get("condition"), seed=config["seed"], source=config.get("source", {}),
                        resolved_source=config.get("resolved_source", {}))
        last = config["rounds"] if v2 and config["method"] != "base" else state["round"]
        first = last if config.get("reuse_v3") else int(paired_protocol(config) and config["method"] != "base")
        for n in range(first, last + 1):
            bucket(n)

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

    for directory in (root / "rollouts").glob("*/"):
        result_path = directory / "result.json"
        if config and student_first(config):
            if not result_path.is_file():
                continue
            result = read(result_path)
            require_valid_report(result)
        else:
            if (directory / "failure.json").exists():
                continue
            result = read(result_path) if result_path.exists() else {}
        entry = None
        if result.get("phase") == "teaching":
            entry = bucket(result["round"])
            teaching = entry["teaching"]
            teaching["total"] += 1
            status = result["status"]
            teaching[status if status in ("passed", "failed") else "invalid"] += 1
            version = result.get("teacher_version")
            if status in ("passed", "failed") and version not in (None, ""):
                entry["teacher_evolution"]["versions_used"][str(version)] += 1
        if config and student_first(config) and "student_success" in result:
            attempts[result["round"]].append(result)
            count_log(directory / "attempt", entry, "teaching")
            for step in rows(directory / "attempt/trajectory.jsonl"):
                if step["event"] == "decision" and step["accepted"]:
                    actions["student"] += 1
                    entry["behavior"]["counts"]["student"] += 1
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
        if config and paired_protocol(config) and config["method"] != "ours" and batch.parent.name.startswith("dev"):
            continue
        path = batch / "metrics.json"
        report = read(path) if path.exists() else None
        if report is not None:
            split = report["split"]
            if v2:
                from rsiforteaching.evaluation.v2 import expected_splits
                n = report["round"]
                if split not in expected_splits(config, n):
                    continue
                checkpoint = student_at(root, config, n, required=False)["checkpoint"]
                saved_score(path, split, n, checkpoint)
                if not checkpoint or report["total"] != config["benchmark"]["data"]["counts"][split]:
                    raise ValueError(f"Invalid v2 point {path}")
            brief = {k: v for k, v in report.items() if k != "tasks"}
            evaluations.append(brief)
            statuses = report["statuses"]
            invalid = report["total"] - statuses.get("passed", 0) - statuses.get("failed", 0)
            bucket(report["round"])["student_performance"][split] = {
                **brief, "invalid": invalid, "metrics_path": str(path)}
        for log in batch.glob("rollouts/*/teaching_log.jsonl"):
            result_path = log.parent / "result.json"
            if (log.parent / "failure.json").exists() and not (config and student_first(config) and result_path.exists()):
                continue
            trial = report
            if trial is None and result_path.exists():
                trial = read(result_path)
            entry = bucket(trial["round"]) if trial is not None else None
            count_log(log.parent, entry, batch.parent.name)

    costs = teacher_costs(root, usages, bucket)
    demo_ids = {}
    teaching_successes = 0
    for demo in rows(root / "demonstrations/index.jsonl"):
        teaching_successes += 1
        demo_ids.setdefault(demo["round"], set()).add(demo["id"])
    for n, ids in demo_ids.items():
        bucket(n)["teaching"]["demonstrations"] = len(ids)

    for experience in rows(root / "memory/experiences.jsonl"):
        bucket(experience["round"])["teacher_evolution"]["experiences"] += 1
    evolutions = []
    versions = {}
    for path in sorted(root.glob("evolution/evolution_*.json")):
        record = read(path)
        record_teacher_version(versions, record)
        entry = bucket(record["round"])
        status = record["status"]
        evolutions.append(status)
        evolution = entry["teacher_evolution"]
        evolution["evolutions"] += 1
        if record.get("mode") == "unified":
            key = "unified"
            evolution["changed_slots"] = record["changed_slots"]
            if config and student_first(config):
                evolution.update({k: record[k] for k in ("version_before", "version_after", "changes",
                                  "inspections", "learning_signal", "facts", "reason")})
                evolution["corrections"] = evolution.get("corrections", 0) + int(bool(record["corrections"]))
        elif record.get("retry_of"):
            key = "retries"
        else:
            key = {"batch": "fast", "tail": "fast", "student_learning": "slow"}.get(
                record.get("trigger"), "unknown_trigger")
        evolution[key] = evolution.get(key, 0) + 1
        evolution["corrections"] = evolution.get("corrections", 0) + max(0, len(record.get("attempts", [])) - 1)
        entry["teacher_evolution"][status] += 1

    samples, training = {}, []
    for path in sorted(root.glob("datasets/*/dataset.json")):
        data = read(path)
        samples[path.parent.name] = data["samples"]
        bucket(data["round"])["data"] = {
            "samples": data["samples"], "pool": data["pool"], "path": data["path"],
            "trajectories": len({s["rollout"] for s in data["sources"]}), "supervised_target_tokens": data.get("supervised_target_tokens")}
    for path in sorted(root.glob("checkpoints/*/checkpoint.json")):
        checkpoint = read(path)
        brief = {k: checkpoint.get(k) for k in ("round", "seconds", "source_student_checkpoint", "inference_model_path")}
        training.append(brief)
        bucket(checkpoint["round"])["training"] = {k: v for k, v in checkpoint.items() if k not in ("config", "command")}

    for n, entry in rounds.items():
        teaching = entry["teaching"]
        used_collection = (entry["data"] or n < state["round"]
                           or n == state["round"] and state["stage"] != "teaching")
        if (n and config and (used_collection or not (v2 or student_first(config)))
                and (external := config.get("training", {}).get("expert_root"))):
            path = Path(external) / f"round_{n:03}" / "collection.json"
            if path.exists():
                info = read(path)
                teaching.update(total=info["total"], passed=info["passed"], failed=info["total"] - info["passed"],
                                demonstrations=len(info["successes"]), cost_source=str(path.parent.resolve()))
                teaching_successes += teaching["demonstrations"]
                entry["behavior"]["expert_responses"] = info["expert_responses"]
                actions["expert"] += info["expert_responses"]
        if config and student_first(config) and n:
            from rsiforteaching.workflows.improvement import teaching_stats, exposure_summary
            if is_v6(config):
                from rsiforteaching.workflows import episode_evidence
                if config["method"] in ("ours", "static_teaching", "self_training"):
                    teaching.update(episode_evidence.teaching_stats(attempts[n]))
                    teaching["demonstrations"] = teaching["passed_demos"]
            elif config["method"] in ("ours", "static_teaching"):
                teaching.update(teaching_stats(attempts[n]))
            exposure_path = root / f"checkpoints/round_{n:03}/exposure.json"
            if exposure_path.exists():
                records = read(exposure_path)
                if is_v6(config):
                    teaching.update(episode_evidence.exposure_summary(records, root/f"datasets/round_{n:03}/train.jsonl"))
                else:
                    teaching.update(exposure_summary(records))
                teaching["updated_at_zero"] = sum(0 in r["updated"]["steps"] for r in records.values())
        teaching["success_rate"] = teaching["passed"] / teaching["total"] if teaching["total"] else None
        counts = entry["behavior"]["counts"]
        total = sum(counts.values())
        entry["behavior"]["fractions"] = {key: count / total if total else None for key, count in counts.items()}
        dev = entry["student_performance"]["dev"]
        entry["complete"] = bool(dev and not dev["invalid"]) if n == 0 else round_finished(state, n)
        if config and paired_protocol(config) and (n == config["rounds"] or config["method"] == "base"):
            entry["complete"] = state["stage"] == "done" and all(
                entry["student_performance"].get(split) and not entry["student_performance"][split]["invalid"]
                for split in config["evaluation"]["final_splits"])
            if student_first(config):
                entry["complete"] &= bool(entry["student_performance"]["test"]
                                          and entry["student_performance"]["test"]["total"] == 500)
        if not v2 and config and config.get("evaluation", {}).get("independent_dev"):
            pools = ["dev", "official_dev"]
            if config["method"] == "base" or n == config["rounds"]:
                pools.append("test")
            entry["complete"] &= all(entry["student_performance"].get(k) and
                                     not entry["student_performance"][k]["invalid"] for k in pools)
        if identity:
            teacher = teacher_at(root, state, n, required=False, versions=versions)
            entry["teacher_end_version"] = teacher["version"]
            entry["teacher_end_skills"] = teacher["skills"]
            entry["hf_path"] = student_at(root, config, n, required=False)["checkpoint"]

    if v2:
        from rsiforteaching.evaluation.v2_results import enrich
        identity.update(enrich(root, config, state, rounds))
    return {**identity, "round": state["round"], "teacher_costs": list(costs.values()),
            "run": str(root), "method": state["method"], "stage": state["stage"], "version": state["version"],
            "teaching_successes": teaching_successes, "actions": dict(actions), "usage": usages,
            "rollout_reflections": state["reflections"], "evolutions": evolutions,
            "sft_samples": samples, "training": training, "evaluations": evaluations,
            "rounds": [rounds[n] for n in sorted(rounds)]}
