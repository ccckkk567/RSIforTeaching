"""Offline v2 reporting. No Test task information leaves the pairing functions."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from rsiforteaching.config import is_v2
from rsiforteaching.evaluation.v2 import behavior, expected_splits
from rsiforteaching.state import read

RUN = ("protocol", "attempt_count", "latest_student", "train_complete", "eval_points",
       "expected_eval_points", "eval_complete", "teacher_version", "complete", "final_round")
TRAIN = ("start", "end", "planned_updates", "skipped_updates", "skip_reason", "first_lr", "last_lr",
         "attempt_id", "source_student_checkpoint", "training_checkpoint_path", "dataset_ref", "cumulative")
ROUND = ("round_started", "student_ready", "evaluation_complete", "missing_splits", "teaching_behavior",
         "training_exposure", "teacher_version_used", "unified", "changed_slots", "feedback_reused",
         "learning_signal", "dev_from_round", "official_dev_from_round", "test_success_rate",
         "test_tgc_percent", "test_sgc_percent", "test_data_source", *TRAIN)
POINT = ("source_kind", "origin_run_id", "origin_round", "origin_metrics_path", "passed", "scenarios",
         "scenarios_passed", "behavior", "from_round", "paired")


def enrich(root, config, state, rounds):
    base = config["method"] == "base"
    final = 0 if base else config["rounds"]
    evaluations = expected = 0
    for n, entry in sorted(rounds.items()):
        needed = expected_splits(config, n)
        expected += len(needed)
        performance = entry["student_performance"]
        missing = [k for k in needed if not performance.get(k) or performance[k]["invalid"]]
        evaluations += len(needed) - len(missing)
        ready = bool(entry["hf_path"] and Path(entry["hf_path"]).is_dir())
        training = entry["training"]
        started = n == 0 or bool(training or entry["data"] or entry["teaching"]["total"]
                                  or state["round"] > n or (state["round"] == n and state["stage"] != "teaching"))
        if n and started:
            directory = Path(entry["teaching"].get("cost_source", root))
            reports = [r for p in directory.glob("rollouts/*/result.json")
                       if (r := read(p)).get("phase") == "teaching" and r["round"] == n]
            if reports:
                entry["teaching_behavior"] = behavior(reports, research=True)
            path = root / f"checkpoints/round_{n:03}/exposure.json"
            if path.exists():
                totals = Counter()
                for rec in read(path).values():
                    totals.update(rec)
                entry["training_exposure"] = dict(totals)
            if config["method"] in ("ours", "static_teaching"):
                entry["teacher_version_used"] = n-1 if config["method"] == "ours" else 0
            if training:
                entry["feedback_reused"] = (performance.get("dev") or {}).get("source_kind") == "reused"
                entry["learning_signal"] = bool(training["actual_updates"] and performance.get("dev"))
        complete = ready and not missing and (not n or training is not None)
        if n and config["method"] == "ours":
            complete &= entry["teacher_end_version"] == n and entry["teacher_evolution"].get("unified") == 1
        entry.update(round_started=started, student_ready=ready, missing_splits=missing,
                     evaluation_complete=not missing, complete=complete)
    return dict(protocol=config["protocol"], final_round=final, latest_student=state["student"],
                teacher_version=state["version"] if config["method"] in ("ours", "static_teaching") else None,
                attempt_count=sum(1 for _ in root.glob("logs/attempts/*/attempt.json")),
                train_complete=None if base else all(rounds[i]["training"] for i in range(1, final+1)),
                eval_points=evaluations, expected_eval_points=expected, eval_complete=evaluations == expected,
                complete=state["stage"] == "done" and all(x["complete"] for x in rounds.values()))


def outcomes(row):
    report = read(row["metrics_path"])
    if "tasks" in report:
        values = {x["task"]: x["status"] == "passed" for x in report["tasks"]}
    else:
        values = {}
        for path in Path(row["origin_metrics_path"]).parent.glob("rollouts/*/result.json"):
            r = read(path)
            if (r["status"] not in ("passed", "failed") or r["task_success"] is not (r["status"] == "passed")
                    or r["task"] in values or r["task"].split("_")[0] != r["scenario_id"]):
                return {}
            values[r["task"]] = r["task_success"]
    if len(values) != row["total"] or sum(values.values()) != row["passed"]:
        return {}
    return values


def paired(left, right):
    a, b = outcomes(left), outcomes(right)
    if not a or a.keys() != b.keys():
        return None

    def compare(a, b):
        counts = Counter((a[t], b[t]) for t in a)
        return dict(both=counts[True, True], left_only=counts[True, False], right_only=counts[False, True],
                    neither=counts[False, False], delta_pp=100*(sum(a.values())-sum(b.values()))/len(a))

    def group(values):
        by = defaultdict(list)
        for task, passed in values.items():
            by[task.split("_")[0]].append(passed)
        return {k: all(v) for k, v in by.items() if len(v) == 3}

    ga, gb = group(a), group(b)
    if len(ga)*3 != len(a):
        return None
    return dict(tasks=compare(a, b), scenarios=compare(ga, gb))


def encoded(value):
    return json.dumps(value, sort_keys=True) if isinstance(value, (list, dict)) else value


def decorate(summary, run, rounds, evaluations):
    run.update({key: summary[key] for key in RUN})
    previous = {}
    for entry, row in zip(summary["rounds"], rounds, strict=True):
        if not entry["round_started"]:
            for k in list(row):
                if k not in ("round", "run_id"):
                    del row[k]
            row.update(round_started=False, missing_splits=encoded(entry["missing_splits"]))
            continue
        for key in ROUND:
            if key in entry:
                row[key] = encoded(entry[key])
        for key in TRAIN:
            row[key] = encoded((entry["training"] or {}).get(key))
        for key in ("unified", "changed_slots"):
            row[key] = encoded(entry["teacher_evolution"].get(key))
        for k in ("fast", "slow", "unknown_trigger", "E1_path", "E2_path"):
            row.pop(k, None)
        if row["round"] == 0:
            for k in ("cost_source", "versions_used", "teaching_total", "teaching_passed", "student",
                      "teacher_act", "revise", "expert_responses", "demonstrations"):
                row.pop(k, None)
        if "teaching_behavior" in entry:
            row["intervention_rate"] = entry["teaching_behavior"]["revise_rate"]
    for point in evaluations:
        split, n = point["split"], point["source_round"]
        row = rounds[n]
        stats = read(point["metrics_path"])
        point.update({key: encoded(stats.get(key)) for key in POINT})
        point["passed"] = stats["statuses"].get("passed", 0)
        if split == "test":
            for field in ("success_rate", "tgc_percent", "sgc_percent", "data_source"):
                row[f"test_{field}"] = point[field]
            continue
        row.pop(split + "_delta_pp", None)
        prev = previous.get(split)
        if point["source_kind"] == "reused":
            continue
        milestone = run["protocol"] == "appworld_v3" and run["method"] in ("expert_sft", "static_teaching")
        if prev and (milestone or split != "dev" or prev["source_round"] == n-1 or
                     all(rounds[j].get("feedback_reused") for j in range(prev["source_round"]+1, n))):
            delta = paired(point, prev)
            if delta:
                point.update(paired=encoded(delta), from_round=prev["source_round"])
                row[split+"_from_round"] = prev["source_round"]
                row[split+"_delta_pp"] = delta["tasks"]["delta_pp"]
        previous[split] = point


def aggregate(tables, consumers):
    runs = {x["run_id"]: x for x in tables["runs"] if is_v2(x)}
    points = [x for x in tables["evaluations"] if x["kind"] == "workflow" and x["run_id"] in runs]
    actual = {x["origin_metrics_path"]: x["total"] for x in points}
    main, groups = [], defaultdict(dict)
    for p in points:
        r = runs[p["run_id"]]
        if (p["split"] == "test" and r["experiment"] == ("v3" if r["protocol"] == "appworld_v3" else "main") and not r["condition"] and r["complete"]
                and p["source_round"] == r["final_round"]):
            main.append({k: v for k, v in p.items() if k not in ("behavior", "paired")})
            groups[r["protocol"], r["student"], r["seed"]][r["method"]] = p
    contrasts = []
    for (protocol, student, seed), methods in groups.items():
        for left, right in (("ours", "static_teaching"), ("static_teaching", "expert_sft"), ("ours", "expert_sft")):
            if left in methods and right in methods:
                contrasts.append(dict(protocol=protocol, student=student, seed=seed, left=left, right=right,
                                      comparison=paired(methods[left], methods[right])))
    rounds = [x for x in tables["rounds"] if x["run_id"] in runs and x["round"]]
    collected = {(x["cost_source"], x["round"]): x["teaching_total"] for x in rounds if x.get("cost_source")}
    for directory in consumers:
        if (directory / "collection.json").exists():
            info = read(directory / "collection.json")
            collected[str(directory), info["round"]] = info["total"]
    return dict(main=main, contrasts=contrasts, planned_segments=len(rounds),
                trained_rounds=sum(bool(x.get("actual_updates")) for x in rounds),
                skipped_rounds=sum(bool(x.get("skip_reason")) for x in rounds),
                actual_updates=sum(x.get("actual_updates") or 0 for x in rounds),
                unified_evolutions=sum(x.get("unified") or 0 for x in rounds),
                changed_slots=dict(Counter(slot for x in rounds for slot in json.loads(x.get("changed_slots") or "[]"))),
                hf_exports=len({x["hf_path"] for x in rounds if x.get("planned_updates")}),
                logical_teaching=sum(x.get("teaching_total") or 0 for x in rounds),
                collected_teaching=sum(collected.values()), logical_evaluation_tasks=sum(x["total"] for x in points),
                evaluation_tasks=sum(actual.values()))
