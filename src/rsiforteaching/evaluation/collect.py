"""Rebuild derived tables from seeded workflow Runs and their standalone evaluations."""
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from rsiforteaching.evaluation import v2_results
from rsiforteaching.config import is_v2, is_v4, is_v5, is_v6, student_first, paired_protocol, check_ancestors, run_dir
from rsiforteaching.evaluation.metrics import COST_KEYS, USAGE_FIELDS, saved_score, summarize, teacher_costs
from rsiforteaching.state import read, write
from rsiforteaching.workflows.sources import workflow_config


IDENTITY = ("run_id", "experiment", "benchmark", "student", "method", "condition", "seed", "round", "stage")
VOLUME = ("num_samples", "configured_epochs", "global_batch_size", "actual_updates", "consumed_samples",
          "effective_epochs", "dropped_samples", "consumed_supervised_tokens", "loss")
V6_TRAINING = ("first_lr", "last_lr", "updated_at_zero", "updated_student_steps", "updated_teacher_steps",
               "updated_student_tokens", "updated_teacher_tokens")
EVOLUTION = ("fast", "slow", "unknown_trigger", "adopted", "no_op", "retries", "corrections")
COLUMNS = {
    "runs": (*IDENTITY, "shared_r0_run", "expert_root", "job_ids", "gpu_seconds", "teacher_provider", "teacher_model", "prompt_cache", "thinking", "attempt_id",
             "job_id", "student_source_run", "student_source_round", "student_checkpoint", "teacher_source_run",
             "teacher_source_round", "teacher_source_version", "seed_skills_dir", "config_path"),
    "rounds": ("run_id", "round", "complete", "dev_data_source", "dev_success_rate", "dev_delta_pp",
               "official_dev_data_source", "official_dev_success_rate", "official_dev_delta_pp",
               "dev_tgc_percent", "dev_sgc_percent", "official_dev_tgc_percent", "official_dev_sgc_percent",
               "demonstrations", "supervised_target_tokens", "E1_path", "E2_path", *VOLUME, *EVOLUTION,
               "intervention_rate", "cost_source", "teaching_total", "teaching_passed", "student", "teacher_act", "revise", "expert_responses",
               "sft_samples", "versions_used", "teacher_end_version", "hf_path", "iteration", "training_seconds"),
    "evaluations": ("run_id", "eval_id", "kind", "source_method", "source_round", "checkpoint", "split",
                    "data_source", "total", "success_rate", "tgc_percent", "sgc_percent", "sr_percent", "score", "metrics_path", "shared_from", "by_type"),
    "costs": ("run_id", "cost_source", "consumers", *COST_KEYS, "calls", "failures", "usage_calls", *USAGE_FIELDS,
              *(field + "_calls" for field in USAGE_FIELDS)),
}


def workflow_summary(root, config):
    summary = summarize(root, config)
    if summary["stage"] == "done":
        write(root / "summary.json", summary)
    return summary


def run_row(root, config, summary):
    launches = [read(path) for path in root.glob("logs/attempts/*/attempt.json")]
    latest = max((a for a in launches if a["kind"] == "workflow"),
                 key=lambda a: (a["started_at"], a["id"]), default={})
    source = summary["resolved_source"]
    student, teacher = source.get("student", {}), source.get("teacher", {})
    settings = config.get("teacher", {})
    row = {k: summary[k] for k in IDENTITY}
    if config["method"] not in ("base", "self_training"):
        row.update(teacher_provider=settings.get("provider", "tinker"), teacher_model=settings.get("model"),
                   prompt_cache=settings.get("prompt_cache", "legacy"))
    return dict(**row, shared_r0_run=config.get("evaluation", {}).get("shared_r0_run"),
                expert_root=config.get("training", {}).get("expert_root"),
                job_ids=",".join(sorted({str(a["job_id"]) for a in launches if a.get("job_id") and a["kind"] == "workflow"})),
                thinking=config["student"].get("enable_thinking", True),
                attempt_id=latest.get("id"), job_id=latest.get("job_id"),
                student_source_run=student.get("run"), student_source_round=student.get("round"),
                student_checkpoint=config["student"].get("model_path"), teacher_source_run=teacher.get("run"),
                teacher_source_round=teacher.get("round"), teacher_source_version=teacher.get("version"),
                seed_skills_dir=settings.get("seed_skills_dir"), config_path=str(root / "config.yaml"))


def evaluation_row(run_id, path, split, method, n, eval_id=None, checkpoint=None):
    report = saved_score(path, split, 0 if eval_id else n, checkpoint)
    return dict(run_id=run_id, eval_id=eval_id, kind="standalone" if eval_id else "workflow",
                source_method=method, source_round=n, checkpoint=report["student"], split=split,
                data_source=report.get("data_source", split), total=report["total"],
                success_rate=report["success_rate"], tgc_percent=report.get("tgc_percent"),
                sgc_percent=report.get("sgc_percent"), sr_percent=report.get("sr_percent"),
                score=report.get("score"), metrics_path=str(path),
                shared_from=report.get("shared_from"),
                by_type=json.dumps(report["by_type"], sort_keys=True) if "by_type" in report else None)


def workflow_rows(root, config):
    summary = workflow_summary(root, config)
    run_id = summary["run_id"]
    rounds, evaluations, previous = [], [], {}
    for entry in summary["rounds"]:
        n = entry["round"]
        scores = {}
        for split, report in entry["student_performance"].items():
            if report is None:
                continue
            row = evaluation_row(run_id, Path(report["metrics_path"]), split, config["method"], n)
            evaluations.append(row)
            if split in ("dev", "official_dev"):
                prev = previous.get(split)
                if prev and prev["source_round"] == n - 1 and prev["data_source"] == row["data_source"]:
                    scores[split + "_delta_pp"] = (row["success_rate"] - prev["success_rate"]) * 100
                previous[split] = row
                for field in ("data_source", "success_rate", "tgc_percent", "sgc_percent"):
                    scores[f"{split}_{field}"] = row[field]
        training = entry["training"] or {}
        epochs = training.get("epochs", {})
        actions = entry["behavior"]["counts"]
        total = sum(actions.values())
        rounds.append(dict(run_id=run_id, round=n, complete=entry["complete"], **scores,
                           **{k: training.get(k) for k in VOLUME},
                           **{k: entry["teacher_evolution"].get(k, 0) for k in EVOLUTION},
                           E1_path=epochs.get("E1", {}).get("hf_path"), E2_path=epochs.get("E2", {}).get("hf_path"),
                           cost_source=entry["teaching"].get("cost_source", str(root) if n else None),
                           intervention_rate=(entry["teaching"].get("intervention_rate") if student_first(config)
                                              else (actions["teacher_act"] + actions["revise"]) / total if total else None),
                           demonstrations=entry["teaching"]["demonstrations"],
                           supervised_target_tokens=(entry["data"] or {}).get("supervised_target_tokens"),
                           teaching_total=entry["teaching"]["total"],
                           teaching_passed=entry["teaching"]["passed"], **entry["behavior"]["counts"],
                           expert_responses=entry["behavior"]["expert_responses"],
                           sft_samples=(entry["data"] or {}).get("samples"),
                           versions_used=json.dumps(entry["teacher_evolution"]["versions_used"], sort_keys=True),
                           teacher_end_version=entry["teacher_end_version"], hf_path=entry["hf_path"],
                           iteration=training.get("iteration"), training_seconds=training.get("seconds")))
        if is_v6(config) and training:
            teaching = entry["teaching"]
            rounds[-1].update(first_lr=training.get("first_lr"), last_lr=training.get("last_lr"),
                              updated_at_zero=teaching.get("updated_at_zero"))
            for field in ("student_steps", "teacher_steps", "student_tokens", "teacher_tokens"):
                rounds[-1]["updated_" + field] = teaching.get("updated", {}).get(field)
    costs = cost_rows(summary["teacher_costs"], root, [run_id])
    run = run_row(root, config, summary)
    if paired_protocol(config):
        run["protocol"] = config["protocol"]
    if is_v2(config):
        v2_results.decorate(summary, run, rounds, evaluations)
    return dict(runs=[run], rounds=rounds, evaluations=evaluations, costs=costs)


def cost_rows(records, source, consumers):
    costs = []
    for stats in records:
        row = dict(run_id=consumers[0] if len(consumers) == 1 else None, cost_source=str(source),
                   consumers=json.dumps(consumers), **stats)
        row["usage_calls"] = row["calls"] - row.pop("missing_token_usage_calls", 0)
        for field in USAGE_FIELDS:
            row.setdefault(field + "_calls", 0)
        costs.append(row)
    return costs


def standalone_row(base, owner, parent, child):
    group, split, eval_id = child.parts[-3:]
    path = child / "evaluations" / split / f"{split}-round-000" / "metrics.json"
    if not path.is_file():
        return None
    config = yaml.safe_load((child / "config.yaml").read_text(encoding="utf8"))
    state = read(child / "state.json")
    meta = config["standalone"]
    method, n = meta["source_method"], meta["source_round"]
    if (state["method"] != "base" or config["method"] != "base" or meta["eval_id"] != eval_id
            or meta["split"] != split or meta["checkpoint"] != state["student"]
            or meta["checkpoint"] != config["student"]["model_path"]):
        raise ValueError("Standalone evaluation metadata mismatch")
    if group == "external":
        if run_dir(config) != owner or any(v is not None for v in (meta["source_run"], method, n)):
            raise ValueError("Invalid external evaluation owner")
        identity = child
    else:
        if (not parent or method != parent["method"] or meta["source_run"] != str(owner)
                or type(n) is not int or n < 0 or group != f"round_{n:03}"
                or run_dir(dict(config, method=method)) != owner):
            raise ValueError("Invalid standalone source")
        identity = owner
    row = evaluation_row(identity.relative_to(base).as_posix(), path, split, method, n, eval_id, meta["checkpoint"])
    if is_v2(config):
        stats = read(path)
        row.update({key: v2_results.encoded(stats.get(key)) for key in v2_results.POINT})
        row["passed"] = stats["statuses"].get("passed", 0)
    return row


def allocation_times(runs):
    jobs = {job for row in runs for job in row["job_ids"].split(",") if job.isdigit()}
    if not jobs or not shutil.which("sacct"):
        return
    result = subprocess.run(["sacct", "-Xnp", "-j", ",".join(sorted(jobs)), "-o", "JobIDRaw,ElapsedRaw,AllocTRES"],
                            capture_output=True, text=True)
    seconds = {}
    for line in result.stdout.splitlines():
        fields = line.split("|")
        if len(fields) >= 3 and fields[1].isdigit():
            match = re.search(r"(?:^|,)gres/gpu=(\d+)", fields[2])
            if match:
                seconds[fields[0]] = int(fields[1]) * int(match[1])
    for row in runs:
        ids = row["job_ids"].split(",")
        if all(job in seconds for job in ids):
            row["gpu_seconds"] = sum(seconds[job] for job in ids)


def collect(root, out=None):
    base = Path(root).resolve(strict=True)
    if not base.is_dir():
        raise NotADirectoryError(base)
    output = Path(out).resolve() if out else base.parent / "results"
    tables = {name: [] for name in COLUMNS}
    leaves = sorted(p for pattern in ("*/*/*/*/seed-*", "*/*/*/*/*/seed-*") for p in base.glob(pattern)
                    if re.fullmatch(r"seed-[0-9]+", p.name) and p.is_dir())
    for leaf in leaves:
        parent = None
        try:
            check_ancestors(leaf, base)
            if (leaf / "state.json").exists() or (leaf / "config.yaml").exists():
                parent = workflow_config(leaf)
                if Path(parent["output_root"]) != base:
                    raise ValueError("Different output_root")
                for name, records in workflow_rows(leaf, parent).items():
                    tables[name].extend(records)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError) as error:
            print(f"{leaf}: {error}", file=sys.stderr)
            continue
        for file in sorted(leaf.glob("standalone/*/*/*/config.yaml")):
            try:
                row = standalone_row(base, leaf, parent, file.parent)
                if row:
                    tables["evaluations"].append(row)
            except (OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError) as error:
                print(f"{file.parent}: {error}", file=sys.stderr)

    # CPU collections can incur costs before any student Run is released.
    consumers = {p.resolve(): [] for pattern in ("*/seed-*/round_*", "*/json_schema/seed-*/round_*")
                 for p in sorted((base / "_expert").glob(pattern)) if p.is_dir()}
    for row in tables["runs"]:
        if row["expert_root"]:
            for directory in sorted(Path(row["expert_root"]).glob("round_*")):
                consumers.setdefault(directory.resolve(), []).append(row["run_id"])
    for directory, users in consumers.items():
        tables["costs"].extend(cost_rows(teacher_costs(directory, {}).values(), directory, users))
    allocation_times(tables["runs"])
    output.mkdir(parents=True, exist_ok=True)
    v2 = (any(row.get("origin_metrics_path") for row in tables["evaluations"])
          or any(is_v2(row) for row in tables["runs"])
          or any((p / "config.yaml").is_file() and
                 is_v2(yaml.safe_load((p / "config.yaml").read_text(encoding="utf8")))
                 for p in consumers))
    columns = COLUMNS.copy()
    if v2:
        columns["runs"] += v2_results.RUN
        columns["rounds"] += v2_results.ROUND
        columns["evaluations"] += v2_results.POINT
        for records in tables.values():
            records.sort(key=lambda r: (r.get("run_id") or "", r.get("source_round") or r.get("round") or 0,
                                        r.get("split") or "", r.get("stage") or "", r.get("eval_id") or ""))
        write(output / "summary.json", v2_results.aggregate(tables, consumers))
    elif any(row["shared_r0_run"] or row["experiment"] == "main" for row in tables["runs"]):
        finals = {row["run_id"]: row for row in tables["runs"] if row["stage"] == "done" and row["experiment"] == "main"}
        reports = [row for row in tables["evaluations"] if row["kind"] == "workflow"]
        main = [row for row in reports if row["split"] == "test" and row["run_id"] in finals
                and row["source_round"] == (0 if row["source_method"] == "base" else 3)]
        raw = {}
        for row in reports:
            source = Path(row["shared_from"] or base / row["run_id"]).resolve()
            raw[source, row["split"], row["source_round"]] = row["total"]
        rounds = tables["rounds"]
        collected = {(r["cost_source"], r["round"]): r["teaching_total"] for r in rounds if r["cost_source"]}
        for directory in consumers:
            if (directory / "collection.json").is_file():
                info = read(directory / "collection.json")
                collected[str(directory), info["round"]] = info["total"]
        write(output / "summary.json", dict(main=main, evaluation_tasks=sum(raw.values()),
              fast_evolutions=sum(r["fast"] for r in rounds), slow_evolutions=sum(r["slow"] for r in rounds),
              unknown_trigger=sum(r["unknown_trigger"] for r in rounds),
              hf_exports=sum(bool(r[k]) for r in rounds for k in ("E1_path", "E2_path")),
              logical_teaching=sum(r["teaching_total"] for r in tables["rounds"]),
              collected_teaching=sum(collected.values()),
              sft_rounds=sum(bool(r["E2_path"]) for r in tables["rounds"])))
    v4_runs = {r["run_id"]: r for r in tables["runs"] if is_v4(r)}
    v5_runs = {r["run_id"]: r for r in tables["runs"] if is_v5(r)}
    v6_runs = {r["run_id"]: r for r in tables["runs"] if is_v6(r)}
    if v6_runs:
        columns["rounds"] += V6_TRAINING
    if (v4_runs or v5_runs or v6_runs) and "protocol" not in columns["runs"]:
        columns["runs"] += ("protocol",)
    for filename, runs in (("v5.json", v5_runs), ("v6.json", v6_runs)):
        if not runs:
            continue
        main = [dict(row, benchmark=run["benchmark"], student=run["student"], seed=run["seed"],
                     method=run["method"])
                for row in tables["evaluations"]
                if (run := runs.get(row["run_id"])) and run["stage"] == "done"
                and row["kind"] == "workflow" and row["split"] == "test" and row["total"] == 500
                and row["source_method"] == run["method"] and row["score"] is not None
                and row["sr_percent"] is not None
                and row["source_round"] == run["round"] == (0 if run["method"] == "base" else 9)]
        result = dict(main=main)
        if filename == "v6.json":
            result["test_manifest"] = "Reuses WebShop V5 Test-500, previously evaluated in V5."
            result["training"] = [r for r in tables["rounds"] if r["run_id"] in runs and r["round"]]
            result["teacher_usage"] = [
                r for r in tables["costs"] if any(uid in runs for uid in json.loads(r["consumers"]))
                or Path(r["cost_source"]).is_relative_to(base / "_expert/webshop_v6")
            ]
        write(output / filename, result)
    if v4_runs:
        main = [dict(row, benchmark=run["benchmark"], student=run["student"], seed=run["seed"])
                for row in tables["evaluations"]
                if (run := v4_runs.get(row["run_id"])) and run["stage"] == "done"
                and row["kind"] == "workflow" and row["split"] in ("test", "test_challenge")
                and row["source_round"] == (0 if run["method"] == "base" else 9)]
        write(output / "v4.json", dict(main=main))
    if v2 or any("retries" in row for row in tables["costs"]):
        columns["costs"] += ("retries",)
    for name, fields in columns.items():
        with (output / f"{name}.csv").open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(tables[name])
    return dict(out=str(output), rows={name: len(records) for name, records in tables.items()})
