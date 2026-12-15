"""Rebuild derived tables from seeded workflow Runs and their standalone evaluations."""
import csv
import json
import re
import sys
from pathlib import Path

import yaml

from rsiforteaching.config import check_ancestors, run_dir
from rsiforteaching.evaluation.metrics import COST_KEYS, USAGE_FIELDS, saved_score, summarize
from rsiforteaching.state import read, write
from rsiforteaching.workflows.sources import workflow_config


IDENTITY = ("run_id", "experiment", "benchmark", "student", "method", "condition", "seed", "round", "stage")
COLUMNS = {
    "runs": (*IDENTITY, "teacher_provider", "teacher_model", "prompt_cache", "thinking", "attempt_id",
             "job_id", "student_source_run", "student_source_round", "student_checkpoint", "teacher_source_run",
             "teacher_source_round", "teacher_source_version", "seed_skills_dir", "config_path"),
    "rounds": ("run_id", "round", "complete", "dev_data_source", "dev_success_rate", "dev_delta_pp",
               "teaching_total", "teaching_passed", "student", "teacher_act", "revise", "expert_responses",
               "sft_samples", "versions_used", "teacher_end_version", "hf_path", "iteration", "training_seconds"),
    "evaluations": ("run_id", "eval_id", "kind", "source_method", "source_round", "checkpoint", "split",
                    "data_source", "total", "success_rate", "tgc_percent", "sgc_percent", "metrics_path"),
    "costs": ("run_id", *COST_KEYS, "calls", "failures", "usage_calls", *USAGE_FIELDS,
              *(field + "_calls" for field in USAGE_FIELDS)),
}


def workflow_summary(root, config):
    summary = summarize(root, config)
    if summary["stage"] == "done":
        write(root / "summary.json", summary)
    return summary


def run_row(root, config, summary):
    launches = (read(path) for path in root.glob("logs/attempts/*/attempt.json"))
    latest = max((a for a in launches if a["kind"] == "workflow"),
                 key=lambda a: (a["started_at"], a["id"]), default={})
    source = summary["resolved_source"]
    student, teacher = source.get("student", {}), source.get("teacher", {})
    settings = config.get("teacher", {})
    row = {k: summary[k] for k in IDENTITY}
    if config["method"] != "base":
        row.update(teacher_provider=settings.get("provider", "tinker"), teacher_model=settings.get("model"),
                   prompt_cache=settings.get("prompt_cache", "legacy"))
    return dict(**row, thinking=config["student"].get("enable_thinking", True),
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
                sgc_percent=report.get("sgc_percent"), metrics_path=str(path))


def workflow_rows(root, config):
    summary = workflow_summary(root, config)
    run_id = summary["run_id"]
    rounds, evaluations, previous = [], [], None
    for entry in summary["rounds"]:
        n = entry["round"]
        dev = None
        for split, report in entry["student_performance"].items():
            if report is None:
                continue
            row = evaluation_row(run_id, Path(report["metrics_path"]), split, config["method"], n)
            evaluations.append(row)
            if split == "dev":
                dev = row
        delta = None
        if dev and previous and previous["source_round"] == n - 1 and previous["data_source"] == dev["data_source"]:
            delta = (dev["success_rate"] - previous["success_rate"]) * 100
        previous = dev
        training = entry["training"] or {}
        rounds.append(dict(run_id=run_id, round=n, complete=entry["complete"],
                           dev_data_source=dev and dev["data_source"], dev_success_rate=dev and dev["success_rate"],
                           dev_delta_pp=delta, teaching_total=entry["teaching"]["total"],
                           teaching_passed=entry["teaching"]["passed"], **entry["behavior"]["counts"],
                           expert_responses=entry["behavior"]["expert_responses"],
                           sft_samples=(entry["data"] or {}).get("samples"),
                           versions_used=json.dumps(entry["teacher_evolution"]["versions_used"], sort_keys=True),
                           teacher_end_version=entry["teacher_end_version"], hf_path=entry["hf_path"],
                           iteration=training.get("iteration"), training_seconds=training.get("seconds")))
    costs = []
    for stats in summary["teacher_costs"]:
        row = dict(run_id=run_id, **stats)
        row["usage_calls"] = row["calls"] - row.pop("missing_token_usage_calls", 0)
        for field in USAGE_FIELDS:
            row.setdefault(field + "_calls", 0)
        costs.append(row)
    return dict(runs=[run_row(root, config, summary)], rounds=rounds, evaluations=evaluations, costs=costs)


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
    return evaluation_row(identity.relative_to(base).as_posix(), path, split, method, n, eval_id, meta["checkpoint"])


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

    output.mkdir(parents=True, exist_ok=True)
    for name, fields in COLUMNS.items():
        with (output / f"{name}.csv").open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(tables[name])
    return dict(out=str(output), rows={name: len(records) for name, records in tables.items()})
