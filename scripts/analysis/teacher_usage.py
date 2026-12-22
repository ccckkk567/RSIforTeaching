"""Read existing teacher_calls.jsonl files. No network or model calls.

Usage: python teacher_usage.py RUN_DIR [--rounds] [--rates INPUT READ WRITE OUTPUT]
Rates must be all-in prices per 1M tokens, for one common pricing tier.
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def summarize(entries, rounds=False, rates=None):
    groups = defaultdict(Counter)
    fields = dict(input="prompt_tokens", read="cached_tokens", write="cache_write_tokens",
                  output="completion_tokens", reasoning="reasoning_tokens", seconds="seconds")
    launches = defaultdict(set)
    for row in entries:
        usage = row.get("usage") or {}
        n = row.get("round", 0) if rounds else "all"
        model = row.get("deployment") or "?"
        stage = row.get("stage") or row["purpose"]
        automatic = row.get("cache_mode") == "implicit"
        values = {k: usage.get(field) for k, field in fields.items()}
        for label in (stage, "TOTAL"):
            key = (model, n, label)
            c = groups[key]
            if row.get("attempt_id"):
                launches[key].add(row["attempt_id"])
            c["calls"] += 1
            c["issues"] += bool(row.get("issue") or row.get("issue_kind"))
            c["retries_flagged"] += bool(row.get("retry") or row.get("retry_of"))
            c["inspection_calls"] += bool(row.get("inspection"))
            for field, value in values.items():
                if value is not None:
                    c[field] += value
                    c[field + "_calls"] += 1
            p, r, w, o = (values[k] for k in ("input", "read", "write", "output"))
            if automatic and w is None:
                w = 0  # No separately billed write. Leave observed usage and its coverage untouched.
            if p is not None and r is not None:
                if not 0 <= r <= p:
                    raise ValueError("Check cache accounting for this deployment")
                c.update(paired_input=p, paired_read=r, hits=int(r > 0), covered=1)
                if w is not None:
                    if not 0 <= w <= p-r:
                        raise ValueError("Check cache writes for this deployment")
                    c.update(ordinary=p-r-w, priced_input=p, priced_write=w, ordinary_calls=1)
            if None in (p, r, w, o):
                c["missing_usage"] += 1

    def pct(a, b):
        return round(a * 100 / b, 3) if b else ""

    for key, c in sorted(groups.items()):
        model, n, stage = key
        result = dict(deployment=model, round=n, stage=stage, attempts=len(launches[key]))
        for k in ("calls", "issues", "retries_flagged", "inspection_calls", "missing_usage"):
            result[k] = c[k]
        for field in (*fields, "ordinary"):
            known = c[field + "_calls"]
            result[field] = c[field] if known else ""
            result[field + "_calls"] = known
        result["cache_covered_calls"] = c["covered"]
        result["cache_coverage_pct"] = pct(c["covered"], c["calls"])
        result["requests_hit_pct"] = pct(c["hits"], c["covered"])
        result["input_read_pct"] = pct(c["paired_read"], c["paired_input"])
        result["input_write_pct"] = pct(c["priced_write"], c["priced_input"]) if c["write_calls"] else ""
        result["cost_coverage_pct"] = pct(c["calls"]-c["missing_usage"], c["calls"])
        if rates is not None:
            billed = ("ordinary", "read", "write", "output")
            cost = sum(c[k]*rate for k, rate in zip(billed, rates)) / 1e6
            known = any(c[k + "_calls"] for k in ("ordinary", "read", "output")) or c["write"] > 0
            result["known_cost"] = round(cost, 8) if known else ""
            result["per_student_cost"] = round(cost/2, 8) if known and stage == "expert" else ""
        yield result


def completed_tasks(root):
    counts = Counter()
    for path in root.glob("**/rollouts/*/result.json"):
        report = json.loads(path.read_text(encoding="utf8"))
        if report.get("phase") == "teaching" and report["status"] in ("passed", "failed"):
            counts[report["round"]] += 1
    counts["all"] = sum(counts.values())
    return counts


def entries(root):
    files = [root] if root.is_file() else sorted(root.glob("**/logs/attempts/*/teacher_calls.jsonl"))
    if not files:
        raise SystemExit("No teacher_calls.jsonl found")
    for path in files:
        if path.name != "teacher_calls.jsonl" or path.parent.parent.name != "attempts":
            raise ValueError("Use a teacher_calls.jsonl from an Attempt")
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="One run or one collection. Include prior attempts.")
    parser.add_argument("--rounds", action="store_true")
    parser.add_argument("--rates", type=float, nargs=4, metavar=("IN", "READ", "WRITE", "OUT"))
    args = parser.parse_args()
    counts = completed_tasks(args.root) if args.root.is_dir() else {}
    writer = None
    for row in summarize(entries(args.root), args.rounds, args.rates):
        row["completed_tasks"] = counts.get(row["round"], "") if row["stage"] == "TOTAL" else ""
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
