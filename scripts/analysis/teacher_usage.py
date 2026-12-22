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
    fields = ("prompt_tokens", "cached_tokens", "cache_write_tokens", "completion_tokens")
    for row in entries:
        u = row.get("usage") or {}
        key = (row.get("deployment", "?"), row.get("round", 0) if rounds else "all")
        for stage in (row["stage"], "TOTAL"):
            c = groups[(*key, stage)]
            c["calls"] += 1
            c["issues"] += bool(row.get("issue"))
            c["retries_flagged"] += bool(row.get("retry"))
            if not all(isinstance(u.get(k), int) for k in fields):
                c["missing_usage"] += 1
                continue
            i, r, w, o = (u[k] for k in fields)
            if min(i-r-w, r, w, o) < 0:
                raise ValueError("Check cache accounting for this deployment")
            c.update(input=i, read=r, write=w, ordinary=i-r-w, output=o, hits=int(r > 0))
            if u.get("reasoning_tokens") is not None:
                c["reasoning"] += u["reasoning_tokens"]
    for (model, n, stage), c in sorted(groups.items()):
        result = dict(deployment=model, round=n, stage=stage)
        for k in ("calls", "issues", "retries_flagged", "missing_usage", "input", "ordinary",
                  "read", "write", "output", "reasoning"):
            result[k] = c.get(k, "") if k == "reasoning" else c[k]

        def pct(a, b):
            return round(a * 100 / b, 3) if b else ""
        result["requests_hit_pct"] = pct(c["hits"], c["calls"] - c["missing_usage"])
        result["input_read_pct"] = pct(c["read"], c["input"])
        result["input_write_pct"] = pct(c["write"], c["input"])
        if rates is not None:
            values = (c["ordinary"], c["read"], c["write"], c["output"])
            result["known_cost"] = round(sum(x*y for x, y in zip(values, rates))/1e6, 6)
        if c["calls"] == c["missing_usage"]:
            for key in ("input", "ordinary", "read", "write", "output", "reasoning", "known_cost"):
                if key in result:
                    result[key] = ""
        yield result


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
    writer = None
    for row in summarize(entries(args.root), args.rounds, args.rates):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
