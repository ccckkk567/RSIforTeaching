"""Compare paired WebShop Test-500 runs. Differences are right minus left."""
import argparse
from itertools import combinations
import json
from math import comb
from pathlib import Path
import random
from statistics import mean


def load(root):
    paths = list(root.glob("standalone/round_005/test/*/evaluations/test/test-round-000/metrics.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one completed R5 evaluation in {root}, got {len(paths)}")
    metrics = json.loads(paths[0].read_text(encoding="utf8"))
    results = {}
    for row in metrics["tasks"]:
        folder = paths[0].parent/"rollouts"/Path(row["result"]).parent.name
        report = json.loads((folder/"result.json").read_text(encoding="utf8"))
        agent = report["agent"]
        events = (json.loads(line) for line in (folder/"trajectory.jsonl").read_text(encoding="utf8").splitlines())
        steps = [e["result"] for e in events if e["event"] == "observation"]
        searches = 0
        noop = 0
        prev = ""
        for step in steps:
            action = step["action"].lower()
            searches += action.startswith("search[")
            if action == "click[buy now]" and "buy now" in prev.lower() and prev == step["observation"]:
                noop += 1
            prev = step["observation"]
        timeout = agent["stop"] == "step_limit"
        results[report["task"]] = dict(sr=int(report["task_success"]), score=agent["reward"],
            comp=agent["completed"], limit=timeout, search_loop=timeout and searches >= 3,
            buy_now_noop=noop, steps=len(steps))
    if len(results) != metrics["total"] or len(results) != 500:
        raise ValueError("Expected Test-500")
    return results


def summarize(results):
    items = list(results.values())
    done = [r for r in items if r["comp"]]

    def rate(name, group=items):
        return f"{100*mean(r[name] for r in group):.2f}" if group else "NA"

    return [rate("sr"), rate("score"), rate("comp"), rate("sr", done), rate("score", done),
            rate("limit"), sum(r["search_loop"] for r in items), sum(r["buy_now_noop"] for r in items),
            f"{mean(r['steps'] for r in items):.2f}"]


def paired(left, right):
    if left.keys() != right.keys():
        raise ValueError("Different Test tasks")
    delta = [right[t]["sr"]-left[t]["sr"] for t in sorted(left)]
    up, down = delta.count(1), delta.count(-1)
    n = up+down
    p = min(1., 2*sum(comb(n, j) for j in range(min(up, down)+1))/2**n)
    rng = random.Random(42)
    boot = sorted(100*sum(rng.choices(delta, k=len(delta)))/len(delta) for _ in range(10000))
    return [up, down, f"{p:.5g}", f"{100*mean(delta):+.2f}", f"[{boot[250]:+.2f}, {boot[9749]:+.2f}]"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    runs = {"origin": load(args.origin)}
    for root in args.runs:
        runs[root.parent.name] = load(root)
    print("Run\tSR%\tScore\tcomp%\tSR|comp%\tScore|comp\tstep_limit%\tsearch_loop(>=3 searches at limit)\tbuy_now_noop\tsteps")
    for label, results in runs.items():
        print(label, *summarize(results), sep="\t")
    print("Left\tRight\tF→P\tP→F\tMcNemar exact p\tΔSR pp\tpaired bootstrap 95% CI (pp)")
    for a, b in combinations(runs, 2):
        print(a, b, *paired(runs[a], runs[b]), sep="\t")
