"""AppWorld paired Test metrics from standalone evaluations."""
import argparse
from itertools import combinations
import json
from pathlib import Path

from compare_rewrite_pilot import paired


def load(root, n, split):
    paths = list(root.glob(f"standalone/round_{n:03}/{split}/*/evaluations/{split}/{split}-round-000/metrics.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one completed R{n} {split} evaluation in {root}")
    metrics = json.loads(paths[0].read_text(encoding="utf8"))
    results = {}
    for path in paths[0].parent.glob("rollouts/*/result.json"):
        report = json.loads(path.read_text(encoding="utf8"))
        agent = report["agent"]
        lines = {}
        errors = steps = code = 0
        with (path.parent/"trajectory.jsonl").open(encoding="utf8") as f:
            for line in f:
                event = json.loads(line)
                if event["event"] == "decision" and event["accepted"]:
                    lines[event["step_index"]] = len(event["accepted"]["content"].splitlines())
                if event["event"] == "observation":
                    obs = event["result"]["observation"].lower()
                    errors += "error" in obs or "traceback" in obs
                    steps += 1
                    code += lines[event["step_index"]]
        results[report["task"]] = dict(sr=int(report["task_success"]), completed=agent["completed"],
                                       limit=agent["stop"] == "step_limit", steps=steps, code=code, errors=errors)
    if len(results) != metrics["total"] or split == "test" and len(results) != 168:
        raise ValueError(f"Incomplete {split} results in {root}")
    return results


def summarize(results):
    def total(key):
        return sum(r[key] for r in results.values())

    steps = total("steps")
    n = len(results)
    return [f"{100*total('sr')/n:.2f}", f"{total('sr')}/{n}", f"{100*total('completed')/n:.2f}",
            f"{100*total('limit')/n:.2f}", f"{steps/n:.2f}", f"{total('code')/steps:.2f}" if steps else "NA",
            f"{100*total('errors')/steps:.2f}" if steps else "NA"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--round", type=int, default=9)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    runs = [(root.parent.name, load(root, args.round, args.split)) for root in args.runs]
    print("Run\tSR%\tpassed/total\tcomp%\tstep_limit%\tavg_steps\tavg_code_lines\terr_step_rate%")
    for label, results in runs:
        print(label, *summarize(results), sep="\t")
    print("Left\tRight\tF→P\tP→F\tMcNemar exact p\tΔSR pp\tpaired bootstrap 95% CI (pp)")
    for (a, left), (b, right) in combinations(runs, 2):
        print(a, b, *paired(left, right), sep="\t")
