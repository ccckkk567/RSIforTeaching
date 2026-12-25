"""Paired AppWorld compile vs raw Test-168 report."""
import argparse
from collections import Counter
from pathlib import Path
import re

from compare_appworld_pilot import load, paired
from rsiforteaching.state import read, rows
from rsiforteaching.workflows.appworld_compile_pilot import structure


def pct(a, b):
    return f"{100*a/b:.2f}" if b else ""


def diagnose(root, results):
    counts = Counter()
    submitted = correct = 0
    for path in root.glob("standalone/round_009/test/*/evaluations/test/test-round-000/rollouts/*/result.json"):
        steps = [e["result"] for e in rows(path.parent/"trajectory.jsonl") if e["event"] == "observation"]
        errors = [s["execution_error"] for s in steps]
        if any("complete_task" in s["action"] for s in steps):
            submitted += 1
            correct += results[read(path)["task"]]["sr"]
        counts["steps"] += len(steps)
        counts["errors"] += sum(errors)
        counts["ever"] += any(errors)
        counts["never"] += any(errors) and all(errors[errors.index(True):])
        for prev, cur in zip(errors, errors[1:]):
            counts["rep"] += prev and cur
            counts["rec"] += prev and not cur
        for step in steps:
            code, obs = step["action"], step["observation"]
            counts["batch"] += "for" in code and "show_api_doc" in code
            counts["def"] += bool(re.search(r"\bdef\s+\w+", code))
            counts["long"] += len(code.splitlines()) >= 16
            if step["execution_error"]:
                counts["422"] += "422" in obs and "api" in obs.lower()
                counts["schema"] += bool(re.search("KeyError|TypeError|IndexError|AttributeError", obs))
    n = len(results)
    sr = sum(x["sr"] for x in results.values())
    return ([f"{sr}/{n}", pct(sr, n), pct(submitted, n), pct(correct, submitted),
             pct(sum(x["completed"] for x in results.values()), n)],
            [pct(counts["errors"], counts["steps"]), pct(counts["ever"], n),
             pct(counts["rec"], counts["rep"]+counts["rec"]), counts["never"], counts["rep"],
             counts["batch"], counts["def"], pct(counts["long"], counts["steps"]),
             counts["422"], counts["schema"]])


def report(raw, compiled):
    lines = ["# AppWorld Test-168", ""]
    runs = [raw, compiled]
    scores = [load(root, 9, "test") for root in runs]
    summary, behavior = zip(*(diagnose(root, score) for root, score in zip(runs, scores)))

    def table(header, data):
        lines.extend([" | ".join(header), " | ".join(["---"]*len(header))])
        lines.extend(" | ".join(map(str, row)) for row in data)
        lines.append("")

    def compare(header, data):
        table(["Run", *header.split()], [[label, *row] for label, row in zip(["Raw", "Compile"], data)])

    compare(r"Passed TGC% Comp% SR\|comp% EnvCompleted%", summary)
    table(["F→P", "P→F", "McNemar p", "Δ pp", "Paired bootstrap 95% CI (pp)"], [paired(*scores)])
    compare("ErrRate% FirstErrEp% RecRate% NeverRec RepErr batchDoc def >=16L% 422_bad_api schema_err", behavior)
    lines.extend(["Comp counts episodes mentioning complete_task in code. EnvCompleted uses the worker flag.",
                  "FirstErrEp counts episodes with any error. RecRate counts error→clean transitions among "
                  "errors with a successor. NeverRec counts episodes without a clean step after first error. "
                  "RepErr counts adjacent errors. batchDoc matches for and show_api_doc substrings. "
                  "422_bad_api matches errors mentioning 422 and API. Schema covers key/type/index/attribute errors.", ""])
    train, api = [], []
    for root in runs:
        folder = root/"datasets/round_009"
        samples = list(rows(folder/"train.jsonl"))
        used = [samples[i] for i in read(folder/"selection.json")["used"]]
        stats = structure(used)
        train.append([len(used), *[round(v, 3) for k, v in stats.items() if k != "repeat_histogram"]])
        calls = [c for p in root.glob("logs/attempts/*/teacher_calls.jsonl") for c in rows(p)]
        totals = []
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens", "seconds"):
            values = [c["usage"].get(key) for c in calls]
            totals.append(round(sum(values), 2) if values and None not in values else "")
        api.append([len(calls), sum(bool(c.get("issue")) for c in calls), *totals])
    compare("Samples Lines >=16L% for+show_api_doc% def% think_ch ESS max_repeat", train)
    compare("Calls Issues Input Output Cached Reasoning Seconds", api)
    lines.append(str(read(compiled/"datasets/round_009/compile_summary.json")))
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-run", type=Path, required=True)
    p.add_argument("--compile-run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    text = report(args.raw_run, args.compile_run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf8")
    print(text)
