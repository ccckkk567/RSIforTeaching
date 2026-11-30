from collections import Counter
from pathlib import Path

from rsiforteaching.state import read, rows


def evaluation(reports, checkpoint):
    if not reports:
        raise ValueError("Empty evaluation")
    statuses = Counter(r["status"] for r in reports)
    return {"student": checkpoint, "total": len(reports), "statuses": dict(statuses),
            "success_rate": statuses["passed"] / len(reports),
            "tasks": [{"task": r["task"], "status": r["status"], "result": str(Path(r["directory"]) / "result.json")}
                      for r in reports]}


def summarize(root):
    state = read(root / "state.json")
    actions, usages = Counter(), {}
    def count(kind, usage):
        stats = usages.setdefault(kind, {"calls": 0})
        stats["calls"] += 1
        for key in ("prompt_tokens", "completion_tokens", "total_tokens", "seconds"):
            if usage.get(key) is not None:
                stats[key] = stats.get(key, 0) + usage[key]
    for parent in (root / "rollouts", root / "evaluations"):
        for path in parent.rglob("teaching_log.jsonl"):
            for item in rows(path):
                if item["proposal"]:
                    count("student", item["proposal"]["usage"])
        if parent.name == "rollouts":
            for path in parent.glob("*/trajectory.jsonl"):
                actions.update(r["source"] for r in rows(path) if r["event"] == "decision" and r["accepted"])
    for call in rows(root / "logs/teacher_calls.jsonl"):
        count("teacher." + call["purpose"], call["usage"])
    reports = [read(p) for p in sorted((root / "evaluations").glob("*/*/metrics.json"))]
    return {"run": str(root), "method": state["method"], "stage": state["stage"], "version": state["version"],
            "teaching_successes": sum(1 for _ in rows(root / "demonstrations/index.jsonl")),
            "actions": dict(actions), "usage": usages, "rollout_reflections": state["reflections"],
            "evolutions": [read(p)["status"] for p in sorted((root / "evolution").glob("evolution_*.json"))],
            "sft_samples": {p.parent.name: read(p)["samples"] for p in sorted(root.glob("datasets/*/dataset.json"))},
            "training": [{k: read(p)[k] for k in ("round", "seconds", "source_student_checkpoint", "inference_model_path")}
                         for p in sorted(root.glob("checkpoints/*/checkpoint.json"))],
            "evaluations": [{k: v for k, v in r.items() if k != "tasks"} for r in reports]}
