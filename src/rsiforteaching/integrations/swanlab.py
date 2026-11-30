"""Publish only the experiment's round-level scalars from the workflow process."""
from contextlib import contextmanager

from rsiforteaching.state import read, write


def _tokens(payload, ledger, prefix, key):
    groups = [stats for name, stats in ledger.items() if name.startswith(prefix)]
    for field, suffix in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
        values = [stats[field] for stats in groups if field in stats]
        if values:
            payload[f"{key}_{suffix}"] = sum(values)


def _evaluation(entry, split):
    report = entry["student_performance"][split]
    if report is None:
        return {}
    payload = {f"student/{split}_success_rate": report["success_rate"],
               f"student/{split}_invalid": report["invalid"]}
    _tokens(payload, entry["usage"], f"student.{split}", f"cost/student_{split}")
    return payload


def round_scalars(entry, method):
    payload = _evaluation(entry, "dev")
    if entry["round"] == 0 or method == "base":
        return payload
    teaching = entry["teaching"]
    evolution = entry["teacher_evolution"]
    if teaching["total"]:
        payload.update({"teaching/success_rate": teaching["success_rate"],
                        "teaching/demonstrations": teaching["demonstrations"]})
        if method in ("ours", "static_teaching"):
            payload["teacher/versions_used"] = len(evolution["versions_used"])
            for source, count in entry["behavior"]["counts"].items():
                payload[f"behavior/{source}_count"] = count
                payload[f"behavior/{source}_fraction"] = entry["behavior"]["fractions"][source]
    if method == "ours":
        payload.update({"teacher/experiences": evolution["experiences"],
                        "teacher/evolutions": evolution["evolutions"],
                        "teacher/updates_adopted": evolution["adopted"]})
    if entry["data"] is not None:
        payload["data/sft_samples"] = entry["data"]["samples"]
    if entry["training"] is not None:
        payload["cost/sft_seconds"] = entry["training"]["seconds"]
    _tokens(payload, entry["usage"], "teacher.", "cost/teacher")
    _tokens(payload, entry["usage"], "student.teaching", "cost/student_teaching")
    return {k: v for k, v in payload.items() if v is not None}


class SwanLabReporter:
    def __init__(self, run):
        self.run = run
        self.rounds = set()
        self.tests = set()

    def publish(self, summary):
        for entry in summary["rounds"]:
            n = entry["round"]
            if entry["complete"] and n not in self.rounds:
                payload = round_scalars(entry, summary["method"])
                if payload:
                    self.run.log(payload, step=n)
                self.rounds.add(n)
            if entry["student_performance"]["test"] is not None and n not in self.tests:
                payload = _evaluation(entry, "test")
                _tokens(payload, summary["usage"], "teacher.", "total_cost/teacher")
                self.run.log(payload, step=n)
                self.tests.add(n)


@contextmanager
def reporting(root, config):
    tracking = config.get("tracking", {})
    mode = tracking.get("mode", "disabled")
    if mode == "disabled":
        yield None
        return
    if mode not in ("online", "offline"):
        raise ValueError(f"Unsupported tracking.mode: {mode}")

    import swanlab

    path = root / "logs/swanlab.json"
    previous = read(path) if path.exists() else {}
    project = tracking.get("project", "RSIforTeaching")
    workspace = tracking.get("workspace")
    online_id = previous.get("online_id")
    if previous.get("mode") == "online":
        online_id = previous["id"]
    resume = {"id": online_id, "resume": "allow"} if online_id and mode == "online" else {}
    benchmark = config["benchmark"]
    student = config["student"]["variant"]
    name = "-".join((config["name"], benchmark["name"], student, config["method"]))
    metadata = {"name": config["name"], "method": config["method"], "rounds": config["rounds"],
                "benchmark": benchmark["name"], "benchmark_version": benchmark["version"], "student": student,
                "teacher_model": config["teacher"]["model"],
                "training": {k: config["training"][k] for k in ("pool", "epochs", "batch", "lr", "sequence_length")},
                "teaching": {k: config["teaching"][k] for k in ("max_steps", "timeout_sec", "command_timeout_sec", "concurrency")}}
    settings = swanlab.Settings(interactive=False, terminal=swanlab.Settings.Terminal(proxy_type="none"),
                                probe=swanlab.Settings.Probe(hardware=False, runtime=False, requirements=False,
                                                            conda=False, git=False, swanlab=False, monitor=False))
    run = swanlab.init(project=project, workspace=workspace, name=name, config=metadata,
                       log_dir=str(root / "swanlog"), mode=mode, settings=settings, **resume)
    try:
        identity = {"id": run.id, "mode": run.mode, "project": project, "workspace": workspace}
        if online_id and run.mode != "online":
            identity["online_id"] = online_id
        write(path, identity)
        yield SwanLabReporter(run)
    except BaseException as error:
        try:
            run.finish(state="crashed", error=str(error))
        except Exception as finish_error:
            error.add_note(f"SwanLab finish failed: {finish_error}")
        raise
    else:
        run.finish()
