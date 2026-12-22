"""Publish only the experiment's round-level scalars from the workflow process."""
import sys
from contextlib import contextmanager

from rsiforteaching.attempts import current_attempt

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
    for key in ("tgc_percent", "sgc_percent", "sr_percent", "score"):
        if key in report:
            payload[f"student/{split}_{key}"] = report[key]
    _tokens(payload, entry["usage"], f"student.{split}", f"cost/student_{split}")
    return payload


def round_scalars(entry, method):
    payload = _evaluation(entry, "dev")
    for split in ("dev_before", "dev_after"):
        if split in entry["student_performance"]:
            payload.update(_evaluation(entry, split))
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
    continuation = entry["usage"].get("student.teaching.continuation")
    if continuation:
        payload["behavior/student_continuation_calls"] = continuation["calls"]
        _tokens(payload, entry["usage"], "student.teaching.continuation", "cost/student_continuation")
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
        self.enabled = True

    def log(self, payload, n):
        try:
            self.run.log(payload, step=n)
        except Exception as error:
            self.enabled = False
            print(f"SwanLab log failed; local recording continues: {error}", file=sys.stderr)

    def publish(self, summary, round_no=None, include_round=True, include_test=True):
        for entry in summary["rounds"]:
            n = entry["round"]
            if not self.enabled:
                return
            if round_no is not None and n != round_no:
                continue
            if include_round and entry["complete"]:
                payload = round_scalars(entry, summary["method"])
                if payload:
                    self.log(payload, n)
            if self.enabled and include_test and entry["student_performance"]["test"] is not None:
                payload = _evaluation(entry, "test")
                if "test_challenge" in entry["student_performance"]:
                    payload.update(_evaluation(entry, "test_challenge"))
                _tokens(payload, summary["usage"], "teacher.", "total_cost/teacher")
                self.log(payload, n)


@contextmanager
def reporting(root, config):
    tracking = config.get("tracking", {})
    mode = tracking.get("mode", "disabled")
    if mode == "disabled":
        yield None
        return
    if mode not in ("online", "offline"):
        raise ValueError(f"Unsupported tracking.mode: {mode}")

    directory = current_attempt.get()
    launch = read(directory / "attempt.json")
    project = tracking.get("project", "RSIforTeaching")
    workspace = tracking.get("workspace")
    benchmark = config["benchmark"]
    student = config["student"]["variant"]
    name = "-".join((config["name"], student, config["method"], directory.name))
    metadata = {"name": config["name"], "method": config["method"], "rounds": config["rounds"],
                "benchmark": benchmark["name"], "benchmark_version": benchmark["version"], "student": student,
                "teacher_model": config["teacher"]["model"],
                "training": {k: config["training"][k] for k in ("pool", "epochs", "batch", "lr", "sequence_length")},
                "teaching": {k: config["teaching"][k] for k in ("max_steps", "timeout_sec", "command_timeout_sec", "concurrency")}}
    if "seed" in config:
        metadata["seed"] = config["seed"]
    if "data" in benchmark:
        data = benchmark["data"]
        metadata["benchmark_data"] = {k: data[k] for k in ("protocol", "counts") if k in data}
        for part in ("train_dev", "test"):
            if part in data:
                metadata["benchmark_data"][part] = {k: data[part][k] for k in (
                    "dataset", "repository", "revision", "adapter_revision", "split", "path", "execution_lane") if k in data[part]}
    for group, keys in {
        "training": ("micro_batch_size", "optimizer", "lr_decay_style", "min_lr", "lr_warmup_fraction",
                     "weight_decay", "adam_beta1", "adam_beta2", "clip_grad", "attention_dropout", "hidden_dropout", "bf16"),
        "student_settings": ("context_length", "generation", "preserve_history_cot"),
        "teacher_settings": ("context_length", "sampling", "evolution_max_tokens"),
        "evaluation": ("max_steps", "timeout_sec", "command_timeout_sec", "concurrency"),
        "learning": ("batch", "reflection_concurrency"),
    }.items():
        source = config.get(group.removesuffix("_settings"), {})
        values = {k: source[k] for k in keys if k in source}
        if values:
            metadata.setdefault(group, {}).update(values)
    metadata.update(attempt_id=directory.name, job_id=launch["job_id"],
                    start_round=launch["start_round"], start_stage=launch["start_stage"])
    try:
        import swanlab

        settings = swanlab.Settings(interactive=False, terminal=swanlab.Settings.Terminal(proxy_type="none"),
                                   probe=swanlab.Settings.Probe(hardware=False, runtime=False, requirements=False,
                                                               conda=False, git=False, swanlab=False, monitor=False))
        run = swanlab.init(project=project, workspace=workspace, name=name, config=metadata,
                           log_dir=str(directory / "swanlog"), mode=mode, settings=settings,
                           resume="never", on_online_error="raise")
    except Exception as error:
        print(f"SwanLab initialization failed; local recording continues: {error}", file=sys.stderr)
        yield None
        return

    finish = {}
    try:
        write(directory / "swanlab.json", {"id": run.id, "mode": run.mode, "project": project, "workspace": workspace})
        yield SwanLabReporter(run)
    except BaseException as error:
        finish = {"state": "crashed", "error": type(error).__name__}
        raise
    finally:
        try:
            run.finish(**finish)
        except Exception as error:
            print(f"SwanLab finish failed: {error}", file=sys.stderr)
