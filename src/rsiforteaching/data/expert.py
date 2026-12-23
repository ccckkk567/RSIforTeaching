"""Shared expert collections have no StudentService or training state."""
from rsiforteaching.config import comparable_config, is_v2, is_v5, paired_version, student_first, paired_protocol, round_teaching
from pathlib import Path

import yaml

from rsiforteaching.attempts import attempt
from rsiforteaching.data.manifests import bind_v2_inputs, manifest_tasks, task_order
from rsiforteaching.data.trajectory import steps
from rsiforteaching.integrations.teacher_provider import teacher_session
from rsiforteaching.state import read, rows, update, write


def expert_protocol(config):
    return "appworld_v3" if config.get("protocol") == "appworld_v4" else config.get("protocol")


def expert_root(config):
    base = Path(config["output_root"]) / "_expert" / config["benchmark"]["name"]
    if config.get("protocol") == "appworld_v3" or paired_protocol(config):
        base = base.with_name(expert_protocol(config))
    fmt = config["teacher"].get("expert_format")
    if fmt is not None:
        if fmt != "json_schema":
            raise ValueError("Unknown Expert response format")
        base = base / fmt
    return base / f"seed-{config['seed']}"


def ordered_tasks(config, n):
    manifest = None if paired_protocol(config) else manifest_tasks(config["benchmark"], "teaching")
    return task_order(manifest, config, "teaching", n)


def collection_protocol(config):
    # Independent demonstrations have no cross-task learning. Keep task time limits fixed.
    protocol = comparable_config(config)
    protocol["teaching"].pop("concurrency", None)
    protocol["learning"].pop("reflection_concurrency", None)
    return protocol


@teacher_session()
async def collect_expert(config, n, runner):
    if (config["method"] != "expert_sft" or config["student"]["variant"] != "qwen3.5-4B"
            or not 1 <= n <= config["rounds"] or not config["student"].get("model_path")):
        raise ValueError("Expert collection requires a valid round and the 4B reference tokenizer")
    if config.get("protocol") == "appworld_v4":
        raise ValueError("Use the original appworld-v3.yaml for shared AppWorld Expert collection")
    bind_v2_inputs(config, expert=True)
    root = expert_root(config) / f"round_{n:03}"
    order = ordered_tasks(config, n)
    if config.get("protocol") == "appworld_v3" and n <= 6:
        origin = read(root / "reuse.json")
        ids = origin["results"]
        if (origin["protocol"] != "appworld_v2" or origin["round"] != n or len(ids) != 24
                or len(set(ids)) != 24 or not all(uid.isalnum() for uid in ids)):
            raise ValueError(f"Invalid V3 reuse manifest: {root}")
        for uid in ids:
            folder = root / "rollouts" / uid
            r = read(folder / "result.json")
            if (r["id"] != uid or r["task"] not in order or r["round"] != n or r["phase"] != "teaching"
                    or Path(r["directory"]) != folder or not (folder / "trajectory.jsonl").is_file()):
                raise ValueError(f"Missing or changed V3 reused rollout: {folder}")
    root.mkdir(parents=True, exist_ok=True)
    spec = root / "config.yaml"
    if spec.exists():
        saved = yaml.safe_load(spec.read_text(encoding="utf8"))
        if collection_protocol(saved) != collection_protocol(config):
            raise ValueError(f"Changed collection configuration: {root}")
    else:
        spec.write_text(yaml.safe_dump(config), encoding="utf8")
    if not (root / "state.json").exists():
        write(root / "state.json", dict(round=n, stage="teaching", student=config["student"]["model_path"]))
    with attempt(root, config, "collection"):
        reports = await runner(root, config, "teaching", n)
        if [r["task"] for r in reports] != order:
            raise ValueError("Incomplete expert collection")
        successes = [r["id"] for r in reports if r["task_success"]]
        actions = sum(1 for r in reports for event in steps(Path(r["directory"]))
                      if event["accepted"] and not event.get("issue"))
        summary = dict(benchmark=config["benchmark"]["name"], seed=config["seed"], round=n,
                       data_source=config["benchmark"].get("data", {}).get("sources", {}).get("train", "train_teaching"), tokenizer_source=config["student"]["model_path"],
                       tasks=order, results=[r["id"] for r in reports], successes=successes,
                       total=len(order), passed=len(successes), expert_responses=actions)
        if round_teaching(config):
            summary.update(protocol=config["protocol"], expert_format=config["teacher"]["expert_format"])
        update(root, stage="done")
        write(root / "collection.json", summary)
    return dict(directory=str(root), total=len(order), passed=len(successes))


def expert_data(config, n):
    root = Path(config["training"]["expert_root"]) / f"round_{n:03}"
    if round_teaching(config):
        if ((is_v2(config) and root.parent.resolve() != expert_root(config).resolve())
                or root.resolve().parent != root.parent.resolve()):
            raise ValueError(f"Wrong expert origin: {root}")
        root = root.resolve()
    info = read(root / "collection.json")
    if info.get("protocol") != expert_protocol(config):
        raise ValueError(f"Wrong Expert protocol: {root}")
    if round_teaching(config) and info.get("expert_format") != "json_schema":
        raise ValueError(f"Wrong expert origin or format: {root}")
    if paired_protocol(config):
        saved = yaml.safe_load((root / "config.yaml").read_text(encoding="utf8"))
        inputs = paired_version(config) + "_inputs"
        bound = saved.get("v2_inputs") or saved[inputs]
        if student_first(config) and (
                not (config["teacher"].get("model") or "").strip()
                or bound["splits"]["train"] != config[inputs]["splits"]["train"]
                or any(saved["benchmark"][k] != config["benchmark"][k] for k in ("world_seed", "observation_mode"))
                or saved["interaction"]["tool_output_chars"] != config["interaction"]["tool_output_chars"]
                or saved["teacher"]["sampling"] != config["teacher"]["sampling"]
                or is_v5(config) and any(bound["prompts"][k] != config[inputs]["prompts"][k] for k in ("expert", "action"))):
            raise ValueError(f"Incompatible WebShop Expert source or missing --local teacher.model: {root}")
        if (saved["protocol"] != info["protocol"] or saved["student"]["variant"] != "qwen3.5-4B"
                or saved["benchmark"]["version"] != config["benchmark"]["version"]
                or bound["solver"] != config[inputs]["solver"]
                or saved["teacher"]["model"] != config["teacher"]["model"]
                or saved["teacher"]["provider"] != config["teacher"]["provider"]
                or (info["protocol"] == "webshop_v4" and any(
                    bound["prompts"][key] != config[inputs]["prompts"][key]
                    for key in ("expert_json", "action")))
                or saved["teacher"]["stages"]["expert"] != config["teacher"]["stages"]["expert"]
                or saved["teaching"]["max_steps"] != config["teaching"]["max_steps"]):
            raise ValueError(f"Incompatible Expert source: {root}")
    order = ordered_tasks(config, n)
    if (info["benchmark"], info["seed"], info["round"], info["tasks"]) != (
            config["benchmark"]["name"], config["seed"], n, order):
        raise ValueError(f"Incompatible expert collection: {root}")
    if round_teaching(config):
        for task, uid in zip(order, info["results"], strict=True):
            r = read(root / "rollouts" / uid / "result.json")
            if (r["task"] != task or r["round"] != n or r["id"] != uid or r["phase"] != "teaching"
                    or r["status"] not in ("passed", "failed") or r["task_success"] is not (uid in info["successes"])
                    or r["task_success"] is not (r["status"] == "passed")):
                raise ValueError(f"Inconsistent Expert result {root} {task}")
    indexed = {r["id"]: r for r in rows(root / "demonstrations/index.jsonl")}
    if set(indexed) != set(info["successes"]) or len(set(info["results"])) != len(order):
        raise ValueError(f"Invalid expert index: {root}")
    selected = []
    for task, uid in zip(order, info["results"], strict=True):
        if uid in indexed:
            entry = indexed[uid]
            location = Path(entry["directory"])
            if round_teaching(config):
                location = location.resolve()
            if entry["task"] != task or entry["round"] != n or location != root / "rollouts" / uid:
                raise ValueError(f"Invalid expert demonstration: {uid}")
            selected.append(entry)
    if [r["id"] for r in selected] != info["successes"]:
        raise ValueError("Expert demonstrations do not match the collected order")
    return info, selected
