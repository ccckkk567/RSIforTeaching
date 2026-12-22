"""Resolve experiment identities and published artifacts from original Run records."""
import os
from pathlib import Path

import yaml

from rsiforteaching.config import check_ancestors, run_dir
from rsiforteaching.state import read
from rsiforteaching.teacher.skills import snapshot


def workflow_config(root):
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf8"))
    state = read(root / "state.json")
    if ("standalone" in config or run_dir(config) != root
            or state["method"] != config["method"]):
        raise ValueError(f"Not a workflow Run matching config.yaml: {root}")
    check_ancestors(root, config["output_root"])
    return config


def check_round(n):
    if type(n) is not int or n < 0:
        raise ValueError(f"Invalid source round: {n!r}")


def round_finished(state, n):
    return n < state["round"] or (n == state["round"] and state["stage"] in ("test", "done"))


def student_at(root, config, n, *, required=True):
    check_round(n)
    if config.get("reuse_v3") and n == config["resolved_source"]["student"]["round"]:
        source = config["resolved_source"]["student"]
        path, iteration = source["checkpoint"], source["iteration"]
    elif n == 0:
        path, iteration = config["student"].get("model_path"), None
    else:
        record = root / f"checkpoints/round_{n:03}/checkpoint.json"
        checkpoint = read(record) if record.is_file() else {}
        path, iteration = checkpoint.get("inference_model_path"), checkpoint.get("iteration")
        if checkpoint.get("round", n) != n:
            raise ValueError(f"{record}: wrong checkpoint round")
    if required and (not path or not Path(path).is_absolute() or not Path(path).is_dir()):
        raise ValueError(f"{root} R{n}: missing student checkpoint {path}")
    return dict(checkpoint=path, iteration=iteration)


def record_teacher_version(versions, event):
    if event.get("trigger") == "student_learning" and event["status"] in ("adopted", "no_op"):
        versions[event["round"]] = event.get("version_after")


def teacher_at(root, state, n, *, required=True, versions=None):
    check_round(n)
    version = None
    if state["method"] in ("ours", "static_teaching"):
        if n == 0 or state["method"] == "static_teaching" and n <= state["round"]:
            version = 0
        elif round_finished(state, n):
            if versions is None:
                versions = {}
                for path in sorted(root.glob("evolution/evolution_*.json")):
                    record_teacher_version(versions, read(path))
            version = versions.get(n)
    if version is not None:
        directory = snapshot(root, version)
        if directory.is_dir() and any(p.is_file() for p in directory.rglob("*")):
            return dict(version=version, skills=str(directory))
    if required:
        raise ValueError(f"{root} R{n}: no published teacher Skills")
    return dict(version=None, skills=None)


def resolve_sources(config, saved=None):
    """Pin selections on first launch. Resume without re-reading a source Run."""
    source = config.get("source", {})
    if saved is not None and source != saved.get("source", {}):
        raise ValueError("Resume with the saved source Runs and rounds")
    if not source:
        return
    resolved = {}
    for role, choice in source.items():
        if role not in ("student", "teacher") or not isinstance(choice, dict) or not choice.get("run"):
            raise ValueError(f"Invalid source.{role}")
        n = choice.get("round")
        check_round(n)
        origin = (Path(config["output_root"]) / os.path.expandvars(choice["run"])).resolve()
        if saved is not None:
            info = saved["resolved_source"][role]
            if Path(info["run"]) != origin or info["round"] != n:
                raise ValueError(f"Changed source.{role} Run or round: {origin} R{n}")
        else:
            try:
                parent = workflow_config(origin)
            except (OSError, KeyError, ValueError) as error:
                raise ValueError(f"{origin} R{n}: invalid source Run: {error}") from error
            state = read(origin / "state.json")
            if n > state["round"]:
                raise ValueError(f"{origin} R{n}: future round")
            if role == "student":
                if parent["student"]["variant"] != config["student"]["variant"]:
                    raise ValueError(f"{origin} R{n}: student variant mismatch")
                info = student_at(origin, parent, n)
            else:
                if parent["benchmark"]["name"] != config["benchmark"]["name"]:
                    raise ValueError(f"{origin} R{n}: teacher benchmark mismatch")
                info = teacher_at(origin, state, n)
            info.update(run=str(origin), round=n, method=parent["method"])
        if role == "student":
            config["student"]["model_path"] = info["checkpoint"]
        else:
            if config["method"] not in ("ours", "static_teaching"):
                raise ValueError("source.teacher requires ours or static_teaching")
            seed = config["teacher"].get("seed_skills_dir")
            if seed is not None and seed != info["skills"]:
                raise ValueError("source.teacher conflicts with teacher.seed_skills_dir")
            config["teacher"]["seed_skills_dir"] = info["skills"]
        resolved[role] = info
    config["resolved_source"] = resolved
