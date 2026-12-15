import os
import re
from pathlib import Path

import yaml


def merge(a, b):
    result = a.copy()
    for key, value in b.items():
        result[key] = merge(result[key], value) if isinstance(result.get(key), dict) and isinstance(value, dict) else value
    return result


def load_config(path, method=None, local=None):
    path = Path(path).resolve()
    def load(file):
        return yaml.safe_load(file.read_text(encoding="utf-8"))
    spec = load(path)
    config = {}
    for include in spec.pop("includes", []):
        config = merge(config, load(path.parent / include))
    config = merge(config, spec)
    if local:
        config = merge(config, load(Path(local)))
    config["method"] = method or config["method"]
    if config["method"] not in ("ours", "base", "expert_sft", "static_teaching"):
        raise ValueError("Unknown method")
    if config.get("teacher", {}).get("prompt_cache", "legacy") not in ("legacy", "ordered", "explicit"):
        raise ValueError("teacher.prompt_cache must be legacy, ordered or explicit")
    for key in ("assets", "output_root", "project"):
        config[key] = str((path.parent / os.path.expandvars(config[key])).resolve())
    if seed := config.get("teacher", {}).get("seed_skills_dir"):
        config["teacher"]["seed_skills_dir"] = str((path.parent / os.path.expandvars(seed)).resolve())
    for section in ("inference", "training"):
        executable = config.get(section, {}).get("python")
        if executable and executable.startswith(("./", "../")):
            config[section]["python"] = str((path.parent / executable).resolve())
    if config["benchmark"].get("data_root"):
        config["benchmark"]["data_root"] = str((path.parent / os.path.expandvars(config["benchmark"]["data_root"])).resolve())
    for split, value in config["benchmark"]["splits"].items():
        if value:
            config["benchmark"]["splits"][split] = str((path.parent / os.path.expandvars(value)).resolve())
    return config


def required(mapping, key):
    value = mapping.get(key)
    if value is None or value == "":
        raise ValueError(f"Configure {key} for this stage")
    return value


def student_environment(config):
    env = os.environ.copy()
    env.pop("AZURE_OPENAI_API_KEY", None)
    if name := config.get("teacher", {}).get("api_key_env"):
        env.pop(name, None)
    return env


def run_dir(config):
    parts = [config["name"], config["benchmark"]["name"], config["student"]["variant"], config["method"]]
    if any(not re.fullmatch(r"[\w.-]+", p) or p in (".", "..") for p in parts):
        raise ValueError("Invalid run name")
    return Path(config["output_root"]).joinpath(*parts)
