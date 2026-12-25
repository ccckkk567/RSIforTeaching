from copy import deepcopy
import os
import re
from pathlib import Path

import yaml


def merge(a, b):
    result = a.copy()
    for key, value in b.items():
        result[key] = merge(result[key], value) if isinstance(result.get(key), dict) and isinstance(value, dict) else value
    return result


def load_config(path, method=None, local=None, *, student=None, seed=None, condition=None, name=None,
                checkpoint=None):
    path = Path(path).resolve()
    def load(file):
        return yaml.safe_load(file.read_text(encoding="utf-8"))
    spec = load(path)
    config = {}
    default_student = selected_model = None
    for include in spec.pop("includes", []):
        file = (path.parent / include).resolve()
        fragment = load(file)
        if file.parent.name == "models":
            default_student = fragment["student"]["variant"]
            if student is not None:
                models = {p.stem: p for p in file.parent.glob("*.yaml")}
                if student not in models:
                    raise ValueError(f"Unknown student variant: {student}")
                fragment = load(models[student])
                selected_model = fragment["student"]
        config = merge(config, fragment)
    config = merge(config, spec)
    if local:
        config = merge(config, load(Path(local)))
        if student_first(spec) and spec["protocol"] != config["protocol"]:
            raise ValueError("Remove the old protocol override from --local")
    for field in ("standalone", "resolved_source"):
        if field in config:
            raise ValueError(f"{field} is saved by the workflow, not an experiment override")
    for key, value in dict(method=method, seed=seed, condition=condition, name=name).items():
        if value is not None:
            config[key] = value
    if config.get("condition") is None:
        config.pop("condition", None)
    if is_v2(config):
        v3 = config["protocol"] == "appworld_v3"
        if v3 and (config["benchmark"]["data"]["counts"] != dict(train=90, dev=57, test=168, test_challenge=417)
                   or config["benchmark"]["data"]["sources"]["dev"] != "official_dev"
                   or config["benchmark"]["splits"].get("official_dev")):
            raise ValueError("V3 requires official Train90 and Dev57 as feedback only")
        if (config["benchmark"]["version"] != "0.1.3.post1" or config["evaluation"]["independent_dev"] == v3
                or config["student"].get("preserve_history_cot") or not config["student"].get("enable_thinking")
                or config["rounds"] != 9 or config["teaching"]["round_shuffle_seed"] != 42
                or config["learning"]["batch"] != (30 if v3 else 24) or not config["evaluation"]["run_test"]
                or config["evaluation"]["official_dev_rounds"] != ([] if v3 else [0, 3, 6, 9])):
            raise ValueError("Incompatible AppWorld schedule or student history")
        if config["benchmark"]["runner"] != "appworld" or config["benchmark"]["name"] != "appworld":
            raise ValueError("appworld_v2 requires AppWorld")
    if paired_protocol(config):
        bench = config["benchmark"]["runner"]
        finals = ["test", "test_challenge"] if bench == "appworld" else ["test"]
        if ((is_v4(config) and config["protocol"] != f"{bench}_v4") or config["rounds"] != 9 or config["seed"] != 42
                or config["student"].get("preserve_history_cot") or not config["student"].get("enable_thinking")
                or not config["evaluation"]["run_test"] or config["evaluation"]["final_splits"] != finals
                or config["evaluation"].get("shared_r0_run") or config["evaluation"].get("independent_dev")):
            raise ValueError("Expected the fixed nine-round schedule and independent final tests")
    if student_first(config):
        env = config["benchmark"]
        limits = {"max_inspections": 10}
        if is_v5(config):
            limits["policy_chars"] = 1500
        else:
            training = dict(optimizer="adam", lr=5e-6, min_lr=5e-6, weight_decay=0.1,
                            adam_beta1=0.9, adam_beta2=0.98, clip_grad=1.0)
            if any(config["training"].get(k) != v for k, v in training.items()):
                raise ValueError("Expected V6 Adam and learning rate settings")
        for field, maximum in limits.items():
            value = config["learning"][field]
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"Expected learning.{field} between 1 and {maximum}")
        if (env["runner"] != "webshop" or env["name"] != "webshop" or env["world_seed"] != 42
                or env["observation_mode"] != "text_rich" or env["data"]["seed"] != 42
                or env["data"]["counts"] != dict(train=1350, dev=900, test=500)
                or env["prompt"] != "webshop-v5.md" or config["learning"]["batch"] != 150
                or config["teacher"]["prompt_cache"] != "ordered" or config["evaluation"]["official_dev_rounds"]
                or any(config[k]["max_steps"] != 15 for k in ("teaching", "evaluation"))
                or config["interaction"]["format_corrections"] != 0):
            raise ValueError("Expected fixed WebShop splits, action budget and automatic caching")
    if round_teaching(config):
        providers = ("azure_responses", "tinker") if (
            config["protocol"] == "appworld_v4" and config["method"] == "expert_sft"
        ) else ("azure_responses",)
        if (config["teacher"]["expert_format"] != "json_schema" or config["teacher"]["task_reasoning"] != "explicit"
                or config["teacher"]["provider"] not in providers):
            raise ValueError("Expected an explicit teacher supported by this protocol")
        if (any(config[k]["concurrency"] < 1 for k in ("teaching", "evaluation"))
                or not student_first(config) and config["learning"]["reflection_concurrency"] < 1):
            raise ValueError("Positive concurrency required")
        if any(config["training"].get(k) != v for k, v in dict(batch=16, mode="b1", epochs=1, pool="round",
                lr_decay_style="constant", lr_warmup_iters=3, lr_warmup_fraction=None, save_interval="round").items()):
            raise ValueError("This protocol requires B1 with batch 16")
    model = config["student"]
    if student is not None:
        if not selected_model or selected_model["variant"] != student:
            raise ValueError(f"Expected a matching model include for {student}")
        model.update(variant=student, model_args=selected_model["model_args"])
    variant = model["variant"]
    paths = config.pop("model_paths", None)
    path_only_ok = round_teaching(config)
    if checkpoint is not None:
        directory = Path(os.path.expandvars(str(checkpoint))).resolve(strict=True)
        if not directory.is_dir():
            raise ValueError(f"Expected a checkpoint directory: {directory}")
        weight = str(directory)
    elif "student" in config.get("source", {}):
        weight = None  # Resolve the pinned round only when opening a Run.
    elif paths is not None or (not path_only_ok and default_student is not None and variant != default_student):
        weight = (paths or {}).get(variant)
        if not weight:
            raise ValueError(f"Missing model_paths.{variant}")
    elif path_only_ok and variant != default_student:
        weight = None  # Pure path queries need no model. Execution still requires model_paths.
    else:
        weight = model.get("model_path")
    model["model_path"] = str((path.parent / os.path.expandvars(weight)).resolve()) if weight else None
    if config["method"] not in ("ours", "base", "expert_sft", "static_teaching") and not (
            is_v6(config) and config["method"] == "self_training"):
        raise ValueError("Unknown method")
    if config.get("teacher", {}).get("prompt_cache", "legacy") not in ("legacy", "ordered", "explicit"):
        raise ValueError("teacher.prompt_cache must be legacy, ordered or explicit")
    for key in ("assets", "output_root", "project"):
        config[key] = str((path.parent / os.path.expandvars(config[key])).resolve())
    if round_teaching(config):
        teacher = config["teacher"]
        key = paired_version(config) + "_root" if paired_protocol(config) else "v2_root"
        teacher[key] = str((Path(config["project"]) / os.path.expandvars(teacher[key])).resolve())
    if skills := config.get("teacher", {}).get("seed_skills_dir"):
        config["teacher"]["seed_skills_dir"] = str((path.parent / os.path.expandvars(skills)).resolve())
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


def is_v4(config):
    return config.get("protocol") in ("appworld_v4", "webshop_v4")


def is_v5(config):
    return config.get("protocol") == "webshop_v5"


def is_v6(config):
    return config.get("protocol") == "webshop_v6"


def student_first(config):
    return is_v5(config) or is_v6(config)


def paired_version(config):
    return "v6" if is_v6(config) else "v5" if is_v5(config) else "v4"


def paired_protocol(config):
    """Final tests only, paired feedback for Ours after effective updates."""
    return is_v4(config) or student_first(config)


def is_v2(config):
    """V2 and V3 share the frozen-per-round teaching and B1 engine."""
    return config.get("protocol") in ("appworld_v2", "appworld_v3")


def round_teaching(config):
    """One frozen teacher per round, followed by a single B1 segment."""
    return is_v2(config) or paired_protocol(config)


def comparable_config(config):
    view = deepcopy(config)
    if round_teaching(view):
        for section, key in (("teaching", "concurrency"), ("evaluation", "concurrency"),
                             ("learning", "reflection_concurrency")):
            view.get(section, {}).pop(key, None)
    return view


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
    condition = config.get("condition")
    if condition is not None:
        if not isinstance(condition, str) or re.fullmatch(r"seed-\d+", condition):
            raise ValueError("Invalid condition")
        parts.append(condition)
    if any(not isinstance(p, str) or not re.fullmatch(r"[\w.-]+", p) or p in (".", "..") for p in parts):
        raise ValueError("Invalid run name")
    seed = config["seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    return Path(config["output_root"]).joinpath(*parts, f"seed-{seed}")


def check_ancestors(root, output_root):
    for parent in root.parents:
        if (parent / "state.json").exists():
            raise ValueError(f"Run would be nested under {parent}. Choose another name or output_root.")
        if parent == Path(output_root):
            break
