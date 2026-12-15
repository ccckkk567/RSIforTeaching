"""Build a job-local overlay from the installed launchers, leaving site files untouched."""
import os
import sys
from pathlib import Path

import yaml


bench, root, destination = sys.argv[1:]
site = Path("configs/local")
path = site / f"{bench}.yaml"
if bench == "alfworld" and not path.exists():
    path = site / "alfworld-4B.yaml"
settings = yaml.safe_load(path.read_text(encoding="utf8"))
settings["output_root"] = root
paths = settings.setdefault("model_paths", {})
if default := settings.get("student", {}).get("model_path"):
    paths.setdefault("qwen3.5-4B", default)
shared = site / "alfworld.yaml"
if bench == "appworld" and shared.is_file():
    shared_paths = yaml.safe_load(shared.read_text(encoding="utf8")).get("model_paths", {})
    for variant, model in shared_paths.items():
        if model:
            paths.setdefault(variant, model)
for size in ("0.8B", "4B"):
    old = site / f"alfworld-{size}.yaml"
    if "qwen3.5-" + size not in paths and old.exists():
        model = yaml.safe_load(old.read_text(encoding="utf8"))["student"].get("model_path")
        if model:
            paths.setdefault("qwen3.5-" + size, model)
    installed = Path(os.environ["WORK"]) / "models" / f"Qwen3.5-{size}"
    if installed.is_dir():
        paths.setdefault("qwen3.5-" + size, str(installed))
if not paths:
    settings.pop("model_paths")
student = settings.setdefault("student", {})
student.update(api_url_env="RSI_STUDENT_API_URL", api_key_env="RSI_STUDENT_API_KEY")
for section, key in (("inference", "python"), ("training", "python"), ("training", "slime_path")):
    value = os.path.expandvars(settings[section][key])
    if not Path(value).is_absolute():
        raise ValueError(f"Expected absolute {section}.{key}")
    settings[section][key] = value
for name, section, field in (("TEACH_CONCURRENCY", "teaching", "concurrency"),
                             ("REFLECTION_CONCURRENCY", "learning", "reflection_concurrency")):
    if name in os.environ:
        value = int(os.environ[name])
        if value < 1:
            raise ValueError(name)
        settings.setdefault(section, {})[field] = value
Path(destination).write_text(yaml.safe_dump(settings), encoding="utf8")
