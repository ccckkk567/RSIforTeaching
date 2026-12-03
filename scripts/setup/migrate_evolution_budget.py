"""Explicitly migrate an inactive teaching run to the repaired evolution budget."""
import argparse
import os
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile

import yaml

from rsiforteaching.config import load_config, run_dir
from rsiforteaching.state import read, write


def differences(saved, target, prefix=""):
    for key in sorted(saved.keys() | target.keys()):
        field = f"{prefix}{key}"
        if key not in saved or key not in target:
            yield field
        elif isinstance(saved[key], dict) and isinstance(target[key], dict):
            yield from differences(saved[key], target[key], field + ".")
        elif saved[key] != target[key]:
            yield field


def migrate(target):
    root = run_dir(target)
    state = read(root / "state.json")
    if target["method"] != "ours" or state["method"] != "ours" or state["stage"] != "teaching":
        raise ValueError(f"{root}: expected an ours run in teaching")
    path = root / "config.yaml"
    original = path.read_bytes()
    saved = yaml.safe_load(original)
    teacher = saved["teacher"]
    old = teacher["sampling"]["max_tokens"]
    if target["teacher"]["sampling"]["max_tokens"] != 16384 or target["teacher"].get("evolution_max_tokens") != 32768:
        raise ValueError("Expected teacher.sampling.max_tokens=16384 and target teacher.evolution_max_tokens=32768")
    if saved == target:
        print(f"Already migrated: {root}")
        return
    teacher.setdefault("evolution_max_tokens", 32768)
    diff = list(differences(saved, target))
    if diff:
        raise ValueError(f"{root}: configuration differs at {', '.join(diff)}")

    backup = root / "config.before-evolution-repair.yaml"
    if not backup.exists():
        backup.write_bytes(original)
    write(root / "logs/evolution-repair.json", {
        "field": "teacher.evolution_max_tokens", "old_effective": old, "new": 32768,
        "time": datetime.now(timezone.utc).isoformat(),
        **{key: state[key] for key in ("round", "stage", "version", "consumed_memory", "consumed_reflections")},
        "changes": ["Defer verifier read deadline to caller", "Increase evolution output budget",
                    "Base skill corrections on the published snapshot",
                    "Retry failed evolution interval before backlog and new teaching tasks"],
    })
    with NamedTemporaryFile("w", dir=root, encoding="utf-8", delete=False) as tmp:
        yaml.safe_dump(saved, tmp, allow_unicode=True, sort_keys=False)
    os.replace(tmp.name, path)
    print(f"Migrated: {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--local", required=True)
    parser.add_argument("--method", required=True, choices=["ours"])
    args = parser.parse_args()
    migrate(load_config(args.config, args.method, args.local))
