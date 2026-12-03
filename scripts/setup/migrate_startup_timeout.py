"""Extend the SGLang startup deadline of an existing Helios run."""
import argparse
import os
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile

import yaml

from rsiforteaching.config import load_config, run_dir
from rsiforteaching.state import write


def migrate(target):
    root = run_dir(target)
    path = root / "config.yaml"
    original = path.read_bytes()
    saved = yaml.safe_load(original)
    if target["inference"]["startup_timeout"] != 1800:
        raise ValueError("Expected deployment inference.startup_timeout=1800")
    if saved == target:
        print(f"Already migrated: {root}")
        return
    if saved["inference"]["startup_timeout"] != 600:
        raise ValueError(f"{root}: expected saved inference.startup_timeout=600")
    saved["inference"]["startup_timeout"] = 1800
    if saved != target:
        raise ValueError(f"{root}: other configuration fields also differ")

    (root / "config.before-startup-timeout.yaml").write_bytes(original)
    write(root / "logs/startup-timeout-migration.json", {
        "field": "inference.startup_timeout", "old": 600, "new": 1800,
        "time": datetime.now(timezone.utc).isoformat(),
    })
    with NamedTemporaryFile("w", dir=root, encoding="utf-8", delete=False) as tmp:
        yaml.safe_dump(saved, tmp, allow_unicode=True, sort_keys=False)
    os.replace(tmp.name, path)
    print(f"Migrated: {root} (inference.startup_timeout 600 -> 1800)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--local", required=True)
    args = parser.parse_args()
    migrate(load_config(args.config, "ours", args.local))
