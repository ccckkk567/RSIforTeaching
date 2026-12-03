"""Switch an existing Helios run to disabled tracking before resuming it."""
import argparse
import fcntl
import os
from tempfile import NamedTemporaryFile

import yaml

from migrate_startup_timeout import migrate as migrate_startup_timeout
from rsiforteaching.config import load_config, run_dir


def disable(target):
    root = run_dir(target)
    if target["tracking"]["mode"] != "disabled":
        raise ValueError("Expected deployment tracking.mode=disabled")
    with (root / ".helios.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Run is busy: {root}")

        path = root / "config.yaml"
        original = path.read_bytes()
        saved = yaml.safe_load(original)
        if saved == target:
            print(f"Already disabled: {root}")
            return
        online = {**target, "tracking": {**target["tracking"], "mode": "online"}}
        if saved != online:
            # Bring runs still on the 600s deadline through the previous migration first.
            migrate_startup_timeout(online)
            original = path.read_bytes()
            saved = yaml.safe_load(original)

        (root / "config.before-disable-swanlab.yaml").write_bytes(original)
        saved["tracking"]["mode"] = "disabled"
        with NamedTemporaryFile("w", dir=root, encoding="utf-8", delete=False) as tmp:
            yaml.safe_dump(saved, tmp, allow_unicode=True, sort_keys=False)
        os.replace(tmp.name, path)
        print(f"Disabled SwanLab: {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--local", required=True)
    args = parser.parse_args()
    disable(load_config(args.config, "ours", args.local))
