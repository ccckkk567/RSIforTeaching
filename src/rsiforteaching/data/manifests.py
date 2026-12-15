import random
from pathlib import Path

from rsiforteaching.evaluation.metrics import appworld_tasks


def manifest_tasks(bench, phase):
    split = "train" if phase == "teaching" else phase
    data = bench.get("data", {})
    if bench["runner"] == "appworld":
        tasks = dict.fromkeys(appworld_tasks(bench, phase))
    else:
        prefix = data.get("prefixes", {}).get(split, "train" if split == "train" else "valid_seen")
        manifest = Path(bench["splits"][split])
        root = Path(bench["data_root"]).resolve()
        tasks = {}
        for entry in manifest.read_text(encoding="utf8").splitlines():
            p = Path(entry)
            game = (root / p).resolve(strict=True)
            if not game.is_relative_to(root / prefix) or p.name != "game.tw-pddl" or p != game.relative_to(root):
                raise ValueError(f"Invalid ALFWorld game in {manifest}: {entry}")
            key = p.parent.as_posix()
            if key in tasks:
                raise ValueError(f"Duplicate task {key}")
            tasks[key] = game
    expected = data.get("counts", {}).get(split)
    if expected is None and bench["runner"] == "alfworld":
        expected = 64 if split == "train" else 32
    if expected is not None and len(tasks) != expected:
        raise ValueError(f"Unexpected {split} manifest size: {len(tasks)}, expected {expected}")
    return tasks


def task_order(tasks, config, phase, n):
    order = list(tasks)
    if phase == "teaching" and (seed := config["teaching"].get("round_shuffle_seed")) is not None:
        random.Random(seed + n - 1).shuffle(order)
    return order
