import json
import random
from pathlib import Path

from rsiforteaching.config import is_v2, is_v4
from rsiforteaching.evaluation.metrics import appworld_tasks


def manifest_tasks(bench, phase):
    split = "train" if phase == "teaching" else phase
    data = bench.get("data", {})
    if bench["runner"] == "appworld":
        tasks = dict.fromkeys(appworld_tasks(bench, phase))
    elif bench["runner"] == "webshop":
        path = Path(bench["splits"][split])
        ids = path.read_text(encoding="utf8").splitlines()
        tasks = dict.fromkeys(ids)
        low, high = {"train": (1500, None), "dev": (500, 1500), "test": (0, 500)}[split]
        if (len(ids) != len(tasks) or split == "test" and ids != list(map(str, range(500)))
                or any(str(int(i)) != i or int(i) < low or (high and int(i) >= high) for i in ids)):
            raise ValueError(f"Invalid WebShop {split} manifest")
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


def v4_prompts(config):
    common = Path(config["teacher"]["v4_root"]) / "prompts"
    prompts = {p.stem: p.read_text(encoding="utf8") for p in common.glob("*.md")}
    prompts["action"] = (Path(config["assets"]) / "teacher/v4/action.md").read_text(encoding="utf8")
    return prompts


def bind_v2_inputs(config, *, expert=False):
    """Pin the actual ordered IDs and fixed instructions, without reading task solutions."""
    if is_v4(config):
        bench = config["benchmark"]
        names = [] if config["method"] == "base" else ["train"]
        if not expert:
            if config["method"] == "ours":
                names.append("dev")
            names.extend(config["evaluation"]["final_splits"])
        ids = {s: list(manifest_tasks(bench, "teaching" if s == "train" else s)) for s in names}
        assets = Path(config["assets"])
        prompts = v4_prompts(config)
        solver = [(assets / "student/prompts" / name).read_text(encoding="utf8")
                  for name in ("system.md", bench["prompt"])]
        config["v4_inputs"] = dict(splits=ids, prompts=prompts, solver=solver)
        if bench["runner"] == "appworld" and "train" in ids:
            schedule = Path(bench["splits"]["train"]).with_name("schedule.json")
            schedule = json.loads(schedule.read_text(encoding="utf8"))
            validate_schedule(schedule, ids["train"], 30)
            if {t.partition("_")[0] for t in ids["train"]} & {t.partition("_")[0] for t in ids.get("dev", [])}:
                raise ValueError("Overlapping teaching and feedback scenarios")
            config["v4_inputs"]["rounds"] = schedule["rounds"]
        return
    if not is_v2(config):
        return
    benchmark = config["benchmark"]
    v3 = config["protocol"] == "appworld_v3"
    splits = ("train", "dev", "test", "test_challenge") if v3 else ("train", "dev", "official_dev", "test")
    if expert:
        splits = ("train",)
    ids = {s: list(manifest_tasks(benchmark, "teaching" if s == "train" else s)) for s in splits}
    if "dev" in ids:
        groups = [{t.partition("_")[0] for t in ids[s]} for s in ("train", "dev")]
        if tuple(map(len, groups)) != ((30, 19) if v3 else (24, 6)) or groups[0] & groups[1]:
            raise ValueError("Invalid teaching/feedback scenario partition")
    schedule = Path(benchmark["splits"]["train"]).with_name("schedule.json")
    task_order(ids["train"], config, "teaching", 1)
    prompts = Path(config["teacher"]["v2_root"]) / "prompts"
    solver = Path(config["assets"]) / "student/prompts"
    fixed = {p.stem: p.read_text(encoding="utf8") for p in sorted(prompts.glob("*.md"))}
    config["v2_inputs"] = dict(splits=ids, rounds=json.loads(schedule.read_text(encoding="utf8"))["rounds"],
                               prompts=fixed, solver=[(solver / p).read_text(encoding="utf8")
                                                      for p in ("system.md", benchmark["prompt"])])


def task_order(tasks, config, phase, n):
    if is_v4(config):
        split = "train" if phase == "teaching" else phase
        order = config["v4_inputs"]["splits"][split]
        if config["benchmark"]["runner"] == "webshop" and split in ("train", "dev"):
            width, left = divmod(len(order), config["rounds"])
            if left or not 1 <= n <= config["rounds"]:
                raise ValueError(f"Invalid {split} round {n}")
            return order[(n-1)*width:n*width]
        if split == "train":
            return config["v4_inputs"]["rounds"][n-1]
        return list(order)
    if phase == "teaching" and is_v2(config):
        path = Path(config["benchmark"]["splits"]["train"]).with_name("schedule.json")
        schedule = json.loads(path.read_text(encoding="utf8"))
        if "v2_inputs" in config and schedule["rounds"] != config["v2_inputs"]["rounds"]:
            raise ValueError(f"Schedule changed after initialization: {path}")
        if not 1 <= n <= 9:
            raise ValueError(f"Invalid teaching round {n}")
        validate_schedule(schedule, tasks, 30 if config["protocol"] == "appworld_v3" else 24)
        return schedule["rounds"][n - 1]
    order = list(tasks)
    if phase == "teaching" and (seed := config["teaching"].get("round_shuffle_seed")) is not None:
        random.Random(seed + n - 1).shuffle(order)
    return order


def validate_schedule(schedule, tasks, width):
    groups = schedule["groups"]
    if (schedule["seed"] != 42 or len(groups) != 3
            or any(len(g) != width or len({t.rsplit("_", 1)[0] for t in g}) != width for g in groups)
            or sorted(sum(groups, [])) != sorted(tasks) or len(schedule["rounds"]) != 9):
        raise ValueError("Invalid teaching schedule")
    for i, saved in enumerate(schedule["rounds"]):
        expected = groups[i % 3].copy()
        random.Random(42 + i).shuffle(expected)
        if saved != expected:
            raise ValueError(f"Changed schedule R{i+1}")
