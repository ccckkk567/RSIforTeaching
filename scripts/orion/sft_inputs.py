"""Read-only AppWorld Expert inputs. Only the isolated study is writable."""
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from rsiforteaching.data.dataset import examples
from rsiforteaching.data.expert import expert_data
from rsiforteaching.evaluation.metrics import appworld_tasks, require_valid_report
from rsiforteaching.state import read, rows, write
from rsiforteaching.student.harness import token_length


def groups(tasks):
    by_scenario = defaultdict(list)
    for task in tasks:
        scenario, suffix = task.split("_")
        if not scenario.isalnum() or suffix not in ("1", "2", "3"):
            raise ValueError(f"Invalid task {task}")
        by_scenario[scenario].append(task)
    result = [[], [], []]
    rng = random.Random(42)
    for scenario in sorted(by_scenario):
        variants = sorted(by_scenario[scenario])
        if len(set(variants)) != 3 or len(variants) != 3:
            raise ValueError(f"Incomplete or duplicated scenario {scenario}")
        rng.shuffle(variants)
        for group, task in zip(result, variants):
            group.append(task)
    return result


def manifest(config, study, split, historical):
    bench = config["benchmark"]
    target = study / "data" / f"{split}.txt"
    if target.exists():
        bench["splits"][split] = str(target)
    if not historical:
        historical = appworld_tasks(bench, split)
    groups(historical)
    if len(historical) != bench["data"]["counts"][split]:
        raise ValueError(f"Invalid {split} task count")
    if target.exists() and appworld_tasks(bench, split) != historical:
        raise ValueError(f"Study split changed: {target}")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=target.parent, delete=False, encoding="utf8") as f:
            f.write("\n".join(historical) + "\n")
        os.replace(f.name, target)
    bench["splits"][split] = str(target)
    return historical


def reports_for(config, d, archive):
    root = Path(config["training"]["expert_root"]) / f"round_{d:03}"
    if not root.is_dir():
        raise FileNotFoundError(root)
    if archive and not (root / "collection.json").exists():
        reports = [read(p) for p in sorted(root.glob("rollouts/*/result.json"))]
    else:
        info, entries = expert_data(config, d)
        reports = [read(root / "rollouts" / uid / "result.json") for uid in info["results"]]
        if ([r["id"] for r in reports] != info["results"] or [r["task"] for r in reports] != info["tasks"]
                or [r for r in reports if r["task_success"]] != entries
                or info["passed"] != len(entries) or info["total"] != len(reports)):
            raise ValueError(f"Inconsistent collection/index/results: {root}")
    tasks = set(appworld_tasks(config["benchmark"], "train"))
    actual = {r["task"] for r in reports}
    if actual != tasks or len(reports) != len(tasks) or len({r["id"] for r in reports}) != len(tasks):
        raise ValueError(f"{root}: duplicate or missing tasks {tasks - actual}, extra {actual - tasks}")
    for r in reports:
        require_valid_report(r)
        if Path(r["id"]).name != r["id"] or r["id"] in ("", ".."):
            raise ValueError("Invalid rollout ID")
        if (r["phase"] != "teaching" or r["round"] != d or r["scenario_id"] != r["task"].split("_")[0]
                or r["task_success"] is not (r["status"] == "passed")):
            raise ValueError(f"Invalid D{d} result: {r['task']}")
        r["directory"] = str(root / "rollouts" / r["id"])
    return {r["task"]: r for r in reports}


def source(config, old, d, archive, count_tokens):
    reports = reports_for(config, d, archive)
    path = old / "datasets" / f"round_{d:03}" / "train.jsonl"
    by_id = defaultdict(list)
    for row in rows(path):
        by_id[row["metadata"]["rollout_id"]].append(row)
    selected = {t: r for t, r in reports.items() if r["task_success"]}
    expected = {r["id"] for r in selected.values()}
    if path.exists() and set(by_id) != expected:
        raise ValueError(f"{path}: missing or extra rollout IDs {set(by_id) ^ expected}")
    model = config["student"]["model_path"]
    success = {}
    for task, report in selected.items():
        uid = report["id"]
        data = sorted(by_id[uid], key=lambda x: x["metadata"]["step_index"])
        if not path.exists():
            data = list(examples(report))
        indices = [x["metadata"]["step_index"] for x in data]
        if not data or len(set(indices)) != len(indices):
            raise ValueError(f"Missing or duplicate steps: {uid}")
        if (Path(report["directory"]) / "trajectory.jsonl").exists() and path.exists():
            original = list(examples(report))
            if indices != [x["metadata"]["step_index"] for x in original] or any(
                    a["messages"] != b["messages"] or a["tools"] != b["tools"]
                    for a, b in zip(original, data)):
                raise ValueError(f"Export differs from accepted trajectory: {uid}")
        success[task] = []
        for x in data:
            msgs = x["messages"]
            if (msgs[-1]["role"] != "assistant" or msgs[-1]["step_loss_mask"] != 1 or
                    any(m["step_loss_mask"] != 0 or m.get("reasoning_content")
                        for m in msgs[:-1] if m["role"] == "assistant")):
                raise ValueError(f"Invalid supervision: {uid}")
            x["metadata"].update(source_round=d, task_id=task)
            tokens = None
            if count_tokens:
                length = token_length(msgs, x["tools"], model, False)
                tokens = length - token_length(msgs[:-1], x["tools"], model, True)
                if tokens <= 0 or length > config["training"]["sequence_length"]:
                    raise ValueError(f"Invalid SFT length: {uid}")
            success[task].append((x, tokens))
    return reports, success


def flatten(pool):
    return [row for task in sorted(pool) for row in pool[task]]


def save_data(path, data, model, extend=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join((json.dumps(x, ensure_ascii=False) + "\n").encode() for x, _ in data)
    previous = path.read_bytes() if path.exists() else None
    if previous != payload:
        if previous is not None and not (extend and payload.startswith(previous)):
            raise ValueError(f"Would change existing study input: {path}")
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            f.write(payload)
        os.replace(f.name, path)
    tokens = sum(n for _, n in data) if all(n is not None for _, n in data) else None
    return dict(path=str(path), student=model, samples=len(data), supervised_target_tokens=tokens,
                enable_thinking=True)


def prepare(config, study, old, last, archive=False, count_tokens=True):
    expert = Path(config["training"]["expert_root"])
    first = expert / "round_001"
    history = old / "datasets/round_001/dataset.json"
    model = config["student"]["model_path"]
    if history.exists():
        historical = read(history)["student"]
        if not model and archive and not count_tokens:
            model = config["student"]["model_path"] = historical
        if not model or Path(model).resolve() != Path(historical).resolve():
            raise ValueError(f"R0 does not match {history}")
    if not model or (count_tokens and not Path(model).is_dir()):
        raise ValueError(f"Missing R0: {model}")
    if (first / "collection.json").exists():
        order = read(first / "collection.json")["tasks"]
        permutation = list(range(len(order)))
        random.Random(42).shuffle(permutation)
        tasks = [task for _, task in sorted(zip(permutation, order))]
    elif archive:
        tasks = sorted(read(p)["task"] for p in first.glob("rollouts/*/result.json"))
    else:
        raise FileNotFoundError(first / "collection.json")
    schedule = groups(manifest(config, study, "train", tasks))
    path = study / "plan.json"
    previous = read(path) if path.exists() else None
    plan = dict(groups=schedule, student=model, sources=[], rounds=[], last_round=0)
    latest, stream = {}, []
    print("R fresh samples batches cumulative pool pool_steps dropped")
    for d in range(1, last // 3 + 1):
        try:
            reports, success = source(config, old, d, archive, count_tokens)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            if d == 1:
                raise
            plan["unavailable"] = f"D{d}: {exc}"
            print(plan["unavailable"])
            break
        plan["sources"].append({t: dict(id=r["id"], success=r["task_success"]) for t, r in reports.items()})
        for j, group in enumerate(schedule):
            k = (d - 1) * 3 + j + 1
            fresh = {t: success[t] for t in group if t in success}
            latest.update(fresh)
            data = flatten(fresh)
            pool = flatten(latest)
            entry = dict(round=k, source=d, fresh_tasks=len(fresh), pool_tasks=len(latest), pool_steps=len(pool),
                         fresh=save_data(study / f"data/fresh/R{k:02}.jsonl", data, model))
            if k % 3 == 0:
                entry["pool"] = save_data(study / f"data/pool/R{k:02}.jsonl", pool, model)
            random.Random(41 + k).shuffle(data)
            start = len(stream)
            stream.extend(data[:len(data) // 16 * 16])
            entry.update(start=start, end=len(stream), batches=len(data) // 16, dropped=len(data) % 16)
            plan["rounds"].append(entry)
            print(k, len(fresh), len(data), entry["batches"], len(stream) // 16, len(latest), len(pool), entry["dropped"])
        plan["last_round"] = 3 * d
    if previous:
        for key in ("sources", "rounds"):
            if previous[key] != plan[key][:len(previous[key])]:
                raise ValueError(f"Cannot shorten or change study {key}")
        if previous["groups"] != schedule or previous["student"] != model:
            raise ValueError("Study schedule or R0 changed")
    plan["stream"] = save_data(study / "data/b1/train.jsonl", stream, model, extend=True)
    write(path, plan)
    return plan
