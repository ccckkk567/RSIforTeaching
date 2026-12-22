"""Extend the pinned V2 schedule and seed V3 with checked same-round Expert records."""
import argparse
import itertools
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from rsiforteaching.config import load_config, run_dir
from rsiforteaching.data.expert import collection_protocol, expert_data, expert_root, ordered_tasks
from rsiforteaching.data.manifests import bind_v2_inputs, manifest_tasks
from rsiforteaching.state import append, read, rows, write


def extend(groups, extra, difficulty):
    buckets = [g.copy() for g in groups]
    balance = [Counter(difficulty[t] for t in g) for g in buckets]
    rng = random.Random(42)
    for scenario in sorted({t.partition("_")[0] for t in extra}):
        variants = sorted(t for t in extra if t.partition("_")[0] == scenario)
        if variants != [f"{scenario}_{i}" for i in (1, 2, 3)]:
            raise ValueError("Expected three variants per added scenario")
        scores = {p: sum(balance[j][difficulty[t]] for j, t in enumerate(p))
                  for p in itertools.permutations(variants)}
        choice = rng.choice([p for p, v in scores.items() if v == min(scores.values())])
        for j, task in enumerate(choice):
            buckets[j].append(task)
            balance[j][difficulty[task]] += 1
    rounds = [buckets[i % 3].copy() for i in range(9)]
    for i, tasks in enumerate(rounds):
        random.Random(42 + i).shuffle(tasks)
    return dict(seed=42, groups=buckets, rounds=rounds, group_difficulty=balance)


def prepare_splits(old, new, apply):
    bench = new["benchmark"]
    data = Path(bench["data_root"]) / "data"
    prior = old["benchmark"]
    train = list(manifest_tasks(prior, "teaching"))
    extra = list(manifest_tasks(prior, "dev"))
    official = (data / "datasets/train.txt").read_text().splitlines()
    if sorted(train + extra) != sorted(official) or len(set(official)) != 90:
        raise ValueError("V2 teaching + feedback must partition official Train")
    for split, source in (("dev", "dev"), ("test", "test_normal"), ("test_challenge", "test_challenge")):
        if sorted(manifest_tasks(bench, split)) != sorted((data / f"datasets/{source}.txt").read_text().splitlines()):
            raise ValueError(f"Wrong official split: {split}")
    difficulty = {t: int(read(data / "tasks" / t / "ground_truth/metadata.json")["difficulty"]) for t in official}
    previous = read(Path(prior["splits"]["train"]).with_name("schedule.json"))
    schedule = extend(previous["groups"], extra, difficulty)
    dest = Path(bench["splits"]["train"]).parent
    files = {"train.txt": "\n".join(official) + "\n",
             "schedule.json": json.dumps(schedule, indent=2, sort_keys=True) + "\n"}
    if apply and not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "v3"
            stage.mkdir()
            for name, content in files.items():
                (stage / name).write_text(content, encoding="utf8")
            stage.rename(dest)
    for name, content in files.items():
        if (dest / name).read_text(encoding="utf8") != content:
            raise ValueError(f"Different manifest kept: {dest / name}")
    print("V3 difficulty", schedule["group_difficulty"])


def expert_settings(cfg):
    # Compare pinned prompt contents, not the old cluster's absolute paths.
    cfg = collection_protocol(cfg)
    cfg["teacher"].pop("v2_root")
    cfg["student"].pop("model_path")
    return (cfg["method"], cfg["seed"], cfg["teacher"], cfg["student"], cfg["interaction"],
            cfg["teaching"], cfg["training"]["sequence_length"], cfg["v2_inputs"]["prompts"],
            cfg["v2_inputs"]["solver"], cfg["benchmark"]["version"], cfg["benchmark"]["runner"])


def source_round(old, new, n):
    src = expert_root(old) / f"round_{n:03}"
    saved = yaml.safe_load((src / "config.yaml").read_text(encoding="utf8"))
    if (saved["protocol"] != "appworld_v2" or expert_settings(saved) != expert_settings(new)
            or saved["v2_inputs"]["rounds"] != old["v2_inputs"]["rounds"]):
        raise ValueError(f"Incompatible source configuration: {src}")
    info, entries = expert_data(old, n)
    indexed = list(rows(src / "demonstrations/index.jsonl"))
    if len(indexed) != len(entries) or info["passed"] != len(entries) or info["total"] != 24:
        raise ValueError(f"Inconsistent index or counts: {src}")
    index = {r["id"]: r for r in entries}
    reports = []
    for uid in info["results"]:
        if not uid.isalnum():
            raise ValueError(f"Unexpected rollout ID: {uid}")
        folder = src / "rollouts" / uid
        r = read(folder / "result.json")
        # Four failed R1 trials retained their original cluster prefix. Never follow it.
        recorded = Path(r["directory"])
        relocated = (n == 1 and not r["task_success"] and
                     recorded.parts[-7:] == folder.parts[-7:])
        if ((recorded != folder and not relocated) or r["student"] != saved["student"]["model_path"]
                or r["teacher_version"] is not None or read(folder / "task.json")["task_id"] != r["task"]
                or read(folder / "agent.json") != r["agent"] or r["agent"]["success"] != r["task_success"]
                or (r["task_success"] and index[uid] != r)):
            raise ValueError(f"Changed source report or index: {folder}")
        events = list(rows(folder / "trajectory.jsonl"))
        decisions = [e["step_index"] for e in events if e["event"] == "decision"]
        observed = [e["step_index"] for e in events if e["event"] == "observation"]
        if (decisions != list(range(len(decisions))) or observed != decisions[:len(observed)]
                or len(list(rows(folder / "teaching_log.jsonl"))) != len(decisions)
                or (r["task_success"] and (not observed or observed != decisions))):
            raise ValueError(f"Incomplete trajectory: {folder}")
        reports.append(dict(r, directory=str(folder)))
    return reports


FILES = ("trajectory.jsonl", "teaching_log.jsonl", "task.json", "agent.json")


def seed_round(new, n, reports, apply):
    root = expert_root(new) / f"round_{n:03}"
    model = new["student"]["model_path"]
    order = ordered_tasks(new, n)
    if len(reports) != 24 or len(set(order) - {r["task"] for r in reports}) != 6:
        raise ValueError(f"Unexpected overlap R{n}")
    origin = dict(protocol="appworld_v2", round=n, source=str(Path(reports[0]["directory"]).parents[1]),
                  original_student=reports[0]["student"], results=[r["id"] for r in reports])
    copies = [dict(r, directory=str(root / "rollouts" / r["id"]), student=model) for r in reports]
    if apply and not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root.parent) as tmp:
            stage = Path(tmp) / "seed"
            stage.mkdir()
            (stage / "config.yaml").write_text(yaml.safe_dump(new), encoding="utf8")
            write(stage / "state.json", dict(round=n, stage="teaching", student=model))
            write(stage / "reuse.json", origin)
            for source, report in zip(reports, copies, strict=True):
                target = stage / "rollouts" / report["id"]
                write(target / "result.json", report)
                for name in FILES:
                    shutil.copyfile(Path(source["directory"]) / name, target / name)
                if report["task_success"]:
                    append(stage / "demonstrations/index.jsonl", report)
            stage.rename(root)
    if (read(root / "reuse.json") != origin or
            collection_protocol(yaml.safe_load((root / "config.yaml").read_text())) != collection_protocol(new)):
        raise ValueError(f"Changed V3 collection: {root}")
    index = list(rows(root / "demonstrations/index.jsonl"))
    for source, report in zip(reports, copies, strict=True):
        folder = Path(report["directory"])
        if (read(folder / "result.json") != report
                or [x for x in index if x["id"] == report["id"]] != ([report] if report["task_success"] else [])
                or any((folder / k).read_bytes() != (Path(source["directory"]) / k).read_bytes() for k in FILES)):
            raise ValueError(f"Changed V3 copy: {folder}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", required=True)
    parser.add_argument("--apply", action="store_true", help="Publish missing V3 files only")
    parser.add_argument("--splits-only", action="store_true", help="Prepare Train90 without accessing Expert Runs")
    args = parser.parse_args()
    old, new = [load_config(f"configs/experiments/appworld-v{v}.yaml", "expert_sft", args.local)
                for v in (2, 3)]
    bind_v2_inputs(old, expert=True)
    old["training"]["expert_root"] = str(expert_root(old))
    prepare_splits(old, new, args.apply)
    if args.splits_only:
        return
    bind_v2_inputs(new, expert=True)
    batches = [source_round(old, new, n) for n in range(1, 7)]
    if len({r["id"] for batch in batches for r in batch}) != 144:
        raise ValueError("Repeated Expert ID across rounds")
    for n, batch in enumerate(batches, 1):
        seed_round(new, n, batch, args.apply)
    for n in range(1, 10):
        root = expert_root(new) / f"round_{n:03}"
        existing = [read(f) for f in root.glob("rollouts/*/result.json")]
        tasks = {r["task"] for r in existing}
        if len(existing) != len(tasks) or not tasks.issubset(ordered_tasks(new, n)):
            raise ValueError(f"Unexpected records R{n}")
        print(f"R{n}: {len(existing)} present, {sum(r['task_success'] for r in existing)} passed, "
              f"{30-len(existing)} pending")
    for size in ("0.8B", "4B"):
        for method in ("base", "ours", "static_teaching", "expert_sft"):
            cfg = load_config("configs/experiments/appworld-v3.yaml", method, args.local, student="qwen3.5-"+size)
            bind_v2_inputs(cfg)
            print(run_dir(cfg), "existing" if run_dir(cfg).exists() else "not started")


if __name__ == "__main__":
    main()
