"""Offline WebShop ablations. No interaction, teacher or evaluation calls."""
import argparse
import asyncio
from copy import deepcopy
import json
import math
import random
import os
from pathlib import Path

from rsiforteaching.attempts import attempt
from rsiforteaching.config import is_v5, is_v6, load_config, run_dir
from rsiforteaching.data.dataset import examples
from rsiforteaching.data.expert import ordered_tasks
from rsiforteaching.integrations import b1
from rsiforteaching.state import read, rows, update, write
from rsiforteaching.student.harness import token_length
from rsiforteaching.workflows.experiment import initialize
from rsiforteaching.workflows.sources import student_at, workflow_config


def prefix_examples(report, suffix, cfg, length=token_length):
    """Each retained action is a separate target, just like each teacher action."""
    k = report["start_step"]
    if not report["demo_success"] or not report["task_success"] or report["round"] != 1:
        raise ValueError("Only successful R1 interventions are eligible")
    if not suffix or [s["metadata"]["step_index"] for s in suffix] != list(range(k, k+len(suffix))):
        raise ValueError("Non-contiguous teacher suffix")
    if not k:
        return
    folder = Path(report["directory"]) / "attempt"
    actual = {x["step_index"]: x["result"] for x in rows(folder/"trajectory.jsonl")
              if x["event"] == "observation" and x["step_index"] < k}
    replay = suffix[0]["messages"][:-1]
    previous = [m for m in replay if m["role"] == "assistant"]
    if len(previous) != k or len(actual) != k:
        raise ValueError("Incomplete replay")
    index = 0
    for sample in examples(dict(report, directory=str(folder))):
        meta = sample["metadata"]
        if index == k:
            break
        messages = sample["messages"]
        if (meta["step_index"] != index or meta["response_source"] != "student"
                or actual[index]["completed"] or messages[-1]["content"] != previous[index]["content"]
                or messages[:-1] != replay[:len(messages)-1]):
            raise ValueError("Attempt does not match retained student steps")
        model = report["student"]
        total = length(messages, sample["tools"], model, False, True)
        prompt = length(messages[:-1], sample["tools"], model, True, True)
        if not prompt < total <= cfg["training"]["sequence_length"]:
            raise ValueError("Invalid prefix target length")
        meta.update(task_id=report["task"], source_round=1, target_tokens=total-prompt)
        yield sample
        index += 1
    if index != k:
        raise ValueError("Missing accepted prefix actions")


def independent_examples(report, cfg, length):
    folder = Path(report["directory"]) / "attempt"
    agent = read(folder/"agent.json")
    if (report["student_success"] is not True or report["task_success"] is not True
            or report["demo_success"] is not None or report["start_step"] is not None
            or not agent["success"] or not agent["completed"]):
        raise ValueError("Expected an independent student success")
    actions = [x for x in rows(folder/"trajectory.jsonl") if x["event"] == "observation"]
    samples = list(examples(dict(report, directory=str(folder))))
    if not samples or len(samples) != len(actions):
        raise ValueError("Incomplete successful attempt")
    for i, (row, event) in enumerate(zip(samples, actions)):
        meta, messages = row["metadata"], row["messages"]
        if (meta["response_source"] != "student" or meta["step_index"] != i or event["step_index"] != i
                or event["result"]["completed"] != (i == len(samples)-1)):
            raise ValueError("Unexpected student action sequence")
        model = report["student"]
        total = length(messages, row["tools"], model, False, True)
        prompt = length(messages[:-1], row["tools"], model, True, True)
        if not prompt < total <= cfg["training"]["sequence_length"]:
            raise ValueError("Invalid student target length")
        meta.update(task_id=report["task"], source_round=1, target_tokens=total-prompt)
    return samples


def dataset_for(root, origin, cfg, n, *, student_success=False, length=token_length):
    if student_success and n != 1:
        raise ValueError("Student success ablation is R1 only")
    source = origin / "datasets" / f"round_{n:03}"
    dest = root / "datasets" / source.name
    dest.mkdir(parents=True, exist_ok=True)
    info = read(source/"dataset.json")
    model = cfg["student"]["model_path"]
    if info["student"] != model or info["round"] != n or Path(info["path"]) != source/"train.jsonl":
        raise ValueError("Dataset provenance mismatch")
    original = list(rows(info["path"]))
    if len(original) != info["samples"]:
        raise ValueError("Incomplete original dataset")
    by_id = {}
    for row in original:
        meta = row["metadata"]
        if meta["student_checkpoint"] != model or meta["source_round"] != n or meta["response_source"] != "teacher_act":
            raise ValueError("Unexpected source example")
        by_id.setdefault(meta["rollout_id"], []).append(row)
    output = []
    for item in info["sources"]:
        uid = item["rollout"]
        report = read(origin/"rollouts"/uid/"result.json")
        if (report["id"] != uid or report["student"] != model or not report["demo_success"]
                or report["round"] != n or Path(report["directory"]) != origin/"rollouts"/uid):
            raise ValueError("Source rollout mismatch")
        suffix = by_id.pop(uid)
        if n == 1 and not student_success:
            output.extend(prefix_examples(report, suffix, cfg))
            item["steps"] = list(range(report["start_step"])) + item["steps"]
        output.extend(suffix)
    if by_id or not output:
        raise ValueError("Unexpected trajectory set")
    prefix_samples = len(output)-len(original)
    if student_success:
        if output != original:
            raise ValueError("Changed teacher suffix data")
        tasks = ordered_tasks(cfg, 1)
        for i, task in enumerate(tasks, 1):
            uid = f"r001t{i:03}"
            directory = origin/"rollouts"/uid
            report = read(directory/"result.json")
            if (report["task"] != task or report["id"] != uid or report["student"] != model
                    or report["phase"] != "teaching" or report["round"] != 1
                    or Path(report["directory"]) != directory):
                raise ValueError("Wrong R1 student attempt")
            if report["student_success"] is not True:
                continue
            samples = independent_examples(report, cfg, length)
            output.extend(samples)
            info["sources"].append(dict(rollout=uid, teacher_version=None, steps=list(range(len(samples))),
                                        source="student"))
        info["independent_samples"] = len(output)-len(original)
        if not info["independent_samples"]:
            raise ValueError("No independent successes found")
    order = b1.select_rows([s["metadata"] for s in output], n, 0)
    if n == 2:
        prior = read(source/"selection.json")
        if output != original or any(order[k] != prior[k] for k in ("used", "dropped")):
            raise ValueError("Changed R2 samples or order")
    info.update(path=str(dest/"train.jsonl"), samples=len(output), prefix_samples=prefix_samples,
                supervised_target_tokens=sum(x["metadata"]["target_tokens"] for x in output))
    with (dest/"train.jsonl").open("x", encoding="utf8") as stream:
        for sample in output:
            stream.write(json.dumps(sample, ensure_ascii=False)+"\n")
    write(dest/"selection.json", order)
    write(dest/"dataset.json", info)
    return info


def replay25_dataset(root, origin, cfg, *, history_samples=0):
    """Use previously updated targets for replacement or fixed-count historical replay."""
    def used(n):
        data = origin/f"datasets/round_{n:03}"
        checkpoint = read(b1.published(origin, n))
        indices = read(data/"selection.json")["used"]
        if checkpoint["skipped_updates"] or len(indices) != checkpoint["actual_updates"] * 16:
            raise ValueError(f"Expected fully updated batches in R{n}")
        samples = list(rows(data/"train.jsonl"))
        return [samples[i] for i in indices]

    history = [sample for n in (1, 2, 3) for sample in used(n)]
    output = used(4)
    if not output:
        raise ValueError("No updated R4 batches")
    rng = random.Random(cfg["seed"])
    if history_samples:
        past = iter(rng.sample(history, history_samples))
        current = iter(output)
        size = len(output) + history_samples
        history_positions = set(rng.sample(range(size), history_samples))
        output = [next(past) if i in history_positions else next(current) for i in range(size)]
    else:
        positions = rng.sample(range(len(output)), len(output) // 4)
        for i, sample in zip(positions, rng.sample(history, len(positions)), strict=True):
            output[i] = sample

    folder = root/"datasets/round_004"
    folder.mkdir(parents=True, exist_ok=True)
    info = read(origin/"datasets/round_004/dataset.json")
    if info["student"] != cfg["student"]["model_path"]:
        raise ValueError("R4 source must match R3 HF")
    sources = {}
    counts = {}
    with (folder/"train.jsonl").open("x", encoding="utf8") as stream:
        for sample in output:
            meta = sample["metadata"]
            uid, n = meta["rollout_id"], meta["source_round"]
            counts[n] = counts.get(n, 0) + 1
            source = sources.setdefault(uid, dict(rollout=uid, teacher_version=meta["teacher_version"],
                                                  source_round=n, steps=[]))
            source["steps"].append(meta["step_index"])
            stream.write(json.dumps(sample, ensure_ascii=False)+"\n")
    info.update(path=str(folder/"train.jsonl"), samples=len(output), sources=list(sources.values()),
                samples_by_round=counts, supervised_target_tokens=sum(s["metadata"]["target_tokens"] for s in output))
    write(folder/"selection.json", dict(round=4, start=0, end=len(output) // 16, used=list(range(len(output))), dropped=[]))
    write(folder/"dataset.json", info)
    return info


def retry_dataset(root, cfg, n):
    state = read(root/"state.json")
    if state["stage"] != "train" or state["round"] != n or workflow_config(root) != cfg:
        raise ValueError("Expected the same interrupted ablation and round")
    folder = root/f"datasets/round_{n:03}"
    dataset = read(folder/"dataset.json")
    if (dataset["student"] != cfg["student"]["model_path"] or dataset["round"] != n
            or Path(dataset["path"]) != folder/"train.jsonl"):
        raise ValueError("Changed ablation dataset provenance")
    return dataset


async def run(args):
    base = load_config(args.config, args.method, args.local, student=args.student)
    origin = run_dir(base)
    source = workflow_config(origin)
    n = args.round
    replay = is_v6(source)
    if replay:
        if (source["student"]["variant"] != "qwen3.5-0.8B"
                or n != 4 or args.lr != 5e-6 or not (args.replay25 or args.replay_add128)):
            raise ValueError("Expected V6 0.8B R4 replay at 5e-6")
    elif args.method == "expert_sft" or args.replay25 or args.replay_add128 or n == 4 or not is_v5(source) or source["student"]["variant"] != "qwen3.5-4B":
        raise ValueError("Expected V5 4B source")
    if n == 1 and args.lr != 5e-6:
        raise ValueError("R1 uses the original learning rate")
    if args.student_success and n != 1:
        raise ValueError("Student success ablation is R1 only")
    cfg = deepcopy(source)
    cfg["condition"] = args.condition
    root = run_dir(cfg)
    if (not args.condition or root.resolve() == origin or root != Path(os.environ["RSI_RUN_ROOT"])
            or (not args.resume and ((root/"state.json").exists() or (root/"config.yaml").exists()))):
        raise ValueError("Expected a separate condition, use --resume for interrupted training")
    start = student_at(origin, source, n-1)
    cfg["student"]["model_path"] = start["checkpoint"]
    cfg["training"].update(lr=args.lr, min_lr=args.lr)
    cfg["ablation"] = dict(source_run=str(origin), source_round=n-1, data_round=n,
                           full_trajectory=n == 1 and not args.student_success, reset_optimizer=True, **start)
    if replay:
        cfg["ablation"].update(full_trajectory=True, history_rounds=[1, 2, 3])
        if args.replay_add128:
            cfg["ablation"]["added_history_samples"] = 128
        else:
            cfg["ablation"]["replay_fraction"] = 0.25
    if args.student_success:
        cfg["ablation"]["student_success"] = True
    if args.resume:
        dataset = retry_dataset(root, cfg, n)
    else:
        initialize(root, cfg)
        update(root, stage="export", round=n)
    with attempt(root, cfg) as log:
        if replay and not args.resume:
            dataset = replay25_dataset(root, origin, cfg, history_samples=128 if args.replay_add128 else 0)
        elif not args.resume:
            dataset = dataset_for(root, origin, cfg, n, student_success=args.student_success)
        elif not replay:
            # Without an endpoint the entire offline segment replays from update zero.
            stream = root/"checkpoints/stream"
            ledger = stream/"consumption.jsonl"
            if ledger.exists() and not (stream/"megatron/latest_checkpointed_iteration.txt").exists():
                ledger.rename(log/"interrupted-consumption.jsonl")
        print(f"Offline R{n}: {dataset['samples']} samples, lr={args.lr}", flush=True)
        update(root, stage="train")
        result = await b1.segment(root, cfg, dataset, n, replay_source=origin)
        if result["skipped_updates"] or not math.isclose(result["last_lr"], args.lr, rel_tol=1e-5):
            raise ValueError("Unexpected training updates or learning rate")
        update(root, stage="done", student=result["inference_model_path"])
        print(f"Published R{n}: {result['actual_updates']} updates, last LR {result['last_lr']}", flush=True)


if __name__ == "__main__":
    import sys
    if "--mode" in sys.argv[1:]:
        from rsiforteaching.workflows.webshop_rewrite_pilot import main
        raise SystemExit(main())
    p = argparse.ArgumentParser()
    for field in ("config", "local", "condition", "student"):
        p.add_argument("--"+field, required=True)
    p.add_argument("--method", required=True, choices=("ours", "static_teaching", "expert_sft"))
    p.add_argument("--round", type=int, required=True, choices=(1, 2, 4))
    replay = p.add_mutually_exclusive_group()
    replay.add_argument("--replay25", action="store_true")
    replay.add_argument("--replay-add128", action="store_true")
    p.add_argument("--student-success", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--lr", type=float, required=True, choices=(5e-6, 7.5e-6, 1e-5))
    asyncio.run(run(p.parse_args()))
