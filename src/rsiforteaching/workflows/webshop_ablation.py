"""Offline WebShop 4B ablations. No interaction, teacher or evaluation calls."""
import argparse
import asyncio
from copy import deepcopy
import json
import math
import os
from pathlib import Path

from rsiforteaching.attempts import attempt
from rsiforteaching.config import is_v5, load_config, run_dir
from rsiforteaching.data.dataset import examples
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


def dataset_for(root, origin, cfg, n):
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
        if n == 1:
            output.extend(prefix_examples(report, suffix, cfg))
            item["steps"] = list(range(report["start_step"])) + item["steps"]
        output.extend(suffix)
    if by_id or not output:
        raise ValueError("Unexpected trajectory set")
    order = b1.select_rows([s["metadata"] for s in output], n, 0)
    if n == 2:
        prior = read(source/"selection.json")
        if output != original or any(order[k] != prior[k] for k in ("used", "dropped")):
            raise ValueError("Changed R2 samples or order")
    info.update(path=str(dest/"train.jsonl"), samples=len(output), prefix_samples=len(output)-len(original),
                supervised_target_tokens=sum(x["metadata"]["target_tokens"] for x in output))
    with (dest/"train.jsonl").open("x", encoding="utf8") as stream:
        for sample in output:
            stream.write(json.dumps(sample, ensure_ascii=False)+"\n")
    write(dest/"selection.json", order)
    write(dest/"dataset.json", info)
    return info


async def run(args):
    base = load_config(args.config, args.method, args.local, student=args.student)
    origin = run_dir(base)
    source = workflow_config(origin)
    n = args.round
    if not is_v5(source) or source["student"]["variant"] != "qwen3.5-4B":
        raise ValueError("Expected V5 4B source")
    if n == 1 and args.lr != 5e-6:
        raise ValueError("R1 changes prefix supervision only")
    cfg = deepcopy(source)
    cfg["condition"] = args.condition
    root = run_dir(cfg)
    if (not args.condition or root.resolve() == origin or root != Path(os.environ["RSI_RUN_ROOT"])
            or (root/"state.json").exists() or (root/"config.yaml").exists()):
        raise ValueError("Expected a fresh separate condition")
    start = student_at(origin, source, n-1)
    cfg["student"]["model_path"] = start["checkpoint"]
    cfg["training"].update(lr=args.lr, min_lr=args.lr)
    cfg["ablation"] = dict(source_run=str(origin), source_round=n-1, data_round=n,
                           full_trajectory=n == 1, reset_optimizer=True, **start)
    initialize(root, cfg)
    update(root, stage="export", round=n)
    with attempt(root, cfg):
        dataset = dataset_for(root, origin, cfg, n)
        print(f"Offline R{n}: {dataset['samples']} samples, {dataset['prefix_samples']} prefix, lr={args.lr}", flush=True)
        update(root, stage="train")
        result = await b1.segment(root, cfg, dataset, n, replay_source=origin)
        if result["skipped_updates"] or not math.isclose(result["last_lr"], args.lr, rel_tol=1e-5):
            raise ValueError("Unexpected training updates or learning rate")
        update(root, stage="done", student=result["inference_model_path"])
        print(f"Published R{n}: {result['actual_updates']} updates, last LR {result['last_lr']}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("config", "local", "condition", "student"):
        p.add_argument("--"+field, required=True)
    p.add_argument("--method", required=True, choices=("ours", "static_teaching"))
    p.add_argument("--round", type=int, required=True, choices=(1, 2))
    p.add_argument("--lr", type=float, required=True, choices=(5e-6, 7.5e-6, 1e-5))
    asyncio.run(run(p.parse_args()))
