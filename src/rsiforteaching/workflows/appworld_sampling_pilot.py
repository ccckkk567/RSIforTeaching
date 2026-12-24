"""Pool successful AppWorld Expert episodes into one base-model B1 segment."""
import argparse
import asyncio
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from rsiforteaching.attempts import attempt
from rsiforteaching.config import load_config, run_dir
from rsiforteaching.data.dataset import export_sft_dataset
from rsiforteaching.data.expert import expert_root
from rsiforteaching.data.manifests import bind_v2_inputs
from rsiforteaching.integrations import b1
from rsiforteaching.state import read, rows, update, write
from rsiforteaching.workflows.experiment import initialize
from rsiforteaching.workflows.sources import workflow_config
from rsiforteaching.workflows.webshop_rewrite_pilot import (
    quota_summary, save_lines, trajectory_key, trajectory_weighted_select,
)


def load_trajectories(root, cfg, rounds, source_run=None):
    """Use the standard per-round exporter for validation and exact code supervision."""
    groups = defaultdict(list)
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        write(stage/"state.json", dict(student=cfg["student"]["model_path"]))
        for n in rounds:
            if source_run:
                path = source_run/f"datasets/round_{n:03}/train.jsonl"
            else:
                export_cfg = cfg
                if cfg["protocol"] == "appworld_v3":
                    # V3 validates the canonical Expert location relative to its own storage root.
                    export_cfg = dict(cfg, output_root=str(Path(cfg["training"]["expert_root"]).parents[3]))
                path = Path(export_sft_dataset(stage, export_cfg, n)["path"])
            if not path.is_file():
                raise FileNotFoundError(path)
            for sample in rows(path):
                m = sample["metadata"]
                if m["source_round"] != n:
                    raise ValueError(f"Wrong source round in {path}")
                m["student_checkpoint"] = cfg["student"]["model_path"]
                groups[n, m["rollout_id"]].append(sample)
    for steps in groups.values():
        steps.sort(key=lambda s: s["metadata"]["step_index"])
        if [s["metadata"]["step_index"] for s in steps] != list(range(len(steps))):
            raise ValueError("Non-contiguous AppWorld trajectory")
    return list(groups.values())


def training_stats(trajectories, used, cfg):
    errors = {}
    maxima = {}
    for steps in trajectories:
        meta = steps[0]["metadata"]
        uid = meta["rollout_id"]
        maxima[uid] = max(len(s["messages"][-1]["content"].splitlines()) for s in steps)
        source = Path(meta.get("collection_path") or cfg["ablation"]["source_run"])/"trajectory.jsonl"
        if not source.exists() and cfg["ablation"].get("source_run"):
            source = Path(cfg["ablation"]["source_run"])/"rollouts"/uid/"trajectory.jsonl"
        for e in rows(source):
            if e["event"] == "observation":
                text = e["result"]["observation"].lower()
                errors[uid, e["step_index"]] = "traceback" in text or "error" in text
    flags = [errors.get((s["metadata"]["rollout_id"], s["metadata"]["step_index"])) for s in used]
    return dict(avg_code_lines=mean(len(s["messages"][-1]["content"].splitlines()) for s in used),
                avg_max_code_lines=mean(maxima[s["metadata"]["rollout_id"]] for s in used),
                err_step_rate=None if None in flags else mean(flags))


def export_dataset(root, cfg, trajectories, n, target_samples=None):
    mode = cfg["ablation"]["mode"]
    total = sum(map(len, trajectories))
    budget = total//16*16 if target_samples is None else target_samples
    if mode == "raw":
        output = [s for t in trajectories for s in t]
        plan = b1.select_rows([s["metadata"] for s in output], n, 0)
        if budget <= 0 or len(plan["used"]) != budget:
            raise ValueError("Raw budget must match complete batches")
        counts = Counter(trajectory_key([output[i]]) for i in plan["used"])
        quotas = [counts[trajectory_key(t)] for t in sorted(trajectories, key=trajectory_key)]
        weights = list(map(len, trajectories))
    else:
        weights = [1.0]*len(trajectories)
        output, quotas = trajectory_weighted_select(trajectories, weights, budget, cfg["seed"])
        plan = dict(round=n, start=0, end=budget//16, used=list(range(budget)), dropped=[])
    folder = root/f"datasets/round_{n:03}"
    folder.mkdir(parents=True, exist_ok=True)
    used = [output[i] for i in plan["used"]]
    summary = quota_summary(trajectories, quotas, weights)
    summary.update(mode=mode, trajectories=len(trajectories), total_raw_turns=total,
                   unique_tasks=len({trajectory_key(t)[1] for t in trajectories}),
                   **training_stats(trajectories, used, cfg))
    sources = {}
    for sample in output:
        m = sample["metadata"]
        key = m["source_round"], m["rollout_id"]
        entry = sources.setdefault(key, dict(rollout=key[1], source_round=key[0], teacher_version=None, steps=[]))
        entry["steps"].append(m["step_index"])
    for entry in sources.values():
        entry["steps"].sort()
    info = dict(path=str(folder/"train.jsonl"), round=n, pool="round", student=cfg["student"]["model_path"],
                samples=len(output), sources=list(sources.values()), context_length=cfg["training"]["sequence_length"],
                enable_thinking=cfg["student"]["enable_thinking"], preserve_history_cot=cfg["student"]["preserve_history_cot"],
                supervised_target_tokens=sum(s["metadata"]["target_tokens"] for s in output))
    if cfg["training"].get("expert_root"):
        info["expert_root"] = cfg["training"]["expert_root"]
    else:
        info["source_run"] = cfg["ablation"]["source_run"]
    save_lines(folder/"train.jsonl", output)
    write(folder/"selection.json", plan)
    write(folder/"weight_summary.json", summary)
    write(folder/"dataset.json", info)
    return info


async def run(args):
    cfg = load_config(args.config, args.method, args.local, student=args.student, condition=args.condition)
    if cfg["protocol"] not in ("appworld_v3", "appworld_v4"):
        raise ValueError("Expected AppWorld V3 or V4")
    root = run_dir(cfg)
    source = (args.source_run or args.expert_root or expert_root(cfg)).resolve()
    if args.source_run:
        original = workflow_config(source)
        if original["method"] != "expert_sft" or original["protocol"] != "appworld_v3":
            raise ValueError("Expected an AppWorld V3 Expert SFT run")
        cfg["training"].pop("expert_root", None)
    else:
        cfg["training"]["expert_root"] = str(source)
    bind_v2_inputs(cfg)
    n = max(args.rounds)
    cfg["ablation"] = dict(mode=args.mode, rounds=args.rounds, target_samples=args.target_samples,
                           source_run=str(source) if args.source_run else None, source_round=0)
    if args.resume or args.train_only:
        if workflow_config(root) != cfg:
            raise ValueError("Changed AppWorld sampling configuration")
        if read(root/"state.json")["stage"] == "done":
            return
    else:
        if (root/"state.json").exists() or root.resolve() == source:
            raise ValueError("Choose a new condition or resume")
        initialize(root, cfg)
        update(root, round=n, stage="export")
    with attempt(root, cfg) as log:
        path = root/f"datasets/round_{n:03}/dataset.json"
        if args.train_only or path.exists():
            dataset = read(path)
        else:
            pool = load_trajectories(root, cfg, args.rounds, source if args.source_run else None)
            dataset = export_dataset(root, cfg, pool, n, args.target_samples)
        update(root, stage="train")
        if args.prepare_only:
            return
        stream = root/"checkpoints/stream"
        ledger = stream/"consumption.jsonl"
        if ledger.exists() and not (stream/"megatron/latest_checkpointed_iteration.txt").exists():
            ledger.rename(log/"interrupted-consumption.jsonl")
        result = await b1.segment(root, cfg, dataset, n, replay_source=source)
        if result["actual_updates"] != dataset["samples"]//16:
            raise ValueError("Incomplete optimization budget")
        update(root, stage="done", round=n, student=result["inference_model_path"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/experiments/appworld-v4.yaml")
    p.add_argument("--local", required=True)
    p.add_argument("--condition", required=True)
    p.add_argument("--student", default="qwen3.5-4B")
    p.add_argument("--method", choices=["expert_sft"], default="expert_sft")
    p.add_argument("--mode", choices=["raw", "uniform"], required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--expert-root", type=Path)
    source.add_argument("--source-run", type=Path)
    p.add_argument("--rounds", type=lambda s: list(map(int, s.split(","))), default="1,2,3,4,5,6,7,8,9")
    p.add_argument("--target-samples", type=int)
    stage = p.add_mutually_exclusive_group()
    stage.add_argument("--prepare-only", action="store_true")
    stage.add_argument("--train-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    asyncio.run(run(p.parse_args()))
