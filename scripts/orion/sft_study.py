"""Offline AppWorld 4B study. Never dispatch a teaching or test workflow."""
import argparse
import asyncio
import os
import shutil
import time
from pathlib import Path

import yaml

from rsiforteaching.attempts import attempt
from rsiforteaching.config import load_config, run_dir, student_environment
from rsiforteaching.integrations.service import StudentService
from rsiforteaching.integrations.slime import check_resume, consumption, launch, train_student, training_command
from rsiforteaching.state import read, write
from rsiforteaching.workflows.experiment import evaluate_student, initialize
from sft_inputs import manifest, prepare
from sft_results import ARMS, SPLIT, collect, legacy_points, legacy_weights_available, metrics, verified

FORMAL = Path(__file__).resolve().parents[2] / "configs/experiments/appworld-formal.yaml"
MODEL = "qwen3.5-4B"


def configuration(local, method="expert_sft", checkpoint=None):
    cfg = load_config(FORMAL, method, local, student=MODEL, checkpoint=checkpoint, seed=42, name="main")
    cfg["evaluation"].update(run_test=False)
    cfg["evaluation"].pop("shared_r0_run", None)
    cfg["tracking"]["mode"] = "disabled"
    original = load_config(FORMAL, method, student=MODEL)
    for section, keys in (("student", ("enable_thinking", "preserve_history_cot", "generation", "context_length")),
                          ("evaluation", ("max_steps",)), ("teaching", ("round_shuffle_seed",))):
        for key in keys:
            if cfg[section][key] != original[section][key]:
                raise ValueError(f"Unexpected study override: {section}.{key}")
    return cfg


def bind(root, cfg):
    if (root / "state.json").exists():
        if read(root / "state.json")["student"] != cfg["student"]["model_path"]:
            raise ValueError(f"Different student already bound: {root}")
        saved = yaml.safe_load((root / "config.yaml").read_text(encoding="utf8"))
        for section in ("student", "training", "evaluation", "benchmark", "interaction"):
            if saved[section] != cfg[section]:
                raise ValueError(f"Study configuration changed: {root} {section}")
    else:
        initialize(root, cfg)


async def evaluate(root, local, hf, tasks, split_path):
    path = metrics(root)
    if path.exists():
        verified(path, 0, hf, tasks)
        return
    cfg = configuration(local, "base", hf)
    cfg["benchmark"]["splits"][SPLIT] = split_path
    cfg["standalone"] = {"split": SPLIT}
    bind(root, cfg)
    with attempt(root, cfg, "sft_study"):
        service = StudentService(root, cfg)
        start = time.monotonic()
        try:
            await service.activate(hf)
            await evaluate_student(root, cfg, SPLIT, 0, service.active)
        finally:
            await service.stop()
        verified(path, 0, hf, tasks)
        write(root / "timing.json", dict(seconds=time.monotonic()-start))


async def legacy(study, old, base, model, tasks, split_path, local):
    failures = []
    for point, hf, path, n, _ in legacy_points(old, base, model):
        root = study / "legacy" / point
        if path and path.exists():
            try:
                verified(path, n, hf, tasks)
                print(point, "reuse", path)
                continue
            except (ValueError, OSError, KeyError) as exc:
                print(point, "invalid historical result", exc)
        if hf and (metrics(root / "eval").exists() or legacy_weights_available(hf)):
            try:
                await evaluate(root / "eval", local, hf, tasks, split_path)
            except Exception as exc:
                exc.add_note(f"Legacy {point}")
                failures.append(exc)
        else:
            print(point, "missing HF; no training")
            write(root / "missing.json", dict(hf=hf, reason="legacy HF unavailable"))
    if failures:
        raise ExceptionGroup("Incomplete legacy evaluations", failures)


async def verify_cursor(cfg, save, end):
    check_resume(save, end-1)
    cursor = save / "rollout" / f"global_dataset_state_dict_{end-1}.pt"
    script = """import sys, torch
state = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
if state["sample_offset"] != int(sys.argv[2]) or state["epoch_id"] != 0:
    raise ValueError("Unexpected B1 cursor offset or dataset wrap")
"""
    proc = await asyncio.create_subprocess_exec(cfg["training"]["python"], "-c", script, str(cursor), str(end*16),
                                                cwd=cfg["training"]["slime_path"], env=student_environment(cfg))
    if await proc.wait():
        raise RuntimeError(f"Cannot verify B1 sample offset {end*16} in {cursor}")


async def segment(root, cfg, plan, k):
    train = cfg["training"]
    directory = root / "checkpoints/stream"
    directory.mkdir(parents=True, exist_ok=True)
    point = f"R{k:02}"
    path = directory / f"checkpoint_{point}.json"
    if path.exists():
        result = read(path)
        if result["iteration"] >= 0:
            await verify_cursor(cfg, directory / "megatron", result["iteration"] + 1)
        return result
    dataset = plan["stream"]
    start = plan["rounds"][k-3]["start"] // 16
    end = plan["rounds"][k-1]["end"] // 16
    save = directory / "megatron"
    tracker = save / "latest_checkpointed_iteration.txt"
    current = int(tracker.read_text().strip()) + 1 if tracker.exists() else 0
    if current not in (start, end):
        raise ValueError(f"B1 {point} requires cursor {start} or {end}, got {current}")
    prior = consumption(directory, 0, start, 16)
    hf = directory / f"hf_{end-1}"
    source = str(save / f"iter_{start-1:07}") if start else dataset["student"]
    cmd = training_command(cfg, dataset, directory, end, start, end)
    label = f"train-seg-{point}"
    if current != end:
        if hf.exists() or (save / f"iter_{end-1:07}").exists() or (not start and save.exists() and any(save.iterdir())):
            raise ValueError(f"Partial B1 artifacts: inspect {directory} before retry")
        if start:
            await verify_cursor(cfg, save, start)
        write(directory / "epoch_plan.json", dict(stream="B1", start=start, end=end, updated=prior["actual_updates"]))
        await launch(cfg, cmd, train["slime_path"], label)
    if end:
        if int(tracker.read_text().strip()) != end-1:
            raise ValueError(f"Incorrect B1 endpoint: {tracker}")
        await verify_cursor(cfg, save, end)
        if not (hf / "config.json").exists() or not any(hf.glob("*.safetensors")):
            raise FileNotFoundError(hf)
    else:
        hf = Path(dataset["student"])
    stats = consumption(directory, start, end, 16)
    times = [read(p).get("seconds") for p in root.glob(f"logs/attempts/*/{label}.json")]
    result = dict(round=k, command=cmd, config=train, source_student_checkpoint=source, dataset_ref=dataset["path"],
                  iteration=end-1, inference_model_path=str(hf), training_checkpoint_path=str(save),
                  seconds=sum(times) if None not in times else None, segment=stats,
                  cumulative=consumption(directory, 0, end, 16))
    print(point, result["segment"], flush=True)
    write(path, result)
    return result


def clean(study, arm, k, tasks, plan):
    """Only delete explicitly named study exports. Never use paths supplied by a checkpoint for deletion."""
    if arm not in ARMS or k not in (3, 6, 9):
        raise ValueError("Invalid cleanup target")
    point = study / arm / f"R{k:02}"
    continuous = arm == "B1"
    directory = (study / arm / "train/checkpoints/stream" if continuous
                 else point / "train/checkpoints" / f"round_{k:03}")
    if directory.resolve() != directory or point.resolve() != point or len(set(tasks)) != 57:
        raise ValueError(f"Refusing symlinked study path: {directory}")
    batch, epochs = ARMS[arm]
    item = plan["rounds"][k-1]
    interval = (item["end"] if continuous else item["pool_steps"]) // batch
    last = interval * epochs - 1
    final = continuous and k == 9
    targets = []
    if continuous:
        for j in range(3, k+1, 3):
            end = plan["rounds"][j-1]["end"] // batch
            hf = directory / f"hf_{end-1}" if end else Path(plan["student"])
            record = read(directory / f"checkpoint_R{j:02}.json")
            if record["inference_model_path"] != str(hf) or record["iteration"] != end-1:
                raise ValueError("B1 checkpoint path mismatch")
            verified(metrics(study / arm / f"R{j:02}/eval"), 0, str(hf), tasks)
            if end and (end-1 < last or final):
                targets.extend([hf, directory / "megatron" / f"iter_{end-1:07}",
                                directory / "megatron/rollout" / f"global_dataset_state_dict_{end-1}.pt"])
        if not final and last >= 0:
            check_resume(directory / "megatron", last)
            if int((directory / "megatron/latest_checkpointed_iteration.txt").read_text()) != last:
                raise ValueError("Cannot retire previous B1 boundary")
    else:
        record = read(directory / "checkpoint.json")
        hf = directory / f"hf_{last}"
        if record["inference_model_path"] != str(hf) or record["iteration"] != last:
            raise ValueError("Unexpected A endpoint")
        verified(metrics(point / "eval"), 0, str(hf), tasks)
        targets.extend(directory / f"hf_{e*interval-1}" for e in range(1, epochs+1))
    if final or not continuous:
        targets = [p for p in targets if p.parent == directory] + [directory / "megatron"]
    for target in targets:
        if target.resolve() != target or target.is_symlink() or not target.is_relative_to(directory):
            raise ValueError(f"Refusing unsafe target: {target}")
    for target in targets:
        if target.is_dir():
            shutil.rmtree(target)
        elif target.is_file():
            target.unlink()
    write(point / "retention.json", dict(verified_tasks=len(tasks), retired=[str(t) for t in targets],
                                        resumable=continuous and not final))


async def candidate(study, cfg, local, arm, requested, tasks, split_path):
    plan = read(study / "plan.json")
    if plan["student"] != cfg["student"]["model_path"] or plan["stream"]["supervised_target_tokens"] is None:
        raise ValueError("Run Orion prepare with the same R0 before training")
    continuous = arm == "B1"
    batch, epochs = ARMS[arm]
    train = cfg["training"]
    train.update(batch=batch, epochs=epochs, lr=5e-6, save_interval="epoch", nodes=1, gpus_per_node=1,
                 micro_batch_size=1, sequence_length=65536, optimizer="adam", bf16=True, adam_beta1=0.9,
                 adam_beta2=0.98, clip_grad=1.0, weight_decay=0.1, min_lr=1e-6,
                 lr_decay_style="constant" if continuous else "cosine", lr_warmup_fraction=None if continuous else 0.1)
    points = range(3, plan["last_round"]+1, 3) if continuous else [requested]
    for k in points:
        if k > plan["last_round"]:
            print(f"Skip {arm} R{k}: prepared only through R{plan['last_round']}")
            return
        point = study / arm / f"R{k:02}"
        root = (study / arm if continuous else point) / "train"
        bind(root, cfg)
        if (point / "retention.json").exists():
            hf = read(point / "eval/state.json")["student"]
            verified(metrics(point / "eval"), 0, hf, tasks)
            continue
        if metrics(point / "eval").exists():
            # Cleanup can itself be interrupted after the score was published.
            clean(study, arm, k, tasks, plan)
            continue
        with attempt(root, cfg, "sft_study"):
            if continuous:
                result = await segment(root, cfg, plan, k)
            else:
                dataset = plan["rounds"][k-1]["pool"]
                directory = root / "checkpoints" / f"round_{k:03}"
                if (directory / "checkpoint.json").exists():
                    result = read(directory / "checkpoint.json")
                else:
                    resume = (directory / "megatron/latest_checkpointed_iteration.txt").exists()
                    result = await train_student(root, cfg, dataset, k, resume)
        await evaluate(point / "eval", local, result["inference_model_path"], tasks, split_path)
        clean(study, arm, k, tasks, plan)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "legacy", "collect", *ARMS])
    parser.add_argument("round", nargs="?", type=int, choices=(3, 6, 9), default=9)
    parser.add_argument("--local")
    parser.add_argument("--old", type=Path)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--archive", action="store_true", help="Read extracted json_schema archive without an index")
    parser.add_argument("--offline-counts", action="store_true", help="Local CPU check without the R0 tokenizer")
    args = parser.parse_args()
    if args.offline_counts and (not args.archive or args.action not in ("prepare", "collect")):
        parser.error("Offline counts only apply to archive preparation and collection")
    outputs = Path(os.environ.get("WORK", ".")) / "outputs"
    old_root = (args.old or outputs / "rsi-v1.2").resolve()
    study = (args.study or outputs / "rsi-sft-study/appworld" / MODEL / "seed-42").absolute()
    if study.resolve() != study or study.is_relative_to(old_root) or old_root.is_relative_to(study):
        raise ValueError("Use a separate, non-symlinked study directory")
    for folder in ("data", "legacy", "results", *ARMS):
        if (study / folder).is_symlink():
            raise ValueError(f"Unsafe study directory: {folder}")
    cfg = configuration(args.local)
    cfg["output_root"] = str(study)
    old_cfg = dict(cfg, output_root=str(old_root))
    old, base = run_dir(old_cfg), run_dir(dict(old_cfg, method="base"))
    history = old / "datasets/round_001/dataset.json"
    if args.offline_counts:
        cfg["student"]["model_path"] = read(history)["student"]
    model = cfg["student"]["model_path"]
    if history.exists() and Path(read(history)["student"]).resolve() != Path(model).resolve():
        raise ValueError("Study R0 differs from the original Expert initial student")
    historical = next((read(p)["tasks"] for p in (metrics(old, 1), metrics(base), metrics(old, 2))
                       if p.exists() and read(p)["total"] == 57), [])
    tasks = manifest(cfg, study, SPLIT, [x["task"] for x in historical])
    split_path = cfg["benchmark"]["splits"][SPLIT]
    if args.action == "prepare":
        cfg["training"]["expert_root"] = str(old_root / "_expert/appworld/json_schema/seed-42")
        plan = prepare(cfg, study, old, args.round, args.archive, not args.offline_counts)
        print("Available through R", plan["last_round"], "free GB", shutil.disk_usage(study).free // 10**9,
              "gross GB before cleanup", round(plan["last_round"] // 3 * 5 * 62.9, 1))
    elif args.action == "collect":
        collect(study, old, base, model, tasks)
    elif args.action == "legacy":
        await legacy(study, old, base, model, tasks, split_path, args.local)
    else:
        await candidate(study, cfg, args.local, args.action, args.round, tasks, split_path)


if __name__ == "__main__":
    asyncio.run(main())
