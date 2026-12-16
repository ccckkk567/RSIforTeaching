import asyncio
import os
import time
from pathlib import Path

from rsiforteaching.attempts import current_attempt
from rsiforteaching.config import required, student_environment
from rsiforteaching.state import read, rows, write
from rsiforteaching.student.harness import require_training_thinking


def epoch_results(directory, samples, batch, last):
    interval = samples // batch
    if not interval or last != 2 * interval - 1:
        raise ValueError(f"Unexpected final Slime rollout {last} for N={samples}, B={batch}")
    # Replayed steps supersede the interrupted attempt, including skipped updates.
    records = {}
    for item in rows(directory / "consumption.jsonl"):
        if item["step"] != 0:
            raise ValueError("Expected exactly one optimizer step per rollout")
        records[item["rollout"]] = item
    epochs = {}
    updates = consumed = tokens = 0
    nll = 0.0
    for i in range(last + 1):
        if i not in records or records[i]["samples"] != batch:
            raise ValueError(f"Missing or incomplete consumption record for rollout {i}")
        item = records[i]
        updates += item["updated"]
        consumed += item["samples"]
        tokens += item["tokens"]
        nll = nll + item["nll"] if nll is not None and item["nll"] is not None else None
        if (i + 1) % interval == 0:
            hf = directory / f"hf_{i}"
            if not (hf / "config.json").is_file() or not any(hf.glob("*.safetensors")):
                raise FileNotFoundError(f"Missing epoch HF export: {hf}")
            epochs[f"E{(i + 1) // interval}"] = dict(hf_path=str(hf), rollout_id=i, actual_updates=updates)
    return dict(epochs=epochs, num_samples=samples, configured_epochs=2, global_batch_size=batch,
                actual_updates=updates, consumed_samples=consumed, effective_epochs=consumed / samples,
                consumed_supervised_tokens=tokens, dropped_samples=max(0, 2 * samples - consumed),
                loss=nll / tokens if tokens and nll is not None else None)


async def train_student(root, config, dataset, n, resume=False):
    require_training_thinking(config["student"])
    require_training_thinking(dataset)
    if not dataset["samples"]:
        raise ValueError("No trainable samples")
    train = config["training"]
    repo = Path(required(train, "slime_path")).resolve(strict=True)
    source = Path(dataset["student"]).resolve(strict=True)
    directory = root / "checkpoints" / f"round_{n:03}"
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "checkpoint.json"
    if result_path.exists():
        result = read(result_path)
        if not Path(result["inference_model_path"]).is_dir():
            raise FileNotFoundError(result["inference_model_path"])
        return result
    save = directory / "megatron"
    tracker = save / "latest_checkpointed_iteration.txt"
    if resume and not tracker.is_file():
        raise ValueError(f"No same-round checkpoint at {save}")
    epoch_save = train["save_interval"] == "epoch"
    accounting = {"epoch_plan.json", "consumption.jsonl"} if epoch_save else set()
    if not resume and any(p != save or not save.is_dir() or any(save.iterdir())
                          for p in directory.iterdir() if p.name not in accounting):
        raise ValueError(f"Existing training artifacts in {directory}. Use --resume-training with a saved iteration.")
    batch = train["batch"]
    if batch < 1 or dataset["samples"] < batch:
        raise ValueError("Training batch must fit the nonempty dataset")
    interval = train["save_interval"]
    if epoch_save:
        if train["epochs"] != 2:
            raise ValueError("Epoch export requires two continuous epochs")
        interval = dataset["samples"] // batch
        plan = dict(interval=interval, samples=dataset["samples"], batch=batch, source=str(source))
        path = directory / "epoch_plan.json"
        if path.exists() and read(path) != plan:
            raise ValueError("Changed epoch plan")
        write(path, plan)
    hf = directory / "hf_{rollout_id}"
    cmd = ["bash", str(Path(config["project"]) / "scripts/training/full-sft.sh"),
           required(train, "python"), config["student"]["model_args"],
           "--actor-num-nodes", str(required(train, "nodes")), "--actor-num-gpus-per-node", str(required(train, "gpus_per_node")),
           "--hf-checkpoint", str(source), "--load", str(save if resume else source), "--save", str(save),
           "--save-interval", str(interval), "--save-hf", str(hf),
           "--prompt-data", dataset["path"], "--num-epoch", str(train["epochs"]),
           "--rollout-batch-size", str(batch), "--global-batch-size", str(batch), "--lr", str(train["lr"]),
           "--seq-length", str(train["sequence_length"])]
    for field in ("micro_batch_size", "optimizer", "lr_decay_style", "min_lr", "lr_warmup_fraction",
                  "weight_decay", "adam_beta1", "adam_beta2", "clip_grad", "attention_dropout", "hidden_dropout"):
        if field in train:
            cmd.extend(["--" + field.replace("_", "-"), str(train[field])])
    if train.get("bf16"):
        cmd.append("--bf16")
    if "seed" in config:
        cmd.extend(["--seed", str(config["seed"]), "--rollout-seed", str(config["seed"])])
    cmd.extend(map(str, train["extra_args"]))
    if resume:
        step = int(tracker.read_text().strip())
        cursor = save / "rollout" / f"global_dataset_state_dict_{step}.pt"
        iteration = save / f"iter_{step:07d}"
        if not iteration.is_dir() or not any(p.is_file() and p.stat().st_size for p in iteration.rglob("*")):
            raise FileNotFoundError(f"Missing Megatron checkpoint for rollout {step}")
        if not cursor.is_file() or not cursor.stat().st_size:
            raise FileNotFoundError(f"Missing same-round dataset cursor: {cursor}")
        if epoch_save:
            if step not in (interval - 1, 2 * interval - 1):
                raise ValueError(f"Unexpected epoch checkpoint at rollout {step}")
            for end in range(interval - 1, step + 1, interval):
                model = directory / f"hf_{end}"
                if not (model / "config.json").is_file() or not any(model.glob("*.safetensors")):
                    raise FileNotFoundError(f"Incomplete HF export at {model}")
            if step == interval - 1 and ((directory / f"hf_{2 * interval - 1}").exists()
                                         or (save / f"iter_{2 * interval - 1:07d}").exists()):
                raise ValueError(f"Found partial E2 files after the E1 checkpoint in {directory}; inspect before resuming")
        cmd.extend(["--start-rollout-id", str(step + 1)])
    start = time.monotonic()
    log_path = current_attempt.get() / f"train-round-{n:03}.log"
    print(f"Starting training: {log_path}", flush=True)
    duration = log_path.with_suffix(".json")
    write(duration, dict(start=time.time(), job=os.getenv("SLURM_JOB_ID")))
    with log_path.open("ab") as log:
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=repo, env=student_environment(config),
                                                     stdout=log, stderr=asyncio.subprocess.STDOUT)
        code = await proc.wait()
        write(duration, {**read(duration), "seconds": time.monotonic() - start, "exit_code": code})
        if code:
            raise RuntimeError(f"slime exited {proc.returncode}. See {log_path}")
    step = int(tracker.read_text().strip())
    model = directory / f"hf_{step}"
    if not (save / f"iter_{step:07d}").is_dir() or not (model / "config.json").is_file() or not any(model.glob("*.safetensors")):
        raise FileNotFoundError(f"Missing training or HF export at iteration {step} under {directory}")
    result = {"round": n, "source_student_checkpoint": str(source), "dataset_ref": dataset["path"],
              "enable_thinking": dataset.get("enable_thinking", True),
              "training_checkpoint_path": str(save), "inference_model_path": str(model),
              "iteration": step, "seconds": time.monotonic() - start, "command": cmd, "config": train}
    if epoch_save:
        times = [read(p).get("seconds") for p in root.glob(f"logs/attempts/*/train-round-{n:03}.json")]
        result.update(epoch_results(directory, dataset["samples"], batch, step),
                      seconds=sum(times) if all(t is not None for t in times) else None,
                      supervised_target_tokens=dataset["supervised_target_tokens"])
    print(f"Finished SFT at iteration {step}", flush=True)
    write(result_path, result)
    return result
