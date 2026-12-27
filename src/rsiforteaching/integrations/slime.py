import asyncio
import os
import time
from pathlib import Path

from rsiforteaching.attempts import current_attempt
from rsiforteaching.config import required, student_environment
from rsiforteaching.state import read, rows, write
from rsiforteaching.student.harness import require_training_thinking


def training_command(config, dataset, directory, interval, start=0, end=None):
    train = config["training"]
    batch = train["batch"]
    source = Path(dataset["student"]).resolve(strict=True)
    save = directory / "megatron"
    hf = directory / "hf_{rollout_id}"
    cmd = ["bash", str(Path(config["project"]) / "scripts/training/full-sft.sh"),
           required(train, "python"), config["student"]["model_args"],
           "--actor-num-nodes", str(required(train, "nodes")), "--actor-num-gpus-per-node", str(required(train, "gpus_per_node")),
           "--hf-checkpoint", str(source), "--load", str(save if start else source), "--save", str(save),
           "--save-interval", str(interval), "--save-hf", str(hf),
           "--prompt-data", dataset["path"],
           "--rollout-batch-size", str(batch), "--global-batch-size", str(batch), "--lr", str(train["lr"]),
           "--seq-length", str(train["sequence_length"])]
    for field in ("micro_batch_size", "optimizer", "lr_decay_style", "min_lr", "lr_warmup_fraction",
                  "weight_decay", "adam_beta1", "adam_beta2", "clip_grad", "attention_dropout", "hidden_dropout"):
        if train.get(field) is not None and not (end and field == "lr_warmup_fraction"):
            cmd.extend(["--" + field.replace("_", "-"), str(train[field])])
    if train.get("bf16"):
        cmd.append("--bf16")
    if "seed" in config:
        cmd.extend(["--seed", str(config["seed"]), "--rollout-seed", str(config["seed"])])
    cmd.extend(map(str, train["extra_args"]))
    if end is None:
        cmd.extend(["--num-epoch", str(train["epochs"]), "--rollout-shuffle"])
    else:
        if any(str(a).split("=")[0] in {"--rollout-shuffle", "--num-epoch", "--finetune", "--no-load-optim",
                "--no-save-optim", "--use-stateless-adam", "--override-opt-param-scheduler",
                "--override-opt_param-scheduler", "--lr-warmup-fraction"} for a in train["extra_args"]):
            raise ValueError("B1 needs ordered samples and a stateful optimizer")
        b1 = train.get("mode") == "b1"
        warmup = train.get("lr_warmup_iters", 3) if b1 else 3
        cmd.extend(["--num-rollout", str(end), "--lr-warmup-iters", str(warmup),
                    "--lr-decay-iters", str(405 if b1 else dataset["samples"] // batch)])
        if start:
            cmd.append("--use-checkpoint-opt_param-scheduler")
    if start:
        cmd.extend(["--start-rollout-id", str(start)])
    return cmd


async def launch(config, cmd, repo, label):
    start = time.monotonic()
    log_path = current_attempt.get() / f"{label}.log"
    print(f"Starting training: {log_path}", flush=True)
    duration = log_path.with_suffix(".json")
    write(duration, dict(start=time.time(), job=os.getenv("SLURM_JOB_ID")))
    env = student_environment(config)
    if "RAY_TMPDIR" in env and label.startswith("train-seg"):
        ray = Path(env["RAY_TMPDIR"]) / label
        ray.mkdir(parents=True, exist_ok=True)
        env["RAY_TMPDIR"] = str(ray)
    with log_path.open("ab") as log:
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=repo, env=env,
                                                     stdout=log, stderr=asyncio.subprocess.STDOUT)
        code = await proc.wait()
        write(duration, {**read(duration), "seconds": time.monotonic() - start, "exit_code": code})
        if code:
            raise RuntimeError(f"slime exited {proc.returncode}. See {log_path}")


def check_resume(save, step):
    cursor = save / "rollout" / f"global_dataset_state_dict_{step}.pt"
    iteration = save / f"iter_{step:07d}"
    if not iteration.is_dir() or not any(p.is_file() and p.stat().st_size for p in iteration.rglob("*")):
        raise FileNotFoundError(f"Missing Megatron checkpoint for rollout {step}")
    if not cursor.is_file() or not cursor.stat().st_size:
        raise FileNotFoundError(f"Missing same-round dataset cursor: {cursor}")


def consumption(directory, start, end, batch):
    records = {}
    for item in rows(directory / "consumption.jsonl"):
        if item["step"] != 0:
            raise ValueError("Expected exactly one optimizer step per rollout")
        if start <= item["rollout"] < end and item["samples"] == batch:
            records[item["rollout"]] = item
    missing = set(range(start, end)) - records.keys()
    if missing:
        raise ValueError(f"Missing or incomplete consumption records: {sorted(missing)}")
    data = [records[i] for i in range(start, end)]
    tokens = sum(x["tokens"] for x in data)
    loss = sum(x["nll"] for x in data) / tokens if tokens and all(x["nll"] is not None for x in data) else None
    updates = sum(x["updated"] for x in data)
    return dict(actual_updates=updates, skipped_updates=len(data) - updates, consumed_samples=len(data) * batch,
                consumed_supervised_tokens=tokens, loss=loss, first_lr=data[0].get("lr") if data else None,
                last_lr=data[-1].get("lr") if data else None)


def epoch_results(directory, samples, batch, last, epochs=2):
    interval = samples // batch
    if not interval or last != epochs * interval - 1:
        raise ValueError(f"Unexpected final Slime rollout {last} for N={samples}, B={batch}")
    totals = consumption(directory, 0, last + 1, batch)
    exports = {}
    for e in range(1, epochs + 1):
        i = interval * e - 1
        hf = directory / f"hf_{i}"
        if not (hf / "config.json").is_file() or not any(hf.glob("*.safetensors")):
            raise FileNotFoundError(f"Missing epoch HF export: {hf}")
        exports[f"E{e}"] = dict(hf_path=str(hf), rollout_id=i,
                               actual_updates=consumption(directory, 0, i + 1, batch)["actual_updates"])
    consumed = totals["consumed_samples"]
    return dict(epochs=exports, num_samples=samples, configured_epochs=epochs, global_batch_size=batch,
                effective_epochs=consumed / samples, dropped_samples=epochs * samples - consumed, **totals)


async def train_student(root, config, dataset, n, resume=False):
    require_training_thinking(config["student"])
    require_training_thinking(dataset)
    if config["training"].get("mode") == "b1":
        from rsiforteaching.integrations.b1 import segment
        return await segment(root, config, dataset, n)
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
    epochs = train["epochs"]
    if epoch_save:
        if type(epochs) is not int or epochs < 1:
            raise ValueError("Epoch export requires a positive number of epochs")
        interval = dataset["samples"] // batch
        plan = dict(interval=interval, samples=dataset["samples"], batch=batch, source=str(source))
        path = directory / "epoch_plan.json"
        if epochs != 2:
            plan["epochs"] = epochs
        if path.exists() and read(path) != plan:
            raise ValueError("Changed epoch plan")
        write(path, plan)
    start = 0
    if resume:
        step = int(tracker.read_text().strip())
        check_resume(save, step)
        start = step + 1
        if epoch_save:
            if step not in range(interval - 1, epochs * interval, interval):
                raise ValueError(f"Unexpected epoch checkpoint at rollout {step}")
            for end in range(interval - 1, step + 1, interval):
                model = directory / f"hf_{end}"
                if not (model / "config.json").is_file() or not any(model.glob("*.safetensors")):
                    raise FileNotFoundError(f"Incomplete HF export at {model}")
            for e in range(start // interval + 1, epochs + 1):
                end = e * interval - 1
                if (directory / f"hf_{end}").exists() or (save / f"iter_{end:07d}").exists():
                    raise ValueError(f"Found partial E{e} files after the E{start // interval} checkpoint in "
                                     f"{directory}; inspect before resuming")
    started = time.monotonic()
    cmd = training_command(config, dataset, directory, interval, start)
    if not epoch_save or start < epochs * interval:
        await launch(config, cmd, repo, f"train-round-{n:03}")
    step = int(tracker.read_text().strip())
    model = directory / f"hf_{step}"
    if not (save / f"iter_{step:07d}").is_dir() or not (model / "config.json").is_file() or not any(model.glob("*.safetensors")):
        raise FileNotFoundError(f"Missing training or HF export at iteration {step} under {directory}")
    result = {"round": n, "source_student_checkpoint": str(source), "dataset_ref": dataset["path"],
              "enable_thinking": dataset.get("enable_thinking", True),
              "training_checkpoint_path": str(save), "inference_model_path": str(model),
              "iteration": step, "seconds": time.monotonic() - started, "command": cmd, "config": train}
    if epoch_save:
        times = [read(p).get("seconds") for p in root.glob(f"logs/attempts/*/train-round-{n:03}.json")]
        result.update(epoch_results(directory, dataset["samples"], batch, step, epochs),
                      seconds=sum(times) if all(t is not None for t in times) else None,
                      supervised_target_tokens=dataset["supervised_target_tokens"])
    print(f"Finished SFT at iteration {step}", flush=True)
    write(result_path, result)
    return result
