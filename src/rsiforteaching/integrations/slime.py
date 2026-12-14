import asyncio
import time
from pathlib import Path

from rsiforteaching.attempts import current_attempt
from rsiforteaching.config import required, student_environment
from rsiforteaching.state import read, write
from rsiforteaching.student.harness import require_training_thinking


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
    if not resume and any(p != save or not save.is_dir() or any(save.iterdir()) for p in directory.iterdir()):
        raise ValueError(f"Existing training artifacts in {directory}. Use --resume-training with a saved iteration.")
    batch = train["batch"]
    if batch < 1 or dataset["samples"] < batch:
        raise ValueError("Training batch must fit the nonempty dataset")
    hf = directory / "hf_{rollout_id}"
    cmd = ["bash", str(Path(config["project"]) / "scripts/training/full-sft.sh"),
           required(train, "python"), config["student"]["model_args"],
           "--actor-num-nodes", str(required(train, "nodes")), "--actor-num-gpus-per-node", str(required(train, "gpus_per_node")),
           "--hf-checkpoint", str(source), "--load", str(save if resume else source), "--save", str(save),
           "--save-interval", str(train["save_interval"]), "--save-hf", str(hf),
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
        if not cursor.is_file():
            raise FileNotFoundError(f"Missing same-round dataset cursor: {cursor}")
        cmd.extend(["--start-rollout-id", str(step + 1)])
    start = time.monotonic()
    log_path = current_attempt.get() / f"train-round-{n:03}.log"
    print(f"Starting training: {log_path}", flush=True)
    with log_path.open("ab") as log:
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=repo, env=student_environment(config),
                                                     stdout=log, stderr=asyncio.subprocess.STDOUT)
        if await proc.wait():
            raise RuntimeError(f"slime exited {proc.returncode}. See {log_path}")
    step = int(tracker.read_text().strip())
    model = directory / f"hf_{step}"
    if not (save / f"iter_{step:07d}").is_dir() or not (model / "config.json").is_file() or not any(model.glob("*.safetensors")):
        raise FileNotFoundError(f"Missing training or HF export at iteration {step} under {directory}")
    result = {"round": n, "source_student_checkpoint": str(source), "dataset_ref": dataset["path"],
              "enable_thinking": dataset.get("enable_thinking", True),
              "training_checkpoint_path": str(save), "inference_model_path": str(model),
              "iteration": step, "seconds": time.monotonic() - start, "command": cmd, "config": train}
    print(f"Finished SFT at iteration {step}", flush=True)
    write(result_path, result)
    return result
