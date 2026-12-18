"""Site adapter for the private gsched installation. No queue or credential state in Git."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if __package__:
    from .gpu_guard import supervise
else:
    sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
    from gpu_guard import supervise


def recovery(root, method):
    """Choose a restart mode only for an existing, unfinished Run."""
    from rsiforteaching.workflows.sources import workflow_config
    from rsiforteaching.integrations.slime import check_resume

    config = workflow_config(root)
    state = json.loads((root / "state.json").read_text())
    stage, n = state["stage"], state["round"]
    if config["method"] != method or stage not in {
        "baseline", "teaching", "export", "train", "activate", "dev", "feedback", "test"
    }:
        raise ValueError(f"Run mismatch, complete or unknown stage: {stage}")
    if type(n) is not int or n < 0:
        raise ValueError("Invalid Run round")
    flags = ["--resume"]
    if stage == "train":
        directory = root / "checkpoints" / f"round_{n:03}"
        save = directory / "megatron"
        tracker = save / "latest_checkpointed_iteration.txt"
        if (directory / "checkpoint.json").is_file():
            from rsiforteaching.workflows.sources import student_at
            student_at(root, config, n)
        elif tracker.is_file():
            step = int(tracker.read_text().strip())
            if step < 0:
                raise ValueError("Negative Megatron iteration")
            check_resume(save, step)
            flags.append("--resume-training")
        elif directory.exists() and any(
            p.name not in {"epoch_plan.json", "consumption.jsonl"} and
            (p != save or not p.is_dir() or any(p.iterdir())) for p in directory.iterdir()
        ):
            raise ValueError("Partial SFT output without a valid checkpoint. Inspect before resuming.")
    print(f"Existing Run R{n} {stage}: {' '.join(flags)}", flush=True)
    return flags


def plan(root, method, resume, training, auto):
    state = root / "state.json"
    if training and not resume:
        raise ValueError("--resume-training requires --resume")
    if auto and resume:
        raise ValueError("Choose --recover or manual resume flags")
    if not (auto or resume):
        if root.exists() and any(root.iterdir()):
            raise ValueError(f"Existing output, inspect before submitting: {root}")
        return "new", []
    if not state.is_file():
        raise ValueError(f"Cannot recover without {state}")
    stamp = str(state.stat().st_mtime_ns)
    flags = recovery(root, method)
    if not auto and training != ("--resume-training" in flags):
        raise ValueError("Resume flags disagree with current checkpoint. Preview with --recover.")
    if stamp != str(state.stat().st_mtime_ns):
        raise ValueError("Run changed during recovery checks")
    return stamp, flags


def main(site, action, argv):
    os.umask(0o077)
    launching = action == "launch"
    if not launching and action != "schedule":
        raise ValueError("Unknown entry")
    if not launching and argv == ["--events"]:
        log = site / "logs/guard.jsonl"
        if log.is_file():
            with log.open() as f:
                print("".join(deque(f, 20)), end="")
        else:
            print("No guard events recorded.")
        return 0
    p = argparse.ArgumentParser(prog="rsi-sched", allow_abbrev=False,
        description="Preview by default. Use --events alone for the last 20 guard records.")
    if launching:
        p.add_argument("--expected", required=True)
    else:
        p.add_argument("--submit", action="store_true", help="enqueue one real job")
        p.add_argument("--recover", action="store_true", help="derive resume flags from an unfinished Run")
    p.add_argument("group", choices=("alf08", "alf4", "app08", "app4"))
    p.add_argument("method", choices=("base", "expert_sft", "ours", "static_teaching"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume-training", action="store_true")
    args = p.parse_args(argv)
    entry = site.parent / "rsiforteaching/bin/rsi-formal"
    path = subprocess.check_output([entry, args.group, "path", args.method], text=True,
                                   env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}).strip()
    root = Path(path)
    if not root.is_absolute() or "\n" in path:
        raise ValueError("Expected an absolute Run directory from rsi-formal path")
    print(f"Run: {root}", flush=True)
    stamp, flags = plan(root, args.method, args.resume, args.resume_training,
                        not launching and args.recover)
    if launching:
        if args.expected != stamp:
            raise ValueError("Run changed after submission. Inspect before resubmitting.")
        cmd = [entry, args.group, "run", args.method, *flags]
        return supervise(site, cmd, f"{args.group}/{args.method}")
    cmd = [site / "bin/gsched", "run", "--project", "rsi", "--venv", "teaching", "--gpus", "1"]
    if not args.submit:
        cmd.append("--dry-run")
    cmd.extend(["--", site / "bin/rsi-launch", "--expected", stamp, args.group, args.method, *flags])
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    try:
        sys.exit(main(Path(sys.argv[1]), sys.argv[2], sys.argv[3:]))
    except (ValueError, OSError, subprocess.CalledProcessError, KeyError) as exc:
        sys.exit(f"RSI stopped: {exc}")
