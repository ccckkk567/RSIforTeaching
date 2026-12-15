import argparse
import asyncio
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from uuid import uuid4

import yaml

from rsiforteaching.attempts import attempt
from rsiforteaching.config import load_config, run_dir
from rsiforteaching.evaluation.metrics import summarize
from rsiforteaching.integrations.service import StudentService
from rsiforteaching.integrations.swanlab import reporting
from rsiforteaching.state import read
from rsiforteaching.student.harness import require_training_thinking
from rsiforteaching.workflows.experiment import evaluate_student, initialize, open_run, run_experiment, scientific_config


def evaluation_root(config, split, resume_dir):
    parent = run_dir(config) / "standalone"
    appworld = config["benchmark"].get("runner") == "appworld"
    if appworld:
        config["standalone_split"] = split
    if not resume_dir:
        root = parent / uuid4().hex
        initialize(root, config)
        return root
    root = Path(resume_dir).resolve(strict=True)
    if not appworld or root.parent != parent.resolve():
        raise ValueError("--resume-dir requires an AppWorld base/standalone run")
    saved = yaml.safe_load((root / "config.yaml").read_text(encoding="utf8"))
    if scientific_config(saved) != scientific_config(config) or read(root / "state.json")["student"] != config["student"]["model_path"]:
        raise ValueError("Resume with the same evaluation split, checkpoint and configuration")
    return root


async def dispatch(args):
    if args.command == "summarize":
        summaries = []
        for directory in args.run_dir:
            root = Path(directory).resolve()
            summary = summarize(root)
            if args.swanlab:
                config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
                config["tracking"] = {**config.get("tracking", {}), "mode": "online"}
                with redirect_stdout(sys.stderr), attempt(root, config, "summary"), reporting(root, config) as reporter:
                    if reporter:
                        reporter.publish(summary)
            summaries.append(summary)
        return summaries
    if args.command in ("train", "export-sft"):
        root = Path(args.run_dir).resolve()
        config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
        require_training_thinking(config["student"])
        state = read(root / "state.json")
        stage = "train" if args.command == "train" else "export"
        if state["stage"] != stage or state["round"] != args.round:
            raise ValueError(f"Requested {stage} round {args.round}; state is {state['stage']} round {state['round']}")
        return await run_experiment(root, config, stage, getattr(args, "resume_training", False))
    config = load_config(args.config, getattr(args, "method", None), args.local)
    if args.command == "evaluate":
        if args.split not in ("dev", "test") and config["benchmark"].get("runner") != "appworld":
            raise ValueError(f"{args.split} is only available for AppWorld")
        config["method"], config["student"]["model_path"] = "base", str(Path(args.checkpoint).resolve(strict=True))
        root = evaluation_root(config, args.split, getattr(args, "resume_dir", None))
        with attempt(root, config, "evaluate"):
            service = StudentService(root, config)
            try:
                await service.activate(config["student"]["model_path"])
                result = await evaluate_student(root, config, args.split, 0, service.active)
                if config["benchmark"].get("runner") == "appworld" and args.split.startswith("test"):
                    result = {k: v for k, v in result.items() if k != "tasks"}
                return {"run": str(root), **result}
            finally:
                await service.stop()
    if args.command == "teach" and config["method"] == "base":
        raise ValueError("base has no teaching stage")
    if args.resume_training and not args.resume:
        raise ValueError("--resume-training requires --resume")
    root = open_run(config, args.resume)
    if args.resume_training and read(root / "state.json")["stage"] != "train":
        raise ValueError("--resume-training requires an interrupted train stage")
    if args.command == "teach" and read(root / "state.json")["stage"] not in ("baseline", "teaching"):
        raise ValueError("teach starts at baseline or teaching")
    return await run_experiment(root, config, "teaching" if args.command == "teach" else None, args.resume_training)


def main():
    parser = argparse.ArgumentParser(prog="rsiforteaching")
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "teach", "evaluate"):
        sub = subs.add_parser(name)
        sub.add_argument("--config", required=True)
        sub.add_argument("--local", help="Machine-specific YAML overrides")
        if name == "evaluate":
            sub.add_argument("--checkpoint", required=True)
            sub.add_argument("--resume-dir", help="Continue an interrupted standalone AppWorld evaluation")
            sub.add_argument("--split", choices=("dev", "test", "official_dev", "test_normal", "test_challenge"), required=True)
        else:
            sub.add_argument("--method", choices=("ours", "base", "expert_sft", "static_teaching"))
            sub.add_argument("--resume", action="store_true")
            sub.add_argument("--resume-training", action="store_true", help="Restore the active round's training checkpoint")
    for name in ("export-sft", "train"):
        sub = subs.add_parser(name)
        sub.add_argument("--run-dir", required=True)
        sub.add_argument("--round", type=int, required=True)
        if name == "train":
            sub.add_argument("--resume-training", action="store_true")
    sub = subs.add_parser("summarize")
    sub.add_argument("--run-dir", nargs="+", required=True)
    sub.add_argument("--swanlab", action="store_true", help="Publish completed results online")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(dispatch(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
