import argparse
import asyncio
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from uuid import uuid4

import yaml

from rsiforteaching.attempts import attempt
from rsiforteaching.config import is_v2, is_v5, is_v6, student_first, paired_protocol, comparable_config, check_ancestors, load_config, merge, run_dir
from rsiforteaching.data.expert import collect_expert, expert_root
from rsiforteaching.evaluation.collect import collect, workflow_summary
from rsiforteaching.evaluation.metrics import saved_score
from rsiforteaching.integrations.service import StudentService
from rsiforteaching.integrations.swanlab import reporting
from rsiforteaching.state import read
from rsiforteaching.student.harness import require_training_thinking
from rsiforteaching.workflows.experiment import evaluate_student, initialize, job_runner, open_run, run_experiment
from rsiforteaching.workflows.sources import round_finished, student_at, workflow_config


def evaluation_config(args):
    early = getattr(args, "ablation_test", False)
    pilot = getattr(args, "pilot_r3", False)
    if early and (not args.source_run or args.source_round not in (1, 2, 3, 4, 5) or args.split != "test"):
        raise ValueError("--ablation-test requires a completed source Run R1 through R5 and the test split")
    if pilot and (not args.source_run or args.source_round != 3 or args.split != "test"):
        raise ValueError("--pilot-r3 requires a completed source Run R3 and the test split")
    concurrency = getattr(args, "eval_concurrency", None)
    seed = getattr(args, "inference_seed", None)
    if (concurrency is not None or seed is not None) and not args.source_run:
        raise ValueError("Evaluation overrides require --source-run")
    if args.source_run is None and args.source_round is None:
        if not args.config or not args.checkpoint:
            raise ValueError("External evaluation requires --config and --checkpoint")
        config = load_config(args.config, "base", args.local, student=args.student, checkpoint=args.checkpoint)
        config.pop("source", None)
        return config
    if not args.source_run or args.source_round is None or args.config or args.checkpoint or args.student is not None:
        raise ValueError("Use --source-run and --source-round together without --config, --checkpoint or --student")
    origin = Path(args.source_run).resolve()
    config = workflow_config(origin)
    n = args.source_round
    state = read(origin / "state.json")
    variant = config["student"]["variant"]
    supported_pilot = variant == "qwen3.5-4B" or (
        pilot and not early and variant == "qwen3.5-0.8B" and config["method"] == "expert_sft"
    )
    if pilot or early:
        v5 = is_v5(config) and (not early or n in (1, 2)) and supported_pilot and config["method"] in ("static_teaching", "ours", "expert_sft")
        v6 = (is_v6(config) and early and n in (1, 2, 3, 4, 5) and variant == "qwen3.5-0.8B"
              and config["method"] in ("static_teaching", "ours", "expert_sft", "self_training"))
        if early and is_v5(config) and n not in (1, 2):
            raise ValueError("V5 --ablation-test requires R1 or R2")
        if not (v5 or v6) or not round_finished(state, n):
            raise ValueError(f"Pilot requires a supported WebShop run completed through R{n}")
    if n > state["round"]:
        raise ValueError(f"{origin} R{n}: future round")
    info = student_at(origin, config, n)
    if args.local:
        overlay = yaml.safe_load(Path(args.local).read_text(encoding="utf8")) or {}
        allowed = {"inference": {"python", "tp", "startup_timeout", "bind_host", "readiness"},
                   "student": {"api_url_env", "api_key_env"}}
        for section, fields in overlay.items():
            if section not in allowed or not isinstance(fields, dict):
                raise ValueError(f"Invalid evaluation override: {section}")
            for field in fields:
                if field not in allowed[section]:
                    raise ValueError(f"Invalid evaluation override: {section}.{field}")
        config = merge(config, overlay)
    if concurrency is not None:
        if concurrency < 1:
            raise ValueError("--eval-concurrency must be positive")
        config["evaluation"]["concurrency"] = concurrency
    if seed is not None:
        extra = config["inference"].setdefault("extra_args", [])
        if not 0 <= seed < 2**31 or any(str(a).partition("=")[0] == "--random-seed" for a in extra):
            raise ValueError("Invalid or duplicate inference seed")
        extra.extend(["--random-seed", str(seed)])
    config.pop("reuse_v3", None)
    config["standalone"] = dict(source_run=str(origin), source_method=config["method"], source_round=n,
                                split=args.split, **info)
    if pilot:
        config["standalone"]["pilot_r3"] = True
    if early:
        config["standalone"]["ablation_test"] = True
    config["method"] = "base"
    config["student"]["model_path"] = info["checkpoint"]
    return config


def evaluation_root(config, split, resume_dir):
    meta = config.setdefault("standalone", dict(source_run=None, source_method=None, source_round=None,
                                                checkpoint=config["student"]["model_path"], split=split))
    if meta["split"] != split or config["method"] != "base":
        raise ValueError("Inconsistent standalone split or method")
    if meta["source_run"]:
        owner = Path(meta["source_run"])
        group = f"round_{meta['source_round']:03}"
    else:
        owner = run_dir(config)
        check_ancestors(owner, config["output_root"])
        if (owner / "state.json").exists():
            workflow_config(owner)
        group = "external"
    parent = owner / "standalone" / group / split
    appworld = config["benchmark"].get("runner") in ("appworld", "webshop")
    if not resume_dir:
        root = parent / uuid4().hex
        meta["eval_id"] = root.name
        initialize(root, config)
        return root
    root = Path(resume_dir).resolve(strict=True)
    if not appworld or root.parent != parent.resolve():
        raise ValueError("--resume-dir requires the same AppWorld standalone owner and split")
    meta["eval_id"] = root.name
    saved = yaml.safe_load((root / "config.yaml").read_text(encoding="utf8"))
    state = read(root / "state.json")
    if comparable_config(saved) != comparable_config(config) or state["method"] != "base" or state["student"] != config["student"]["model_path"]:
        raise ValueError("Resume with the same evaluation split, checkpoint and configuration")
    return root


async def dispatch(args):
    if args.command == "collect":
        return collect(args.root, args.out)
    if args.command == "summarize":
        summaries = []
        for directory in args.run_dir:
            root = Path(directory).resolve()
            config = workflow_config(root)
            summary = workflow_summary(root, config)
            if args.swanlab:
                config["tracking"] = {**config.get("tracking", {}), "mode": "online"}
                with redirect_stdout(sys.stderr), attempt(root, config, "summary"), reporting(root, config) as reporter:
                    if reporter:
                        reporter.publish(summary)
            summaries.append(summary)
        return summaries
    if args.command in ("train", "export-sft"):
        root = Path(args.run_dir).resolve()
        config = workflow_config(root)
        require_training_thinking(config["student"])
        state = read(root / "state.json")
        stage = "train" if args.command == "train" else "export"
        if state["stage"] != stage or state["round"] != args.round:
            raise ValueError(f"Requested {stage} round {args.round}; state is {state['stage']} round {state['round']}")
        return await run_experiment(root, config, stage, getattr(args, "resume_training", False))
    if args.command == "evaluate":
        config = evaluation_config(args)
        if paired_protocol(config):
            from rsiforteaching.data.manifests import bind_v2_inputs
            if args.split not in config["evaluation"]["final_splits"]:
                raise ValueError("Paired protocol standalone evaluations are final splits only")
            if student_first(config) and "standalone" in config:
                meta = config["standalone"]
                if (not meta.get("pilot_r3") and not meta.get("ablation_test")
                        and meta["source_round"] != (0 if meta["source_method"] == "base" else 9)):
                    if is_v6(config):
                        raise ValueError("V6 standalone test requires S0 or S9")
                    raise ValueError("V5 standalone test requires S0, S9, --ablation-test or --pilot-r3")
            else:
                bind_v2_inputs(config)
        if not config["benchmark"]["splits"].get(args.split):
            raise ValueError(f"Missing configured split: {args.split}")
        root = evaluation_root(config, args.split, getattr(args, "resume_dir", None))
        with attempt(root, config, "evaluate"):
            path = root / "evaluations" / args.split / f"{args.split}-round-000" / "metrics.json"
            if path.is_file():
                result = saved_score(path, args.split, 0, config["student"]["model_path"])
            else:
                service = StudentService(root, config)
                try:
                    await service.activate(config["student"]["model_path"])
                    result = await evaluate_student(root, config, args.split, 0, service.active)
                finally:
                    await service.stop()
            if args.split.startswith("test"):
                result = {k: v for k, v in result.items() if k != "tasks"}
            return {"run": str(root), **result, **config["standalone"]}
    config = load_config(args.config, args.method, args.local, student=args.student, name=args.name,
                         seed=args.seed, condition=args.condition)
    if getattr(args, "expert_format", None):
        config["teacher"]["expert_format"] = args.expert_format
    if args.command == "collect-expert":
        return await collect_expert(config, args.round, job_runner(config))
    if origin := getattr(args, "reuse_v3", None):
        if student_first(config):
            raise ValueError("Student-first workflows cannot reuse V3")
        if args.expert_root:
            raise ValueError("Choose --reuse-v3 or --expert-root")
        config["reuse_v3"] = str(Path(origin).resolve())
    if getattr(args, "skip_r0", False):
        config["evaluation"]["skip_r0"] = True
    if args.shared_r0:
        if config["method"] == "base" or not (is_v2(config) or config["evaluation"].get("independent_dev")):
            raise ValueError("--shared-r0 requires a dual-evaluation training Run")
        config["evaluation"]["shared_r0_run"] = str(Path(args.shared_r0).resolve())
    if args.expert_root:
        if config["method"] != "expert_sft":
            raise ValueError("--expert-root requires expert_sft")
        config["training"]["expert_root"] = str(Path(args.expert_root).resolve())
    if args.command == "expert-path":
        return str(expert_root(config))
    if args.command == "path":
        return str(run_dir(config))
    if args.command == "teach" and config["method"] == "base":
        raise ValueError("base has no teaching stage")
    through = getattr(args, "through_round", None)
    if through is not None and (config["method"] == "base" or not 1 <= through <= config["rounds"]):
        raise ValueError("--through-round requires a configured training round")
    if args.resume_training and not args.resume:
        raise ValueError("--resume-training requires --resume")
    recover = getattr(args, "resume_if_exists", False)
    resume = args.resume
    if recover:
        target = run_dir(config)
        resume = (target / "state.json").is_file()
        if not resume and target.exists() and any(target.iterdir()):
            raise ValueError(f"Run files without state.json, inspect before starting: {target}")
    root = open_run(config, resume)
    state = read(root / "state.json")
    if getattr(args, "final_test_only", False) and (
        state["round"] != (0 if config["method"] == "base" else config["rounds"]) or state["stage"] not in ("test", "done")
    ):
        raise ValueError("Final Test requires a completed final training round")
    if args.resume_training and state["stage"] != "train":
        raise ValueError("--resume-training requires an interrupted train stage")
    if args.command == "teach" and state["stage"] not in ("baseline", "teaching"):
        raise ValueError("teach starts at baseline or teaching")
    if through is not None and (state["round"] > through or state["stage"] == "done"):
        print(f"Already past R{through}, skipping {root}", flush=True)
        return state
    resume_training = args.resume_training
    if recover and state["stage"] == "train":
        directory = root / "checkpoints" / f"round_{state['round']:03}"
        if config["training"].get("mode") == "b1" and not is_v6(config):
            directory = root / "checkpoints/stream"
        # train_student checks the matching iteration and dataset cursor before launching Slime.
        resume_training = (directory / "megatron/latest_checkpointed_iteration.txt").is_file()
    if recover:
        print(f"{'Resume' if resume else 'Start'} R{state['round']} {state['stage']} "
              f"resume_training={resume_training} through_round={through}", flush=True)
    stop = "teaching" if args.command == "teach" else None
    if getattr(args, "pause_before_test", False):
        stop = "before_test"
    return await run_experiment(root, config, stop, resume_training, through_round=through)


def main():
    parser = argparse.ArgumentParser(prog="rsiforteaching")
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "teach", "path", "evaluate", "collect-expert", "expert-path"):
        sub = subs.add_parser(name)
        sub.add_argument("--config", required=name != "evaluate")
        sub.add_argument("--local", help="Machine-specific YAML overrides")
        sub.add_argument("--student")
        if name == "evaluate":
            sub.add_argument("--checkpoint")
            sub.add_argument("--source-run")
            sub.add_argument("--source-round", type=int)
            sub.add_argument("--pilot-r3", action="store_true", help="Independent WebShop V5 R3 pilot Test")
            sub.add_argument("--ablation-test", action="store_true", help="Independent WebShop V5 4B R1/R2 or V6 0.8B R1-R5 Test")
            sub.add_argument("--eval-concurrency", type=int, help="Parallel tasks for a standalone source evaluation")
            sub.add_argument("--inference-seed", type=int, help="SGLang server seed for a standalone source evaluation")
            sub.add_argument("--resume-dir", help="Continue an interrupted standalone AppWorld evaluation")
            sub.add_argument("--split", choices=("dev", "test", "official_dev", "test_normal", "test_challenge"), required=True)
        else:
            sub.add_argument("--method", choices=("ours", "base", "expert_sft", "static_teaching", "self_training"))
            sub.add_argument("--seed", type=int)
            sub.add_argument("--name")
            sub.add_argument("--condition")
            if name in ("collect-expert", "expert-path"):
                sub.add_argument("--expert-format", choices=("json_schema",))
            if name == "collect-expert":
                sub.set_defaults(method="expert_sft")
                sub.add_argument("--round", type=int, required=True)
                continue
            sub.add_argument("--shared-r0")
            sub.add_argument("--expert-root")
            if name in ("path", "expert-path"):
                continue
            mode = sub.add_mutually_exclusive_group()
            mode.add_argument("--resume", action="store_true")
            if name == "run":
                sub.add_argument("--reuse-v3", help="Use a matching AppWorld V3 Base or Expert Run for V4 final tests")
                sub.add_argument("--skip-r0", action="store_true", help="Start AppWorld v2 Expert SFT without local R0 scores")
                mode.add_argument("--resume-if-exists", action="store_true",
                                  help="Start a missing Run or recover its saved stage and training checkpoint")
                sub.add_argument("--through-round", type=int, help="Pause before the following round of this Run")
                final = sub.add_mutually_exclusive_group()
                final.add_argument("--pause-before-test", action="store_true", help="Leave final Test for a separate job")
                final.add_argument("--final-test-only", action="store_true", help="Resume only the final Test stage")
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
    sub = subs.add_parser("collect")
    sub.add_argument("--root", required=True)
    sub.add_argument("--out")
    args = parser.parse_args()
    result = asyncio.run(dispatch(args))
    print(result if args.command in ("path", "expert-path") else json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
