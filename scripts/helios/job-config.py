"""Read the same config as the RSI CLI before requesting a Helios allocation."""
import argparse
import os
import sys
from pathlib import Path

import yaml
import rsiforteaching.config as rsi


def main():
    repo = Path(os.environ["RSI_REPO"]).resolve(strict=True)
    if Path(rsi.__file__).resolve() != repo / "src/rsiforteaching/config.py":
        raise ValueError("Use a workflow venv installed from this Helios checkout")
    stage, *arguments = sys.argv[1:]
    parser = argparse.ArgumentParser(allow_abbrev=False)
    if stage in ("check", "evaluate-round", "rewrite-sft"):
        if "--" not in arguments or arguments[-1] == "--":
            parser.error(f"{stage} requires arguments after --")
        arguments = arguments[:arguments.index("--")]
    if stage in ("train", "export-sft"):
        parser.add_argument("--run-dir", required=True, type=Path)
        args, _ = parser.parse_known_args(arguments)
        root = args.run_dir.resolve(strict=True)
        config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    elif stage in ("run", "teach", "evaluate", "evaluate-round", "check", "ablate", "rewrite-sft"):
        parser.add_argument("--config", required=True)
        parser.add_argument("--local", required=True)
        parser.add_argument("--method", required=stage == "evaluate-round")
        parser.add_argument("--student")
        parser.add_argument("--seed", type=int)
        parser.add_argument("--name")
        parser.add_argument("--condition")
        args, _ = parser.parse_known_args(arguments)
        if not args.config or not args.local:
            parser.error("config and local overlay paths must be non-empty")
        config = rsi.load_config(args.config, "base" if stage == "evaluate" else args.method, args.local,
                                 student=args.student, seed=args.seed, name=args.name, condition=args.condition)
        root = rsi.run_dir(config)
    else:
        parser.error(f"Unknown Helios command {stage!r}")

    inference, train = config["inference"], config["training"]
    scripts = repo / "scripts/helios"
    for path, role in ((inference["python"], "inference"), (train["python"], "training")):
        if not path or Path(path).resolve() != scripts / f"{role}-python":
            raise ValueError(f"Set {role}.python to the Helios wrapper in this checkout")
    if train["nodes"] != 1:
        raise ValueError("Helios requires training.nodes=1")
    for count in (inference["tp"], train["gpus_per_node"]):
        if type(count) != int or not 1 <= count <= int(os.environ["RSI_GPU_COUNT"]):
            raise ValueError("Stage GPU count exceeds the allocation or is invalid")
    output = Path(config["output_root"]).resolve()
    outputs = Path(os.environ["RSI_DATA"]).resolve() / "outputs"
    allowed = ("helios-smoke",) if stage == "check" else ("helios", "helios-smoke")
    if not any(output.is_relative_to(outputs / name) for name in allowed):
        raise ValueError(f"Expected output_root below {outputs} in {allowed}")
    if not root.resolve().is_relative_to(output):
        raise ValueError("Run is outside its configured Helios output root")
    for value in (root, output, inference["tp"], train["gpus_per_node"], train["slime_path"], config["student"]["model_path"],
                  config["benchmark"].get("runner", "harbor")):
        if value is None or "\n" in str(value) or "\r" in str(value):
            raise ValueError("Expected configured paths and GPU counts")
        print(value)


if __name__ == "__main__":
    main()
