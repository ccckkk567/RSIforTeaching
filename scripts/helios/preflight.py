#!/usr/bin/env python3
"""Check the declared Helios layout and selected task images without starting a trial."""
import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml
from harbor.models.task.config import TaskConfig
from harbor.models.task.paths import TaskPaths
from harbor.models.task.verifier_mode import resolve_verifier_environment_definition

import rsiforteaching
from rsiforteaching.config import load_config, run_dir
from rsiforteaching.integrations.harbor import task_paths
from rsiforteaching.integrations.local_sif import LocalSIFEnvironment, resolve_sif


REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.getenv("RSI_DATA", "/net/scratch/hscra/plgrid/plgrunqilin/fat01"))
GROUP = Path(os.getenv("RSI_GROUP", "/net/storage/pr3/plgrid/plggdvps/plgrunqilin/fat01/RSIforTeaching"))


def readable(path):
    return path.is_file() and os.access(path, os.R_OK) and path.stat().st_size > 0


def model_files(directory):
    import json
    yield directory / "config.json"
    yield directory / "tokenizer_config.json"
    yield directory / "tokenizer.json"
    index = directory / "model.safetensors.index.json"
    if index.exists():
        yield index
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards:
            raise ValueError(f"Empty model weight index: {index}")
        for name in sorted(shards):
            yield directory / name
    else:
        yield directory / "model.safetensors"


def task_requirements(task, spec, sif_root):
    env = spec.environment
    problems = []
    if env.gpus or env.tpu or env.os.value != "linux":
        problems.append(f"requires gpus={env.gpus}, tpu={env.tpu}, OS={env.os.value}")
    for section in (env, spec.agent, spec.verifier):
        if section.network_mode and section.network_mode.value != "public":
            problems.append(f"requires network_mode={section.network_mode.value}")
    for step in spec.steps or [None]:
        verifier = resolve_verifier_environment_definition(spec, TaskPaths(task), step)
        if verifier is not None:
            resolve_sif(verifier.directory, sif_root, verifier.config.docker_image)
            if verifier.config.gpus or verifier.config.tpu or verifier.config.os.value != "linux":
                problems.append("dedicated verifier requires unsupported hardware/OS")
            if verifier.config.network_mode.value != "public":
                problems.append(f"dedicated verifier requires network_mode={verifier.config.network_mode.value}")
    for filename in ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml"):
        path = task / "environment" / filename
        if path.is_file():
            services = (yaml.safe_load(path.read_text()) or {}).get("services", {})
            if len(services) > 1:
                problems.append(f"{filename} requires {len(services)} services")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--local", required=True)
    parser.add_argument("--split", choices=("train", "dev", "test", "all"), required=True)
    parser.add_argument("--method", choices=("base", "expert_sft", "static_teaching", "ours"))
    parser.add_argument("--cpu-memory-mb", type=int, required=True, help="CPU component total allocation in MiB")
    parser.add_argument("--gpus", type=int, required=True, help="GPUs allocated on the single ARM node")
    args = parser.parse_args()
    config = load_config(args.config, args.method, args.local)
    problems = []
    if Path(rsiforteaching.__file__).resolve().parent != REPO / "src/rsiforteaching":
        problems.append(f"Wrong project import: {rsiforteaching.__file__}")
    expected_venv = Path(os.getenv("RSI_CPU_VENV", str(GROUP / "env/rsiforteaching-helios-x86")))
    if Path(sys.prefix).resolve() != expected_venv.resolve():
        problems.append(f"Workflow interpreter {sys.executable} is outside {expected_venv}")
    for role in ("inference", "training"):
        wrapper = Path(config[role]["python"])
        if wrapper.resolve() != REPO / "scripts/helios" / f"{role}-python" or not os.access(wrapper, os.X_OK):
            problems.append(f"Invalid {role} wrapper: {wrapper}")
    for command in ("srun", "apptainer", "singularity"):
        if not shutil.which(command):
            problems.append(f"{command} missing from PATH")
    train = config["training"]
    if train["nodes"] != 1 or not 1 <= config["inference"]["tp"] <= args.gpus or not 1 <= train["gpus_per_node"] <= args.gpus:
        problems.append("Inference/training requests exceed the single-node allocation")
    arm_env = Path(os.getenv("RSI_ARM_ENV", str(GROUP / "env/slime-arm")))
    megatron = Path(os.getenv("RSI_MEGATRON", str(GROUP / "runtimes/Megatron-LM")))
    for path in [Path(os.getenv("RSI_ARM_SIF", str(DATA / "containers/sglang-v0.5.21-arm64.sif"))),
                 arm_env / "bin/python", Path(train["slime_path"]) / "train.py",
                 megatron / "megatron/core/__init__.py", *model_files(Path(config["student"]["model_path"]))]:
        if not readable(path):
            problems.append(f"Missing/empty/unreadable: {path}")
    run = run_dir(config)
    output = Path(config["output_root"]).resolve()
    allowed = (GROUP / "outputs/helios", GROUP / "outputs/helios-smoke")
    if not any(output.is_relative_to(base.resolve()) for base in allowed):
        problems.append(f"Output is outside Helios output roots: {run}")
    parent = next((p for p in (output, *output.parents) if p.exists()), None)
    if parent is None or not os.access(parent, os.W_OK | os.X_OK):
        problems.append(f"Output parent is not writable: {parent}")
    else:
        stat = os.statvfs(parent)
        print(f"Output filesystem: {stat.f_bavail * stat.f_frsize // 2**30} GiB, {stat.f_favail} free inodes")
    if config["method"] != "base" and not os.getenv("TINKER_API_KEY"):
        problems.append("TINKER_API_KEY is unset")
    if config.get("tracking", {}).get("mode") == "online" and not os.getenv("SWANLAB_API_KEY"):
        print("SWANLAB_API_KEY is unset; online reporting requires an existing SDK login.")

    benchmark = config["benchmark"]
    backend = benchmark["environment"]
    if backend.get("type") or backend.get("import_path") != "rsiforteaching.integrations.local_sif:LocalSIFEnvironment":
        problems.append("Select LocalSIFEnvironment in the local overlay")
    options = LocalSIFEnvironment.parse_options(backend.get("kwargs"))
    splits = benchmark["splits"] if args.split == "all" else [args.split]
    for split in splits:
        tasks = task_paths(benchmark, split)
        expected = benchmark["data"]["counts"][split]
        if len(tasks) != expected:
            problems.append(f"{split}: expected {expected} tasks, found {len(tasks)}")
        memory = []
        present = 0
        for task in tasks:
            try:
                spec = TaskConfig.model_validate_toml((task / "task.toml").read_text(encoding="utf-8"))
                resolve_sif(task / "environment", options.sif_root, spec.environment.docker_image)
                present += 1
                problems.extend(f"{task.name}: {issue}" for issue in task_requirements(task, spec, options.sif_root))
                memory.append(spec.environment.memory_mb or 0)
            except (ValueError, OSError) as error:
                problems.append(f"{task.name}: {error}")
        concurrency = config["teaching" if split == "train" else "evaluation"]["concurrency"]
        known_total = sum(sorted(memory, reverse=True)[:concurrency])
        print(f"{split}: {present}/{len(tasks)} readable SIFs; top {concurrency} task memory requests sum to "
              f"{known_total} MiB; {memory.count(0)} unspecified. Allow additional host memory.")
        if args.cpu_memory_mb <= known_total:
            problems.append(f"CPU component {args.cpu_memory_mb} MiB leaves no workflow headroom for {split}")
    for issue in problems:
        print(issue, file=sys.stderr)
    if problems:
        raise SystemExit(1)
    print("Static checks passed. Runtime, isolation and formal capacity need separate Helios validation.")


if __name__ == "__main__":
    main()
