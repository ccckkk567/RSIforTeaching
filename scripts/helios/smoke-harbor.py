#!/usr/bin/env python3
"""Exercise the pinned Harbor lifecycle, with original verifier and no model."""
import argparse
import asyncio
import os
from pathlib import Path
from uuid import uuid4

from harbor.agents.nop import NopAgent
from harbor.job import Job
from harbor.models.job.config import JobConfig
from harbor.models.task.config import TaskConfig

from rsiforteaching.config import load_config
from rsiforteaching.integrations.harbor import task_paths
from rsiforteaching.integrations.local_sif import resolve_sif


class IsolationAgent(NopAgent):
    """A second trial must start with a fresh writable container filesystem."""
    def __init__(self, *args, marker, **kwargs):
        super().__init__(*args, **kwargs)
        self.marker = marker

    async def run(self, instruction, environment, context):
        # The marker is generated here on the host and contains only UUID hex.
        marker = f"/tmp/rsi-isolation-{self.marker}"
        check = await environment.exec(
            command=f"test ! -e {marker} && printf isolated > {marker} && test \"$(cat {marker})\" = isolated",
            timeout_sec=20,
        )
        if check.return_code != 0:
            raise RuntimeError("Trial could not create a fresh, readable isolation marker")


async def smoke(args):
    config = load_config(args.config, local=args.local)
    benchmark = config["benchmark"]
    backend = benchmark["environment"]
    if backend.get("type") or backend.get("import_path") != "rsiforteaching.integrations.local_sif:LocalSIFEnvironment":
        raise ValueError("Select LocalSIFEnvironment in the local overlay")
    sif_root = Path(backend["kwargs"]["sif_root"])
    output = Path(args.output).resolve()
    group = Path(os.getenv("RSI_GROUP", "/net/storage/pr3/plgrid/plggdvps/plgrunqilin/fat01/RSIforTeaching"))
    if not output.is_relative_to((group / "outputs/helios-smoke").resolve()):
        raise ValueError("Choose an output under GROUP/outputs/helios-smoke")
    tasks = task_paths(benchmark, args.split)
    for task in tasks:
        if args.task and task.name != args.task:
            continue
        spec = TaskConfig.model_validate_toml((task / "task.toml").read_text(encoding="utf-8"))
        try:
            sif = resolve_sif(task / "environment", sif_root, spec.environment.docker_image)
        except FileNotFoundError:
            if args.task:
                raise
            continue
        break
    else:
        raise ValueError(f"No matching manifest task with a readable SIF in {args.split}")
    attempts = 2 if args.isolation else 1
    agent = {"import_path": "harbor.agents.nop:NopAgent"}
    if args.isolation:
        agent = {"import_path": "__main__:IsolationAgent", "kwargs": {"marker": uuid4().hex}}
    elif args.oracle:
        agent = {"import_path": "harbor.agents.oracle:OracleAgent"}
    name = f"{task.name}-smoke-{uuid4().hex[:10]}"
    print(f"Task {task}, image {sif}, logs {output / name}", flush=True)
    job = await Job.create(JobConfig.model_validate({
        "jobs_dir": output, "job_name": name, "tasks": [{"path": task}],
        "n_concurrent_trials": 1, "n_attempts": attempts, "retry": {"max_retries": 0},
        "agents": [agent], "environment": {**backend, "force_build": False, "delete": True, "stream": False},
    }))
    outcomes = []

    async def ended(event):
        result = event.result
        errors = [exc.exception_type for exc in result.recorded_exceptions()]
        rewards = (result.verifier_result.rewards or {}) if result.verifier_result else {}
        reward = rewards.get(benchmark["reward_key"])
        matches = args.expect_reward is None or reward == args.expect_reward
        outcomes.append((result.id, result.reward_valid and matches and not errors))
        print(f"{result.trial_name}: reward={reward}, expected={args.expect_reward}, "
              f"reward_valid={result.reward_valid}, exceptions={errors}", flush=True)

    job.on_trial_ended(ended)
    await job.run()
    if len({trial for trial, _ in outcomes}) != attempts or any(not valid for _, valid in outcomes):
        raise RuntimeError(f"Harbor smoke failed. Inspect {output / name}")
    print("Harbor trials returned valid verifier results. Check provider cleanup in the trial logs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--local", required=True)
    parser.add_argument("--split", required=True, choices=("train", "dev", "test"))
    parser.add_argument("--task", help="Exact task directory name in the selected split")
    parser.add_argument("--output", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--isolation", action="store_true", help="Run two serial trials with a shared marker name")
    mode.add_argument("--oracle", action="store_true", help="Run the original solution in a validation-only trial")
    parser.add_argument("--expect-reward", type=float, help="Require this reward from each verifier run")
    asyncio.run(smoke(parser.parse_args()))
