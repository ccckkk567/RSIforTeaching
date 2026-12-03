"""Run H2 or H3 inside a Helios heterogeneous allocation using a smoke local YAML."""
import argparse
import asyncio
import os
import secrets
import subprocess
from pathlib import Path
from uuid import uuid4

import httpx

from rsiforteaching.attempts import current_attempt
from rsiforteaching.config import load_config, run_dir
from rsiforteaching.data.records import Response
from rsiforteaching.integrations.inference import Student, student_connection
from rsiforteaching.integrations.service import StudentService
from rsiforteaching.integrations.slime import train_student
from rsiforteaching.state import append
from rsiforteaching.student.harness import TOOLS, build_request, token_length


async def ask(student_config, tool=False):
    question = ("Call the execute tool once with the command pwd. Do not explain the command."
                if tool else "Reply with the word ready as plain text. Do not use a tool.")
    request = build_request([{"role": "user", "content": question}], student_config)
    reply = await Student(student_config).generate(request)
    if reply.issue:
        raise RuntimeError(f"Student response failed: {reply.issue}")
    if tool:
        if reply.finish_reason != "tool_calls" or not reply.response.tool_calls:
            raise RuntimeError("Expected an execute tool call")
    elif not reply.response.content.strip() or reply.response.tool_calls:
        raise RuntimeError("Expected a plain-text final response")


async def serve_and_check(root, config, checkpoint, check_auth=False):
    url, key = student_connection(config["student"])
    if not key or config["inference"].get("readiness") != "log-and-http":
        raise ValueError("Configure authenticated log-and-http readiness in the smoke local YAML")
    attempt = Path(os.environ["RSI_ATTEMPT"])
    earlier = set(attempt.glob("inference.*/step"))
    service = StudentService(root, config)
    try:
        await service.activate(str(checkpoint))
        if not any(p.stat().st_size for p in set(attempt.glob("inference.*/step")) - earlier):
            raise RuntimeError("No new owned inference Step record after startup")
        if check_auth:
            async with httpx.AsyncClient(timeout=10, trust_env=False) as client:
                denied = await client.get(url + "/models", headers={"Authorization": "Bearer " + secrets.token_hex(32)})
            if denied.status_code not in (401, 403):
                raise RuntimeError(f"Unexpected HTTP {denied.status_code} for incorrect Student key")
        await ask(config["student"])
        if check_auth:
            await ask(config["student"], tool=True)
    finally:
        await service.stop()
    wrapper = Path(config["project"]) / "scripts/helios/gpu-python.sh"
    subprocess.run(["bash", str(wrapper), "assert-stopped", "inference"], check=True)
    with (attempt / "inference.log").open("rb") as log:
        if any(key.encode() in line for line in log):
            raise RuntimeError("Service key found in smoke inference log")
    print(f"Validated inference, log redaction and Step exit for {checkpoint}", flush=True)


async def train_and_reload(root, config):
    source = str(Path(config["student"]["model_path"]).resolve(strict=True))
    batch = config["training"]["batch"]
    if batch < 1:
        raise ValueError("Smoke training needs a positive batch size")
    path = root / "synthetic-sft.jsonl"
    for number in range(batch):
        messages = [{"role": "user", "content": f"What is {number} plus one? Reply with the number."},
                    {**Response(content=str(number + 1)).message(), "step_loss_mask": 1}]
        if token_length(messages, TOOLS, source, False) > config["training"]["sequence_length"]:
            raise ValueError("Synthetic smoke sample exceeds the configured SFT sequence length")
        append(path, {"messages": messages, "tools": TOOLS})
    result = await train_student(root, config, {"student": source, "path": str(path), "samples": batch}, 1)
    step = result["iteration"]
    cursor = Path(result["training_checkpoint_path"]) / "rollout" / f"global_dataset_state_dict_{step}.pt"
    if not cursor.is_file() or not cursor.stat().st_size:
        raise RuntimeError(f"Missing or empty same-round training cursor: {cursor}")
    model = Path(result["inference_model_path"]).resolve(strict=True)
    print(f"SFT checkpoint iteration {step}; HF export {model}; training cursor {cursor}", flush=True)
    await serve_and_check(root, config, model)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("inference", "training"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--local", required=True)
    args = parser.parse_args()
    config = load_config(args.config, local=args.local)
    current_attempt.set(Path(os.environ["RSI_ATTEMPT"]))
    allowed = (Path(os.environ["RSI_DATA"]) / "outputs/helios-smoke").resolve()
    root = (run_dir(config) / f"smoke-{args.phase}-{uuid4().hex}").resolve()
    if not root.is_relative_to(allowed):
        raise ValueError(f"Use a smoke local YAML with output_root under {allowed}")
    root.mkdir(parents=True, exist_ok=False)
    print(f"Helios {args.phase} smoke output: {root}", flush=True)
    if args.phase == "training":
        await train_and_reload(root, config)
    else:
        checkpoint = Path(config["student"]["model_path"]).resolve(strict=True)
        await serve_and_check(root, config, checkpoint, check_auth=True)
        await serve_and_check(root, config, checkpoint)


if __name__ == "__main__":
    asyncio.run(main())
