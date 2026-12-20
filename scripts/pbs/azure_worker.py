"""Foreground Azure worker for one user's Gadi jobs and one deployment."""
import argparse
import asyncio
import os
import re
import signal
import tempfile
import time
from collections import Counter
from pathlib import Path

from rsiforteaching.config import load_config
from rsiforteaching.integrations.azure_openai import _client, service_code
from rsiforteaching.integrations.gadi_azure import HEARTBEAT
from rsiforteaching.state import read, write


def validate(params, model):
    required = {"model", "input", "store", "max_output_tokens", "safety_identifier", "reasoning"}
    if (not required <= params.keys() or params.keys() - required - {"tools", "text", "extra_body"}
            or params["model"] != model or params["store"] is not False
            or not re.fullmatch("[0-9a-f]{64}", params["safety_identifier"])
            or not isinstance(params["input"], list)
            or any(tool.get("type") != "function" or tool.get("name") != "execute"
                   for tool in params.get("tools", []))
            or set(params["reasoning"]) != {"effort"}
            or ("text" in params and set(params["text"]) != {"format"})
            or ("extra_body" in params and params["extra_body"] !=
                {"prompt_cache_options": {"mode": "explicit", "ttl": "30m"}})):
        raise ValueError("Unexpected Azure parameters")


def failure(exc):
    import openai

    info = dict(status="failed", error=type(exc).__name__)
    if isinstance(exc, openai.APIStatusError):
        info["status_code"] = exc.status_code
        code = service_code(exc)
        if isinstance(code, str) and re.fullmatch(r"[\w.-]{1,80}", code):
            info["code"] = code
    elif isinstance(exc, openai.APIConnectionError):
        info["status"] = "uncertain"
    return info


def claim(path, processing):
    try:
        path.rename(processing)
    except FileNotFoundError:
        return None
    return read(processing)


def finish(processing, packet):
    write(processing.parent.parent / "results" / processing.name, packet)
    processing.unlink()


async def handle(client, model, path, queue_seconds):
    processing = path.parent.parent / "processing" / path.name
    request = await asyncio.to_thread(claim, path, processing)
    if request is None:
        return
    timing = dict(queue_seconds=queue_seconds)
    packet = dict(request_id=path.stem, attempt_id=request["attempt_id"], timing=timing)
    try:
        if request["request_id"] != path.stem:
            raise ValueError("Mismatched ID")
        validate(request["params"], model)
        if time.time() >= request["expires"]:
            packet.update(status="failed", error="queue timeout, not sent")
        else:
            start = time.monotonic()
            try:
                response = await client.responses.create(**request["params"])
            finally:
                timing["api_seconds"] = time.monotonic() - start
            packet.update(status="completed", data=response.model_dump(mode="json", exclude_none=True))
    except Exception as exc:
        packet.update(failure(exc))
    await asyncio.to_thread(finish, processing, packet)


def scan(instance):
    return {job: list((job / "pending").glob("*.json")) for job in instance.iterdir()
            if job.is_dir() and not job.is_symlink() and re.fullmatch(r"[0-9][\w.-]*", job.name)}


async def serve(instance, client, model, stop, concurrency=8, per_job=2):
    active = {}
    seen = {}
    last = None
    delay = 0.02
    heartbeat = instance.parent / "worker.json"
    next_beat = 0
    draining = False
    try:
        while True:
            for path, task in list(active.items()):
                if task.done():
                    del active[path]
                    if error := task.exception():
                        print(f"Azure request {path.stem} uncertain: {type(error).__name__}", flush=True)
            if stop.is_set() and not active:
                break
            if time.monotonic() >= next_beat or stop.is_set() != draining:
                draining = stop.is_set()
                beat = dict(instance=instance.name, updated=time.time(), draining=draining,
                            concurrency=concurrency, per_job=per_job)
                await asyncio.to_thread(write, heartbeat, beat)
                next_beat = time.monotonic() + HEARTBEAT
            if stop.is_set():
                await asyncio.sleep(0.1)
                continue
            jobs = await asyncio.to_thread(scan, instance)
            now = time.monotonic()
            # Observe even when all slots are busy. Keep the oldest item first within a job.
            seen = {p: seen.get(p, now) for paths in jobs.values() for p in paths if p not in active}
            for job, paths in jobs.items():
                jobs[job] = sorted((p for p in paths if p in seen), key=seen.get, reverse=True)
            order = sorted(jobs)
            if last in order:
                cut = order.index(last) + 1
                order = order[cut:] + order[:cut]
            counts = Counter(p.parent.parent for p in active)
            while len(active) < concurrency and not stop.is_set():
                picked = False
                for job in order:
                    if counts[job] >= per_job or not jobs[job]:
                        continue
                    path = jobs[job].pop()
                    wait = time.monotonic() - seen.pop(path)
                    active[path] = asyncio.create_task(handle(client, model, path, wait))
                    counts[job] += 1
                    last, picked = job, True
                    if len(active) == concurrency:
                        break
                if not picked:
                    break
            delay = 0.02 if active or seen else min(0.5, delay * 1.5)
            await asyncio.sleep(delay)
    finally:
        await asyncio.to_thread(heartbeat.unlink, missing_ok=True)
        await asyncio.gather(*active.values(), return_exceptions=True)


async def main(args):
    import fcntl

    os.umask(0o077)
    os.environ.pop("RSI_GADI_AZURE_DIR", None)
    root = args.root
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.is_symlink() or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise RuntimeError("Use a private Azure directory (0700)")
    teacher = load_config(args.config, method="ours",
                          local="configs/local/appworld.yaml")["teacher"]
    stop = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        async with _client(teacher) as client:
            instance = Path(tempfile.mkdtemp(prefix="worker-", dir=root))
            print("Azure worker", instance.name, flush=True)
            await serve(instance, client, teacher["model"], stop, args.concurrency, args.per_job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", default="configs/experiments/appworld-v2.yaml")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--per-job", type=int, default=2)
    args = parser.parse_args()
    if min(args.concurrency, args.per_job) < 1:
        parser.error("Concurrency limits must be positive")
    asyncio.run(main(args))
