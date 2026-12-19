"""One Azure Responses call through a private, job-scoped Gadi directory."""
import asyncio
import os
import re
import sys
import time
from pathlib import Path
from uuid import uuid4

from rsiforteaching.attempts import current_attempt
from rsiforteaching.state import read, write


HEARTBEAT = 5
QUEUE_TIMEOUT = 120
TOTAL_TIMEOUT = 1020


def live_instance(root, *, waiting=False):
    root = Path(root)
    try:
        beat = read(root / "worker.json")
        name = beat["instance"]
        if ((waiting or not beat.get("draining")) and re.fullmatch(r"worker-[\w-]+", name)
                and abs(time.time() - beat["updated"]) <= 30
                and (root / name).is_dir()):
            return root / name
    except (OSError, ValueError, KeyError, TypeError):
        pass
    raise RuntimeError("Gadi Azure worker offline or stale")


def _publish(job, packet):
    for sub in ("processing", "results", "pending"):
        (job / sub).mkdir(parents=True, exist_ok=True)
    write(job / "pending" / (packet["request_id"] + ".json"), packet)


def _withdraw(path):
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False


def _result(path, attempt):
    try:
        packet = read(path)
    except FileNotFoundError:
        return None
    if (packet.get("request_id") != path.stem or packet.get("attempt_id") != attempt
            or packet.get("status") not in ("completed", "failed", "uncertain")):
        raise RuntimeError(f"Azure request {path.stem} uncertain: invalid result")
    return packet


async def exchange(root, params):
    job_id = os.getenv("PBS_JOBID", "")
    if not re.fullmatch(r"[0-9][\w.-]*", job_id):
        raise RuntimeError("Gadi Azure requires PBS_JOBID")
    instance = await asyncio.to_thread(live_instance, root)
    job = instance / job_id
    attempt = current_attempt.get().name
    uid = uuid4().hex
    pending = job / "pending" / f"{uid}.json"
    result = job / "results" / pending.name
    start = time.monotonic()
    request = dict(request_id=uid, attempt_id=attempt, expires=time.time() + QUEUE_TIMEOUT, params=params)
    # Finish publication before withdrawing on cancellation, even during a slow write.
    publish = asyncio.create_task(asyncio.to_thread(_publish, job, request))
    next_check = start + HEARTBEAT
    queued = True
    try:
        await asyncio.shield(publish)
        while True:
            packet = await asyncio.to_thread(_result, result, attempt)
            if packet is not None:
                break
            now = time.monotonic()
            stop = None
            if now - start >= TOTAL_TIMEOUT:
                stop = "total timeout"
            elif now >= next_check:
                try:
                    if await asyncio.to_thread(live_instance, root, waiting=True) != instance:
                        stop = "worker changed"
                except RuntimeError:
                    stop = "worker offline"
                next_check = now + HEARTBEAT
            if stop or (queued and now - start >= QUEUE_TIMEOUT):
                if await asyncio.to_thread(_withdraw, pending):
                    raise RuntimeError(f"Azure request {uid} not sent: {stop or 'queue timeout'}")
                queued = False
                if stop:
                    packet = await asyncio.to_thread(_result, result, attempt)
                    if packet is None:
                        raise RuntimeError(f"Azure request {uid} uncertain: {stop}")
                    break
            await asyncio.sleep(0.02)
    except asyncio.CancelledError:
        try:
            await publish
            withdrawn = await asyncio.to_thread(_withdraw, pending)
            state = "not sent" if withdrawn else "uncertain, check results"
        except Exception:
            state = "uncertain"
        print(f"Cancelled Azure request {uid}: {state}", file=sys.stderr)
        raise
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Azure request {uid} uncertain: {type(exc).__name__}") from None

    elapsed = time.monotonic() - start
    if packet["status"] == "uncertain":
        raise RuntimeError(f"Azure request {uid} uncertain: {packet['error']}")
    if packet["status"] == "completed":
        timing = packet["timing"]
        timing["transport_seconds"] = max(0, elapsed - timing["queue_seconds"] - timing["api_seconds"])
    try:
        await asyncio.to_thread(result.unlink)
    except OSError:
        print(f"Azure result {uid} retained", file=sys.stderr)
    return packet
