"""Native WebShop text actions and concurrent sessions on one resident server."""
import asyncio
import json
import os
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from rsiforteaching.attempts import current_attempt


def action(text):
    match = re.fullmatch(r"(?:search|click)\[([^\[\]\r\n]+)\]", text.strip())
    if not match or not match[1].strip():
        raise ValueError("Expected one search[query] or click[label]")
    return match[0]


def action_kind(content):
    return action(content).partition("[")[0]


def native_action(answer):
    if not answer or answer.tool_calls:
        raise ValueError("Expected a text action")
    return action(answer.content)


async def restore(worker, task, history, prefix, config):
    """Reset the leased browser and verify every retained public boundary."""
    from rsiforteaching.data.records import Response
    from rsiforteaching.interaction.appworld_rollout import append_observation
    from rsiforteaching.student.harness import visible_output

    initial = await worker("start", task_id=task)
    if initial["initial_observation"] != history[1]["content"]:
        raise RuntimeError("Changed initial WebShop observation during replay")
    for i, step in enumerate(prefix):
        if step["step"] != i or not step["executed"] or step["completed"]:
            raise ValueError("Cannot replay an incomplete or terminal prefix")
        answer = Response(content=step["content"])
        result = await worker("step", action=native_action(answer))
        output = visible_output(result["observation"], config["interaction"]["tool_output_chars"],
                                original_chars=result.get("original_chars"))
        if result["completed"] is not False or output != step["observation"]:
            raise RuntimeError(f"WebShop replay diverged at decision {i}")
        append_observation(history, answer, output)


def product_ids(texts):
    pattern = re.compile(r"\b(?=[A-Z0-9]{10}\b)(?=[A-Z0-9]*\d)[A-Z0-9]{10}\b", re.I)
    return {item for text in texts for item in pattern.findall(text)}


@asynccontextmanager
async def worker(config):
    bench = config["benchmark"]
    script = Path(config["project"]) / "scripts/webshop/v4_environment.py"
    # Keep solver/teacher credentials outside the native environment.
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH", "JAVA_HOME",
                                     "PYTHONPATH", "TMPDIR", "CLASSPATH") if k in os.environ}
    with (current_attempt.get() / "webshop.log").open("ab") as log:
        proc = await asyncio.create_subprocess_exec(
            os.environ.get("WEBSHOP_PYTHON", sys.executable), "-u", str(script),
            str(bench["world_seed"]), bench["observation_mode"], env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log, limit=1024*1024)

        async def request(op, **kwargs):
            proc.stdin.write((json.dumps(dict(op=op, **kwargs)) + "\n").encode())
            try:
                await proc.stdin.drain()
                line = await proc.stdout.readline()
            except asyncio.CancelledError:
                # An unread reply must never be delivered to another browser.
                proc.stdin.close()
                raise
            if not line:
                raise RuntimeError(f"WebShop worker exited during {op}, see {log.name}")
            return json.loads(line)

        try:
            yield request
        finally:
            proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), 10)
            except TimeoutError:
                proc.kill()
                await proc.wait()


def pool(size, stack):
    """Lease a browser per rollout. Only native request/reply pairs serialize."""
    slots = asyncio.Queue()
    for i in range(size):
        slots.put_nowait(i)
    rpc = asyncio.Lock()
    channel = None

    @asynccontextmanager
    async def session(config, directory):
        slot = await slots.get()

        async def request(op, **kwargs):
            nonlocal channel
            async with rpc:
                if channel is None:
                    channel = await stack.enter_async_context(worker(config))
                return await channel(op, slot=slot, **kwargs)

        try:
            yield request
        finally:
            slots.put_nowait(slot)

    return session
