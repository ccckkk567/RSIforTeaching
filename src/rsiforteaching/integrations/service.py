import asyncio
import os
import signal
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from rsiforteaching.attempts import current_attempt
from rsiforteaching.config import required, student_environment
from rsiforteaching.integrations.inference import student_connection


class StudentService:
    """Own precisely the SGLang process group created by this workflow."""
    def __init__(self, root, config):
        self.root, self.config = root, config
        self.proc = self.reader = self.active = None

    async def activate(self, checkpoint):
        if self.active == checkpoint and self.proc and self.proc.returncode is None:
            return
        await self.stop()
        settings, student = self.config["inference"], self.config["student"]
        url, key = student_connection(student)
        endpoint = urlsplit(url)
        readiness = settings.get("readiness", "log")
        if readiness not in ("log", "log-and-http"):
            raise ValueError("Unsupported inference.readiness")
        extra = list(map(str, settings.get("extra_args", [])))
        if "bind_host" in settings or "api_url_env" in student or key or readiness == "log-and-http":
            controlled = {"--host", "--port", "--api-key", "--model-path", "--model", "--served-model-name",
                          "--tp-size", "--tensor-parallel-size", "--tp", "--context-length"}
            if any(arg.partition("=")[0] in controlled for arg in extra):
                raise ValueError("inference.extra_args duplicates a managed SGLang option")
        deadline = asyncio.get_running_loop().time() + settings["startup_timeout"]
        args = ["bash", str(Path(self.config["project"]) / "scripts/inference/serve.sh"),
                required(settings, "python"), "--model-path", checkpoint, "--served-model-name", student["served_name"],
                "--host", settings.get("bind_host", endpoint.hostname), "--port", str(endpoint.port),
                "--tp-size", str(required(settings, "tp")), "--context-length", str(student["context_length"]), *extra]
        if key:
            args.extend(["--api-key", key])
        async with asyncio.timeout_at(deadline):
            self.proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE,
                        env=student_environment(self.config),
                        stderr=asyncio.subprocess.STDOUT, start_new_session=True, limit=1024 * 1024)
        ready = asyncio.get_running_loop().create_future()
        log_path = current_attempt.get() / "inference.log"
        print(f"Starting student inference: {log_path}", flush=True)
        async def consume():
            try:
                with log_path.open("ab") as log:
                    async for line in self.proc.stdout:
                        log.write(line.replace(key.encode(), b"[REDACTED]") if key else line)
                        log.flush()
                        if b"The server is fired up and ready to roll!" in line and not ready.done():
                            ready.set_result(True)
            finally:
                if not ready.done():
                    ready.set_exception(RuntimeError(f"SGLang exited before readiness. See {log_path}"))
        self.reader = asyncio.create_task(consume())
        try:
            async with asyncio.timeout_at(deadline):
                await ready
                if readiness == "log-and-http" and self.proc.returncode is None:
                    headers = {"Authorization": f"Bearer {key}"} if key else {}
                    async with httpx.AsyncClient(timeout=None, headers=headers, trust_env=False) as http:
                        reply = await http.get(url + "/models")
                        reply.raise_for_status()
                        result = reply.json()
                    models = result.get("data") if isinstance(result, dict) else None
                    if not isinstance(models, list) or not any(
                        isinstance(model, dict) and model.get("id") == student["served_name"] for model in models
                    ):
                        raise RuntimeError("SGLang /models did not return the configured served model")
                if self.proc.returncode is not None:
                    raise RuntimeError(f"SGLang exited {self.proc.returncode}")
            self.active = checkpoint
        except BaseException:
            await self.stop()
            raise

    async def stop(self):
        if self.proc is None:
            return
        if self.proc.returncode is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                await asyncio.wait_for(self.proc.wait(), 30)
            except TimeoutError:
                os.killpg(self.proc.pid, signal.SIGKILL)
                await self.proc.wait()
            except ProcessLookupError:
                await self.proc.wait()
        await self.reader
        self.proc = self.reader = self.active = None
