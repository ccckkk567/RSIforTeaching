import asyncio
import os
import signal
from pathlib import Path
from urllib.parse import urlsplit

from rsiforteaching.attempts import current_attempt
from rsiforteaching.config import required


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
        endpoint = urlsplit(student["api_url"])
        args = ["bash", str(Path(self.config["project"]) / "scripts/inference/serve.sh"),
                required(settings, "python"), "--model-path", checkpoint, "--served-model-name", student["served_name"],
                "--host", endpoint.hostname, "--port", str(endpoint.port), "--tp-size", str(required(settings, "tp")),
                "--context-length", str(student["context_length"]), *map(str, settings.get("extra_args", []))]
        self.proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT, start_new_session=True, limit=1024 * 1024)
        ready = asyncio.get_running_loop().create_future()
        log_path = current_attempt.get() / "inference.log"
        print(f"Starting student inference: {log_path}", flush=True)
        async def consume():
            try:
                with log_path.open("ab") as log:
                    async for line in self.proc.stdout:
                        log.write(line)
                        log.flush()
                        if b"The server is fired up and ready to roll!" in line and not ready.done():
                            ready.set_result(True)
            finally:
                if not ready.done():
                    ready.set_exception(RuntimeError(f"SGLang exited before readiness. See {log_path}"))
        self.reader = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(ready, settings["startup_timeout"])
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
