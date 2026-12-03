"""Run pinned Harbor Singularity trials against local task images."""
import asyncio
import os
import re
import shlex
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from harbor.environments.base import ExecResult
from harbor.environments.singularity.singularity import (
    MemoryLimitExceededError, SingularityEnvironment, SingularityOptions,
)


def resolve_sif(environment_dir: Path, sif_root: Path, docker_image: str | None) -> Path:
    """Match the on-disk task layout, including task directories reached via symlinks."""
    if not sif_root.is_absolute():
        raise ValueError(f"sif_root must be an absolute directory: {sif_root}")
    task = environment_dir.parent
    dataset = task.parent.name
    if environment_dir.name != "environment" or not task.name or task.name in (".", ".."):
        raise ValueError(f"Expected <dataset>/<task>/environment, got {environment_dir}")
    if dataset in ("swegym", "swebench-verified", "endless-terminals"):
        path = sif_root / dataset / (task.name + ".sif")
    elif dataset == "terminal-bench-2.1":
        # Existing builder convention supports names (with optional repository and tag).
        if not docker_image or not re.fullmatch(
            r"[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*)*(?::[a-zA-Z0-9_][a-zA-Z0-9._-]*)?",
            docker_image,
        ):
            raise ValueError(f"Unsupported docker_image for {dataset}/{task.name}: {docker_image!r}")
        image = docker_image if ":" in docker_image else docker_image + ":latest"
        path = sif_root / (image.replace("/", "_").replace(":", "_") + ".sif")
    else:
        raise ValueError(f"Unknown SIF dataset for {environment_dir}")
    target = path.resolve()
    if (target.suffix != ".sif" or path.name.endswith(".tmp.sif") or target.name.endswith(".tmp.sif")
            or not path.is_file() or not os.access(path, os.R_OK) or path.stat().st_size == 0):
        raise FileNotFoundError(f"Missing, unreadable, empty or temporary SIF for {dataset}/{task.name}: {path}")
    return path


class LocalSIFOptions(SingularityOptions):
    sif_root: Path


class LocalSIFEnvironment(SingularityEnvironment):
    options_model = LocalSIFOptions
    options: LocalSIFOptions
    _sandbox: TemporaryDirectory | None = None

    @property
    def _docker_image(self) -> str:
        return str(resolve_sif(self.environment_dir, self.options.sif_root, self.task_env_config.docker_image))

    async def start(self, force_build: bool) -> None:
        try:
            await super().start(force_build)
        except BaseException as error:
            try:
                await self.stop(delete=True)
            except Exception as cleanup_error:
                error.add_note(f"Sandbox cleanup failed: {cleanup_error!r}")
            raise

    async def _start_server(self) -> None:
        source = self._sif_path
        self._sandbox = TemporaryDirectory(prefix="trial-", dir=os.environ["RSI_SANDBOX_ROOT"])
        rootfs = Path(self._sandbox.name) / "rootfs"
        build = await asyncio.create_subprocess_exec(
            "apptainer", "build", "--sandbox", rootfs, source, stderr=asyncio.subprocess.PIPE
        )
        try:
            _, stderr = await build.communicate()
        except asyncio.CancelledError:
            if build.returncode is None:
                build.terminate()
            await build.communicate()
            raise
        if build.returncode:
            raise RuntimeError(f"Building sandbox from {source} failed: {stderr.decode(errors='replace').strip()}")

        targets = [("/staging", True), (self._workdir, True), ("/root", True), ("/opt/rsi-harbor-wheelhouse", True)]
        resolver = Path("/etc/resolv.conf")
        copy_resolver = self._network_is_public and resolver.is_file()
        if copy_resolver:
            targets.append(("/etc", True))
        for mount in self._host_mounts:
            if mount.get("type") == "bind":
                targets.append((mount["target"], Path(mount["source"]).is_dir()))
        for name, is_dir in targets:
            target = (rootfs / str(name).lstrip("/")).resolve()
            if not target.is_relative_to(rootfs):
                raise ValueError(f"Sandbox target escapes rootfs: {name}")
            if is_dir:
                target.mkdir(parents=True, exist_ok=True)
            elif not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()

        if copy_resolver:
            # An image may link resolv.conf to an absolute path under /run.
            destination = rootfs / "etc/resolv.conf"
            destination.unlink(missing_ok=True)
            shutil.copy(resolver, destination)

        self._sif_path = rootfs
        try:
            await super()._start_server()
        finally:
            self._sif_path = source

    async def stop(self, delete: bool) -> None:
        await super().stop(delete)
        if self._sandbox is not None:
            await asyncio.to_thread(self._sandbox.cleanup)
            self._sandbox = None

    # Adapted from Harbor cf4bd004, Copyright 2025 NVIDIA Corporation & Affiliates (Apache-2.0).
    async def exec(self, command: str, cwd: str | None = None, env: dict[str, str] | None = None,
                   timeout_sec: int | None = None, user: str | int | None = None) -> ExecResult:
        if timeout_sec is not None:
            return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)
        if not self._http_client or not self._server_port:
            raise RuntimeError("Singularity environment not started")
        if self._memory_limit_exceeded:
            raise MemoryLimitExceededError(self._memory_limit_exceeded)

        user = self._resolve_user(user)
        if user is not None:
            user_arg = f"$(getent passwd {user} | cut -d: -f1)" if isinstance(user, int) else shlex.quote(user)
            command = f"su {user_arg} -s /bin/bash -c {shlex.quote(command)}"
        try:
            response = await self._http_client.post(
                f"http://localhost:{self._server_port}/exec",
                json={"command": command, "cwd": cwd, "env": self._merge_env(env), "timeout_sec": None},
                timeout=httpx.Timeout(600.0, read=None),
            )
            response.raise_for_status()
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError):
            if self._memory_limit_exceeded:
                raise MemoryLimitExceededError(self._memory_limit_exceeded)
            raise
        result = response.json()
        reply = ExecResult(stdout=result.get("stdout"), stderr=result.get("stderr"),
                           return_code=result.get("return_code", 1))
        if reply.return_code:
            self.logger.debug(f"Command exited with rc={reply.return_code}: {reply.stderr or reply.stdout or '<no output>'}")
        return reply
