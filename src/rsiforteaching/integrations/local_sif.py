"""Run pinned Harbor Singularity trials against existing Helios task images."""
import os
import re
from pathlib import Path

from harbor.environments.singularity.singularity import SingularityEnvironment, SingularityOptions


def resolve_sif(environment_dir: Path, sif_root: Path, docker_image: str | None) -> Path:
    """Match the on-disk task layout, including task directories reached via symlinks."""
    if not sif_root.is_absolute():
        raise ValueError(f"sif_root must be an absolute directory: {sif_root}")
    task = environment_dir.parent
    dataset = task.parent.name
    if environment_dir.name != "environment" or not task.name or task.name in (".", ".."):
        raise ValueError(f"Expected <dataset>/<task>/environment, got {environment_dir}")
    if dataset in ("swegym", "swebench-verified", "termigen"):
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

    @property
    def _docker_image(self) -> str:
        return str(resolve_sif(self.environment_dir, self.options.sif_root, self.task_env_config.docker_image))
