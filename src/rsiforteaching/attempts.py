"""Per-launch logs, separate from the experiment's continuous research artifacts."""
import os
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

import yaml

from rsiforteaching.state import read, write


current_attempt = ContextVar("current_attempt")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def attempt(root, config, kind="workflow"):
    parent = root / "logs/attempts"
    parent.mkdir(parents=True, exist_ok=True)
    launcher = os.getenv("RSI_ATTEMPT")
    if launcher and kind == "workflow":
        directory = Path(launcher).resolve(strict=True)
        if directory.parent != parent.resolve():
            raise ValueError(f"Launcher attempt outside {parent}: {directory}")
    else:
        directory = Path(mkdtemp(prefix=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-"), dir=parent))
    state = read(root / "state.json")
    job = os.getenv("SLURM_JOB_ID")
    record = {"id": directory.name, "kind": kind, "job_id": job, "started_at": utc_now(),
              "start_round": state["round"], "start_stage": state["stage"], "status": "running"}
    if launcher and kind != "workflow":
        record["launcher_attempt"] = launcher
    if launcher and os.getenv("RSI_CODE_REVISION"):
        record["code_revision"] = os.environ["RSI_CODE_REVISION"]
    if launcher and job and os.getenv("RSI_DATA"):
        record["slurm_log"] = str(Path(os.environ["RSI_DATA"]) / "logs/helios" / f"{job}.out")
    (directory / "effective_config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    write(directory / "attempt.json", record)
    print(f"Attempt {directory} | round {state['round']} | {state['stage']}", file=sys.stderr, flush=True)
    token = current_attempt.set(directory)
    try:
        yield directory
    except BaseException as error:
        record.update(status="failed", error=type(error).__name__)
        raise
    else:
        record["status"] = "completed"
    finally:
        current_attempt.reset(token)
        end = read(root / "state.json")
        record.update(ended_at=utc_now(), end_round=end["round"], end_stage=end["stage"])
        write(directory / "attempt.json", record)
