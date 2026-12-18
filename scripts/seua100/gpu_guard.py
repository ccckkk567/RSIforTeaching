"""Linux-only supervision for one SEUA100 job. No CUDA or model imports."""
import ctypes
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from xml.etree import ElementTree

POLL = 2
LOW_MIB = 2048


def event(lease, kind, **fields):
    record = dict(time=time.time(), run=lease["run"], gpu=lease["gpu"],
                  job=lease["job"], event=kind, **fields)
    line = json.dumps(record, separators=(",", ":"))
    with open(lease["log"], "a", encoding="utf8") as log:
        log.write(line + "\n")
    print("RSI guard", line, flush=True)


def identity(pid):
    # comm may contain spaces and parentheses. Fields 4 and 22 are PPID and starttime.
    fields = Path(f"/proc/{pid}/stat").read_text(errors="replace").rsplit(")", 1)[1].split()
    return int(fields[1]), int(fields[19])


def belongs(pid, lease):
    """Check the live ancestry, including children adopted from another session."""
    while pid > 1:
        parent, birth = identity(pid)
        if pid == lease["pid"]:
            return birth == lease["birth"]
        if parent == pid:
            return False
        pid = parent
    return False


def reading(text, unit):
    match = re.fullmatch(r"(\d+) " + unit, text or "")
    if not match:
        raise ValueError("unavailable GPU reading")
    return int(match[1])


def display(p, pid):
    import pwd

    return (p.findtext("type") == "G" and p.findtext("process_name") == "/usr/lib/xorg/Xorg"
            and reading(p.findtext("used_memory"), "MiB") <= 4
            and Path(f"/proc/{pid}").stat().st_uid == pwd.getpwnam("gdm").pw_uid)


def snapshot(lease):
    data = subprocess.check_output(
        ["/usr/bin/nvidia-smi", "-q", "-x", "-i", lease["gpu"]], timeout=5)
    cards = ElementTree.fromstring(data).findall("gpu")
    if len(cards) != 1 or cards[0].findtext("uuid") != lease["uuid"]:
        raise ValueError("GPU identity changed")
    card = cards[0]
    procs = card.find("processes")
    if procs is None or (procs.text or "").strip():
        raise ValueError("process list unavailable")
    own, other = [], []
    for proc in procs:
        if proc.tag != "process_info":
            raise ValueError("unrecognized GPU process")
        pid = int(proc.findtext("pid", ""))
        if not display(proc, pid):
            (own if belongs(pid, lease) else other).append(pid)
    return dict(free_mib=reading(card.findtext("fb_memory_usage/free"), "MiB"),
                util=reading(card.findtext("utilization/gpu_util"), "%"),
                own=sorted(own), external=sorted(other))


PROBE_ERRORS = (OSError, KeyError, ValueError, subprocess.SubprocessError, ElementTree.ParseError)


def admit(lease, stage):
    """A foreign process vetoes startup. Allow a short drain for our last stage."""
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != lease["gpu"]
            or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
            or not belongs(os.getpid(), lease)):
        raise ValueError("wrong GPU, stale lease or detached supervisor")
    initial = stage == "launch"
    start = time.monotonic()
    idle_since = None
    while True:
        s = snapshot(lease)
        now = time.monotonic()
        if s["external"] or now - start > 40:
            raise ValueError(f"GPU unavailable at {stage}: {s}")
        if s["own"] or s["free_mib"] < 70000 or s["util"] > 5:
            if initial:
                raise ValueError(f"GPU no longer idle: {s}")
            idle_since = None
        elif idle_since is None:
            idle_since = now
        elif now - idle_since >= (10 if initial else 2):
            event(lease, "admitted", stage=stage, **s)
            return
        time.sleep(POLL)


def gate(lease, stage):
    try:
        admit(lease, stage)
    except PROBE_ERRORS as exc:
        event(lease, "blocked", stage=stage, reason=str(exc))
        raise SystemExit(75) from exc


def monitor(lease, previous):
    try:
        s = snapshot(lease)
    except PROBE_ERRORS as exc:
        if previous != "unknown":
            event(lease, "probe_error", reason=str(exc))
        return "unknown"
    current = (s["external"], s["free_mib"] < LOW_MIB)
    if current != previous:
        event(lease, "conflict" if current[0] else "low_memory" if current[1] else "clear", **s)
    return current


def signal_child(pid, sig):
    # waitid on a pidfd proves this exact process is our direct child. Never use
    # a GPU PID, user name, process name or process group as a cleanup target.
    try:
        fd = os.pidfd_open(pid)
        try:
            if os.waitid(os.P_PIDFD, fd, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
                signal.pidfd_send_signal(fd, sig)
        finally:
            os.close(fd)
    except (ProcessLookupError, ChildProcessError):
        pass


def cleanup(lease):
    """Only called after the controller exits. Reap adopted children, including Ray."""
    started = time.monotonic()
    sent = set()
    while True:
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            return True
        elapsed = time.monotonic() - started
        ids = Path("/proc/thread-self/children").read_text().split()
        if elapsed > 9:
            event(lease, "cleanup_incomplete", pids=ids)
            return False
        if elapsed >= 1:
            sig = signal.SIGTERM if elapsed < 6 else signal.SIGKILL
            for pid in map(int, ids):
                if (pid, sig) not in sent:
                    signal_child(pid, sig)
                    sent.add((pid, sig))
                    event(lease, "cleanup", pid=pid, signal=sig.name)
        time.sleep(0.1)


def supervise(site, command, run):
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch("[0-7]", gpu):
        raise ValueError("one physical GPU required")
    pid = os.getpid()
    lease = dict(pid=pid, birth=identity(pid)[1], gpu=gpu,
                 uuid=json.loads((site / "uuid.json").read_text())[gpu],
                 job=f"{time.time_ns()}-{pid}", run=run, log=str(site / "logs/guard.jsonl"))
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    gate(lease, "launch")
    # PR_SET_CHILD_SUBREAPER keeps detached descendants under this job's ownership.
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:
        raise RuntimeError("Cannot supervise detached workers")
    if not hasattr(os, "P_PIDFD") or not hasattr(signal, "pidfd_send_signal"):
        raise RuntimeError("pidfd support required")
    stop = []

    def request_stop(sig, frame):
        stop.append(sig)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, request_stop)
    if stop:
        return 128 + stop[0]
    child = subprocess.Popen(command, env={**os.environ, "RSI_GPU_LEASE": json.dumps(lease)})
    previous = None
    deadline = None
    try:
        while child.poll() is None:
            if stop:
                if deadline is None:
                    signal_child(child.pid, signal.SIGTERM)
                    deadline = time.monotonic() + 5
                elif time.monotonic() >= deadline:
                    signal_child(child.pid, signal.SIGKILL)
            else:
                previous = monitor(lease, previous)
            try:
                child.wait(timeout=0.2 if stop else POLL)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if child.poll() is None:
            signal_child(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                signal_child(child.pid, signal.SIGKILL)
                child.wait()
        clean = cleanup(lease)
    rc = child.returncode
    event(lease, "exit", code=rc, clean=clean)
    if stop:
        return 128 + stop[0]
    return (rc if rc >= 0 else 128 - rc) or (0 if clean else 75)


if __name__ == "__main__":
    if sys.argv[1:] not in (["inference"], ["training"]):
        raise SystemExit("Expected inference or training")
    gate(json.loads(os.environ["RSI_GPU_LEASE"]), sys.argv[1])
