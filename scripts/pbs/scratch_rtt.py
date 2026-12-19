"""Measure two concurrent scratch round trips between a PBS job and a session."""

import math
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def send(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def receive(path, timeout, interval=0.02):
    deadline = time.monotonic() + timeout
    while True:
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise TimeoutError(path)
            time.sleep(interval)
        else:
            path.unlink()
            return data


def exchange(root, lane, server, count):
    request, reply = (root / f"{kind}-{lane}" for kind in ("in", "out"))
    samples = []
    for size in (16, 512):
        for seq in range(count):
            tag = f"{lane}/{size}/{seq}:".encode()
            payload = tag.ljust(size * 1024, b"x")
            response = tag.ljust(size * 128, b"y")
            if server:
                if receive(request, 15) != payload:
                    raise ValueError(f"Incorrect request {tag}")
                send(reply, response)
            else:
                start = time.monotonic()
                send(request, payload)
                if receive(reply, 10) != response:
                    raise ValueError(f"Incorrect reply {tag}")
                elapsed = (time.monotonic() - start) * 1000
                samples.append((size, lane, seq, elapsed))
                time.sleep(0.2)
    return samples


def run(root, server, count=150):
    host = socket.gethostname().encode()
    if server:
        print("Waiting for PBS job", root, flush=True)
        peer = receive(root / "hello", 3600, 1)
        send(root / "ready", host)
    else:
        send(root / "hello", host)
        peer = receive(root / "ready", 30)
    print("Local", host.decode(), "peer", peer.decode(), flush=True)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(exchange, root, lane, server, count) for lane in range(2)]
        rows = [row for job in jobs for row in job.result()]
    if not server:
        with (root / "samples.csv").open("x") as f:
            print("request_KiB,lane,sequence,rtt_ms", file=f)
            for row in rows:
                print(*row, sep=",", file=f)
        lines = []
        for size in (16, 512):
            times = sorted(t for s, _, _, t in rows if s == size)
            stats = " ".join(f"p{p}={times[math.ceil(len(times)*p/100)-1]:.2f}"
                             for p in (50, 95, 99, 100))
            lines.append(f"{size} KiB -> {size//8} KiB: n={len(times)} {stats} ms")
        send(root / "summary", "\n".join(lines).encode())
        print(*lines, sep="\n")
    else:
        print(receive(root / "summary", 15).decode())


if __name__ == "__main__":
    role, directory = sys.argv[1:]
    if role not in ("server", "client") or (role == "client") != bool(os.getenv("PBS_JOBID")):
        raise SystemExit("Run server in a persistent session and client in PBS")
    run(Path(directory), role == "server")
