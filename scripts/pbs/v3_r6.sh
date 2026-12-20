#!/usr/bin/env bash
# Separate initial and Static launches through R6.
set -eo pipefail
umask 077
[[ -z ${PBS_JOBID:-} && ( ${1:-} == submit && $# == 1 || ${1:-} == static && $# == 3 ) ]] || {
    echo 'Usage: bash scripts/pbs/v3_r6.sh submit | static OURS08_R3 OURS4_R3' >&2
    exit 2
}
source /scratch/wd09/sy3812/accept/scripts/runtime.sh
cd "$REPO"
module load "$PYTHON_MODULE"
export PYTHONPATH="$REPO/src" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$WORK/tmp"
exec 8>"$WORK/logs/v3-r6-$1.lock"
flock -n 8 || exit 1
queue=$(qstat -u "$USER")
echo "$queue"
if [[ $1 == submit ]] && awk '$4 ~ /^(rsi-?|v3)(c[1-6]|b(08|4)|[oes](08|4)[rt][36])$/ {found=1} END {exit !found}' <<< "$queue"; then
    echo "Existing RSI jobs. Inspect qstat and jobs.log before resubmitting." >&2
    exit 1
fi
if [[ $1 == submit ]]; then
    install -m 700 scripts/pbs/v3.sh "$WORK/scripts/v3.sh"
elif awk '$4 ~ /^rsi-s(08|4)[rt][36]$/ {found=1} END {exit !found}' <<< "$queue"; then
    echo "Existing Static jobs. Inspect qstat and jobs.log before resubmitting." >&2
    exit 1
fi
"$CONTROL/bin/python" -u - "$@" <<'PY'
import os
import subprocess
import sys
from pathlib import Path

from rsiforteaching.config import load_config, run_dir
from rsiforteaching.data.expert import expert_data, expert_root
from rsiforteaching.integrations.gadi_azure import live_instance
from rsiforteaching.state import read

work = Path(os.environ["WORK"])
logs = work / "logs"
payload = work / "scripts/v3.sh"
bridge = work / "azure_bridge"
print("Worker", live_instance(bridge).name)
beat = read(bridge / "worker.json")
if (beat.get("concurrency"), beat.get("per_job")) != (8, 4):
    print("Worker limits unknown or different from 8/4. Azure stages may take longer.")

def cfg(size, method):
    return load_config("configs/experiments/appworld-v3.yaml", method, "configs/local/appworld.yaml",
                       student="qwen3.5-" + size, seed=42)

# Walltimes are HH:MM per three-round block, except Base and individual Test Normal jobs.
sizes = {
    "0.8B": ("08", 90, dict(ours="03:00", expert_sft="01:35", static_teaching="02:15")),
    "4B":   ("4", 120, dict(ours="03:30", expert_sft="01:50", static_teaching="02:40")),
}

def submit(name, wall, variables, *, mem=None, deps=()):
    name = "rsi-" + name
    queue = "gpuhopper" if mem else "normal"
    resources = (f"ncpus=12,ngpus=1,mem={mem}GB,jobfs=100GB" if mem
                 else "ncpus=4,mem=16GB,jobfs=10GB")
    args = ["qsub", "-P", os.environ["ACCOUNT"], "-q", queue, "-N", name, "-j", "oe", "-S", "/bin/bash",
            "-l", f"{resources},walltime={wall}:00,storage={os.environ['STORAGE']}",
            "-v", f"WORK={work},{variables}"]
    parents = ":".join(x for x in deps if x)
    if parents:
        args.extend(["-W", "depend=afterok:" + parents])
    job = subprocess.check_output([*args, str(payload)], cwd=logs, text=True).strip()
    if not job:
        raise SystemExit(f"No PBS ID for {name}. Check qstat.")
    line = f"{name} {job} {wall} afterok={parents or '-'}"
    print(line)
    with (logs / "jobs.log").open("a") as stream:
        print(line, file=stream)
    return job

def train_and_test(method, code, first_parents, collection=None):
    for size, (tag, mem, walls) in sizes.items():
        previous = first_parents[size]
        for end in (3, 6):
            parents = [previous]
            if collection:
                parents.extend(collection.get(i) for i in range(end-2, end+1))
            common = f"SIZE={size},METHOD={method},ROUND={end}"
            previous = submit(f"{code}{tag}r{end}", walls[method], f"V3_ACTION=run,{common}", mem=mem, deps=parents)
            submit(f"{code}{tag}t{end}", "00:40",
                   f"V3_ACTION=evaluate,{common},SPLIT=test,INFERENCE_SEED=42",
                   mem=90, deps=[previous])

if sys.argv[1] == "static":
    payload = Path("scripts/pbs/v3.sh").resolve()
    parents = {}
    for size, job in zip(sizes, sys.argv[2:], strict=True):
        root = run_dir(cfg(size, "static_teaching"))
        if root.exists() and any(root.iterdir()):
            raise SystemExit(f"Existing Static Run at {root}. Inspect before submitting.")
        number = job.removesuffix(".gadi-pbs")
        if not number.isdecimal():
            raise SystemExit(f"Invalid Ours job ID: {job}")
        info = subprocess.check_output(["qstat", "-xf", number], text=True)
        fields = dict(line.split(" = ", 1) for line in map(str.strip, info.splitlines()) if " = " in line)
        if (fields.get("Job_Name") != f"rsi-o{sizes[size][0]}r3"
                or fields.get("Job_Owner", "").split("@")[0] != os.environ["USER"]):
            raise SystemExit(f"Check Ours R1-R3 parent {job} for {size}")
        if fields["job_state"] in ("H", "Q", "R"):
            parents[size] = number + ".gadi-pbs"
        elif fields["job_state"] == "F" and fields.get("Exit_status") == "0":
            parents[size] = None
        else:
            raise SystemExit(f"Ours job {job} is not active or successful. Check qstat -xf {job}")
    train_and_test("static_teaching", "s", parents)
    sys.exit(0)

bases = {}
for size in sizes:
    base = run_dir(cfg(size, "base"))
    if (base / "state.json").exists():
        bases[size] = read(base / "state.json")["stage"] == "done"
    for method in ("ours", "expert_sft"):
        root = run_dir(cfg(size, method))
        if (root / "state.json").exists():
            raise SystemExit(f"Initial launch only. Inspect existing Run {root}")

expert = cfg("4B", "expert_sft")
source = expert_root(expert)
expert["training"]["expert_root"] = str(source)
pending = []
for n in range(1, 7):
    folder = source / f"round_{n:03}"
    if (folder / "collection.json").is_file():
        expert_data(expert, n)
    else:
        if len(read(folder / "reuse.json")["results"]) != 24:
            raise SystemExit(f"Check Expert reuse in {folder}")
        pending.append(n)

collection = {n: submit(f"c{n}", "00:20", f"V3_ACTION=collect,ROUND={n}") for n in pending}
base_ids = {}
for size, (tag, _, _) in sizes.items():
    base_ids[size] = None if bases.get(size) else submit(
        f"b{tag}", "01:00", f"V3_ACTION=run,SIZE={size},METHOD=base", mem=90)

train_and_test("ours", "o", base_ids)
train_and_test("expert_sft", "e", base_ids, collection)
PY
qstat -u "$USER"
