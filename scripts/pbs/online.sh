#!/bin/bash -l
set -eo pipefail
umask 077
unset RSI_GADI_AZURE_DIR AZURE_OPENAI_API_KEY OPENAI_API_KEY
if [[ -z ${PBS_JOBID:-} ]]; then
    source "$(dirname "$0")/runtime.sh"
    if [[ $# -lt 3 || $# -gt 4 || ! $1 =~ ^(0\.8B|4B)$ || ! $2 =~ ^(base|static_teaching|ours)$ ||
          ( $# == 4 && ( $2 == base || ! $4 =~ ^[1-9]$ ) ) ||
          ! $3 =~ ^[0-9]{2}:[0-5][0-9]:[0-5][0-9]$ || $3 == 00:00:00 ]]; then
        echo "Usage: bash online.sh 0.8B|4B base|static_teaching|ours HH:MM:SS [round]" >&2
        exit 2
    fi
    size=${1%B}
    name="${2%%_*}${size/./}"
    cd "$WORK/logs"
    export TMPDIR="$WORK/tmp"
    round=${4:-1}
    mem=90GB
    if (( round > 1 )); then
        [[ $1 != 4B ]] || mem=120GB
        cmp "$REPO/scripts/pbs/online.sh" "$WORK/scripts/online.sh"
        exec 8>"$name-submit.lock"
        flock -n 8 || exit 1
        queue=$(qstat -u "$USER")
        if grep -Eq "[[:space:]]${name}(r[1-9])?[[:space:]]" <<< "$queue"; then
            echo "Existing $name job. Check qstat and jobs.log." >&2
            exit 1
        fi
        name+=r$round
        (
            cd "$REPO"
            module load "$PYTHON_MODULE"
            PYTHONPATH=src "$CONTROL/bin/python" -B - "$1" "$2" "$round" "$WORK" <<'PY'
import sys
from pathlib import Path
from rsiforteaching.config import load_config, run_dir
from rsiforteaching.integrations.gadi_azure import live_instance
from rsiforteaching.state import read
from rsiforteaching.teacher.appworld_v2 import frozen

size, method, target, work = sys.argv[1:]
n = int(target)
cfg = load_config("configs/experiments/appworld-v2.yaml", method,
                  "configs/local/appworld.yaml", student="qwen3.5-" + size, seed=42)
root = run_dir(cfg)
state = read(root / "state.json")
if state["round"] != n:
    raise SystemExit(f"Expected R{n}, found R{state['round']} {state['stage']}")
if state["stage"] == "teaching":
    previous = read(root / f"checkpoints/round_{n-1:03d}/checkpoint.json")
    if state["student"] != previous["inference_model_path"] or not Path(state["student"]).is_dir():
        raise SystemExit("Check previous student checkpoint before submitting")
    print("Teacher version", frozen(root, method, n)["version"])
print(root, n, state["stage"], live_instance(Path(work) / "azure_bridge").name)
PY
        )
    fi
    id=$(qsub -P "$ACCOUNT" -q gpuhopper -N "$name" -j oe -S /bin/bash \
        -l "ncpus=12,ngpus=1,mem=$mem,jobfs=100GB,walltime=$3,storage=$STORAGE" \
        -v "WORK=$WORK,SIZE=$1,METHOD=$2,ONLINE_ROUND=$round" "$WORK/scripts/online.sh")
    echo "$2 $1 seed-42 $id $name $3" | tee -a jobs.log
    exit 0
fi
source "${WORK:?}/scripts/runtime.sh"
cd "$REPO"
exec 9>"$WORK/logs/qwen3.5-${SIZE:?}-${METHOD:?}-seed-42.lock"
flock -n 9 || exit 1
unset PYTHONHOME VIRTUAL_ENV PYTHONPATH
module purge
module load "$PYTHON_MODULE" "${GPU_MODULES[@]}"
export PYTHONPATH="$REPO/src" HF_HUB_OFFLINE=1
export TMPDIR="${PBS_JOBFS:?}" RAY_TMPDIR="$PBS_JOBFS/r"
py="$CONTROL/bin/python"
RSI_STUDENT_API_URL=$("$py" -c 'import socket
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    print(f"http://127.0.0.1:{s.getsockname()[1]}/v1")')
RSI_STUDENT_API_KEY=$("$py" -c 'import secrets; print(secrets.token_hex(32))')
export RSI_STUDENT_API_URL RSI_STUDENT_API_KEY
cli=("$py" -u -m rsiforteaching.cli)
args=(--config configs/experiments/appworld-v2.yaml --local configs/local/appworld.yaml
      --student "qwen3.5-$SIZE" --seed 42)
if [[ $METHOD == base ]]; then
    exec "${cli[@]}" run "${args[@]}" --method base --resume-if-exists
fi
base=$("${cli[@]}" path "${args[@]}" --method base)
export RSI_GADI_AZURE_DIR="$WORK/azure_bridge"
"$py" -c 'import sys
from rsiforteaching.integrations.gadi_azure import live_instance
print("Azure worker", live_instance(sys.argv[1]).name)' "$RSI_GADI_AZURE_DIR"
exec "${cli[@]}" run "${args[@]}" --method "$METHOD" \
    --shared-r0 "$base" --resume-if-exists --through-round "${ONLINE_ROUND:-1}"
