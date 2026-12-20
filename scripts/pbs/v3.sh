#!/bin/bash -l
# PBS payload only. Without PBS, the only default action is a read-only check.
set -eo pipefail
umask 077
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV RSI_GADI_AZURE_DIR AZURE_OPENAI_API_KEY OPENAI_API_KEY
source "${WORK:?}/scripts/runtime.sh"
cd "$REPO"
module purge
module load "$PYTHON_MODULE"
export PYTHONPATH="$REPO/src" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
py="$CONTROL/bin/python"
local_cfg=configs/local/appworld.yaml
if [[ -z ${PBS_JOBID:-} ]]; then
    case ${1:-check} in
        check)
            "$py" scripts/appworld/prepare_v3.py --local "$local_cfg"
            exec "$py" - "$WORK/azure_bridge" <<'PY'
from pathlib import Path
import sys
from rsiforteaching.integrations.gadi_azure import live_instance
from rsiforteaching.state import read

root = Path(sys.argv[1])
try:
    print("Worker", live_instance(root).name)
except RuntimeError as error:
    print(error)
else:
    beat = read(root / "worker.json")
    print("Worker global / per-job", beat.get("concurrency", "?"), beat.get("per_job", "?"))
PY
            ;;
        worker)
            [[ $(hostname -f) == *.ps.gadi.nci.org.au ]] || exit 2
            source "$WORK/dep-prep-credentials.env"
            unset TINKER_API_KEY HF_TOKEN
            : "${AZURE_OPENAI_API_KEY:?}"
            export AZURE_OPENAI_API_KEY
            exec "$py" -u scripts/pbs/azure_worker.py --root "$WORK/azure_bridge" \
                --config configs/experiments/appworld-v3.yaml --concurrency 8 --per-job 4
            ;;
        *) echo "Usage: bash scripts/pbs/v3.sh [check|worker]" >&2; exit 2 ;;
    esac
fi

cli=("$py" -u -m rsiforteaching.cli)
cfg=(--config configs/experiments/appworld-v3.yaml --local "$local_cfg" --seed 42)
export TMPDIR="${PBS_JOBFS:?}"
use_worker() {
    export RSI_GADI_AZURE_DIR="$WORK/azure_bridge"
    "$py" -c 'import os
from rsiforteaching.integrations.gadi_azure import live_instance
from rsiforteaching.state import read
root = live_instance(os.environ["RSI_GADI_AZURE_DIR"])
beat = read(root.parent / "worker.json")
if (beat.get("concurrency"), beat.get("per_job")) != (8, 4):
    print("Worker limits differ from V3 or are unknown. Actual concurrency may be lower.")
print("Azure worker", root.name)'
}

if [[ ${V3_ACTION:?} == collect ]]; then
    [[ ${ROUND:?} =~ ^[1-9]$ ]] || exit 2
    exec 9>"$WORK/logs/v3-expert-collection-42-R$ROUND.lock"
    flock -n 9 || exit 1
    module load apptainer
    cfg+=(--student qwen3.5-4B --method expert_sft)
    root=$("${cli[@]}" expert-path "${cfg[@]}")
    if [[ -s $root/round_00$ROUND/collection.json ]]; then
        echo "Collection R$ROUND already finished"
        exit 0
    fi
    use_worker
    exec "${cli[@]}" collect-expert "${cfg[@]}" --round "$ROUND"
fi

[[ $V3_ACTION =~ ^(run|evaluate|final_test)$ && ${SIZE:?} =~ ^(0\.8B|4B)$ &&
   ${METHOD:?} =~ ^(base|expert_sft|static_teaching|ours)$ ]] || exit 2
module load "${GPU_MODULES[@]}"
export RAY_TMPDIR="$PBS_JOBFS/r"
lock="$WORK/logs/v3-$SIZE-$METHOD-42"
if [[ $V3_ACTION == evaluate ]]; then
    [[ ${SPLIT:?} =~ ^(test|test_challenge)$ && ${INFERENCE_SEED:?} =~ ^[0-9]+$ ]] || exit 2
    if [[ $METHOD == base ]]; then
        n=${ROUND:-0}
        [[ $n == 0 ]] || exit 2
    else
        n=${ROUND:-9}
        [[ $n =~ ^[1-9]$ ]] || exit 2
    fi
    lock+="-eval-r$n-$SPLIT-$INFERENCE_SEED"
fi
exec 9>"$lock.lock"
flock -n 9 || exit 1
cfg+=(--student "qwen3.5-$SIZE")
export RSI_STUDENT_API_URL RSI_STUDENT_API_KEY
RSI_STUDENT_API_URL=$("$py" -c 'import socket
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    print(f"http://127.0.0.1:{s.getsockname()[1]}/v1")')
RSI_STUDENT_API_KEY=$("$py" -c 'import secrets; print(secrets.token_hex(32))')
if [[ $V3_ACTION == evaluate ]]; then
    root=$("${cli[@]}" path "${cfg[@]}" --method "$METHOD")
    args=(evaluate --source-run "$root" --source-round "$n" --split "$SPLIT"
          --eval-concurrency 16 --inference-seed "$INFERENCE_SEED")
    if [[ -n ${RESUME_DIR:-} ]]; then args+=(--resume-dir "$RESUME_DIR"); fi
else
    args=(run "${cfg[@]}" --method "$METHOD")
    if [[ $V3_ACTION == final_test ]]; then
        [[ $METHOD != base && ${ROUND:?} == 9 ]] || exit 2
        args+=(--resume --final-test-only)
    else
        args+=(--resume-if-exists)
        if [[ ${PAUSE_BEFORE_TEST:-0} == 1 ]]; then args+=(--pause-before-test); fi
    fi
    if [[ $METHOD != base ]]; then
        [[ ${ROUND:?} =~ ^[1-9]$ ]] || exit 2
        base=$("${cli[@]}" path "${cfg[@]}" --method base)
        args+=(--shared-r0 "$base" --through-round "$ROUND")
        if [[ $METHOD == expert_sft ]]; then
            expert=$("${cli[@]}" expert-path "${cfg[@]}" --method expert_sft)
            for ((i=1; i<=ROUND; i++)); do
                test -s "$expert/round_00$i/collection.json" || { echo "Missing Expert R$i" >&2; exit 1; }
            done
            args+=(--expert-root "$expert")
        elif [[ $V3_ACTION != final_test ]]; then
            use_worker
        fi
    fi
fi
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used,memory.total,power.draw \
        --format=csv -l 5 > "$WORK/logs/v3-$PBS_JOBID-gpu.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
fi
"${cli[@]}" "${args[@]}"
