#!/bin/bash -l
set +x
set -eo pipefail
umask 077
source scripts/appworld/environment.sh
unset AZURE_OPENAI_API_KEY TINKER_API_KEY OPENAI_API_KEY
cd "$REPO"
export WORK REPO
action=$1
point=$2
if [[ $action == array ]]; then
    i=${SLURM_ARRAY_TASK_ID:?}
    action=A$((i%3+1))
    point=$((i/3*3+3))
fi
lock=$action
if [[ $action == A* ]]; then lock="$action-R0$point"; fi
locks="$WORK/logs/rsi-sft-study/locks"
exec 8>"$locks/$lock"
flock -n 8 || { echo "Already running $lock" >&2; exit 1; }
exec 7>"$locks/data"
if [[ $action == prepare ]]; then
    flock -n 7 || { echo "Study inputs are in use" >&2; exit 1; }
elif [[ $action != legacy ]]; then
    flock -s 7
fi
export TMPDIR="$WORK/tmp/${SLURM_JOB_ID:?}" TIKTOKEN_CACHE_DIR="$WORK/data/tiktoken"
export PYTHONNOUSERSITE=1 PYTHONPATH="$REPO/src" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$WORK/downloads/cache" HF_HOME="$WORK/downloads/huggingface"
mkdir -p "$TMPDIR" "$TIKTOKEN_CACHE_DIR" "$XDG_CACHE_HOME"
if [[ -n ${PYTHON_MODULE:-} ]]; then
    module purge
    module load "$PYTHON_MODULE"
fi
python="$CONTROL/bin/python"
local_yaml="$TMPDIR/local.yaml"
"$python" scripts/orion/local_settings.py appworld "$WORK/outputs/rsi-sft-study" "$local_yaml"
if [[ $action != prepare && $action != collect ]]; then
    if (( ${#GPU_MODULES[@]} )); then module load "${GPU_MODULES[@]}"; fi
    export RAY_ADDRESS=local RAY_TMPDIR="/tmp/ray-$SLURM_JOB_ID" RSI_ORION_JIT_TMP="$TMPDIR"
    export SGLANG_CACHE_DIR="$XDG_CACHE_HOME/sglang"
    export SGLANG_JIT_CACHE_DIR="$SGLANG_CACHE_DIR/jit"
    mkdir -p "$RAY_TMPDIR" "$SGLANG_JIT_CACHE_DIR"
    RSI_STUDENT_API_URL=$("$python" -c '
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(f"http://127.0.0.1:{sock.getsockname()[1]}/v1")')
    RSI_STUDENT_API_KEY=$("$python" -c 'import secrets; print(secrets.token_hex(32))')
    export RSI_STUDENT_API_URL RSI_STUDENT_API_KEY
fi
exec "$python" -u scripts/orion/sft_study.py "$action" "$point" --local "$local_yaml"
