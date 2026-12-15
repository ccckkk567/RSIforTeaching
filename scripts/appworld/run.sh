#!/bin/bash -l
set +x
set -eo pipefail
umask 077
if [[ ${CONDA_DEFAULT_ENV:-} == base ]]; then conda deactivate; fi
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
source configs/local/runtime.sh
module purge
module load "$PYTHON_MODULE"
if (( ${#GPU_MODULES[@]} )); then module load "${GPU_MODULES[@]}"; fi
export PYTHONNOUSERSITE=1 PYTHONPATH="$REPO/src"
export TIKTOKEN_CACHE_DIR="$WORK/data/tiktoken"
export TMPDIR="$WORK/tmp/${SLURM_JOB_ID:?Run inside a Slurm allocation}"
export XDG_CACHE_HOME="$WORK/downloads/cache"
export HF_HOME="$WORK/downloads/huggingface"
export RAY_ADDRESS=local RAY_TMPDIR="/tmp/ray-$SLURM_JOB_ID"
mkdir -p "$TMPDIR" "$TIKTOKEN_CACHE_DIR" "$RAY_TMPDIR" "$XDG_CACHE_HOME"
cd "$REPO"

command=${1:?Specify a workflow command}
shift
case "$command" in
    run|teach|evaluate)
        set -- --config configs/experiments/appworld-4B.yaml --local configs/local/appworld.yaml "$@"
        RSI_STUDENT_API_URL=$("$CONTROL/bin/python" -c '
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(f"http://127.0.0.1:{sock.getsockname()[1]}/v1")
')
        RSI_STUDENT_API_KEY=$("$CONTROL/bin/python" -c 'import secrets; print(secrets.token_hex(32))')
        export RSI_STUDENT_API_URL RSI_STUDENT_API_KEY
        ;;
    train|export-sft|summarize) ;;
    *) echo "Unknown workflow command" >&2; exit 2 ;;
esac
exec "$CONTROL/bin/python" -u -m rsiforteaching.cli "$command" "$@"
