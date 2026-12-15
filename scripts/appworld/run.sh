#!/bin/bash -l
set +x
set -eo pipefail
umask 077
command=${1:?Specify a workflow command}
shift
source scripts/appworld/environment.sh
if [[ -n ${PYTHON_MODULE:-} ]]; then
    module purge
    module load "$PYTHON_MODULE"
fi
export PYTHONNOUSERSITE=1 PYTHONPATH="$REPO/src"
cd "$REPO"
cli=("$CONTROL/bin/python" -u -m rsiforteaching.cli "$command")
case "$command" in
    run|teach|evaluate|path)
        default_config=yes
        default_local=yes
        for arg in "$@"; do
            case "$arg" in
                --config|--config=*|--source-run|--source-run=*) default_config=no ;;
                --local|--local=*) default_local=no ;;
            esac
        done
        if [[ $default_config == yes ]]; then
            cli+=(--config configs/experiments/appworld.yaml)
            if [[ $default_local == yes ]]; then cli+=(--local configs/local/appworld.yaml); fi
        fi
        ;;
    train|export-sft|summarize|collect) ;;
    *) echo "Unknown workflow command" >&2; exit 2 ;;
esac
case "$command" in
    path|summarize|collect) exec "${cli[@]}" "$@" ;;
esac
if (( ${#GPU_MODULES[@]} )); then module load "${GPU_MODULES[@]}"; fi
export TIKTOKEN_CACHE_DIR="$WORK/data/tiktoken"
export TMPDIR="$WORK/tmp/${SLURM_JOB_ID:?Run inside a Slurm allocation}"
export XDG_CACHE_HOME="$WORK/downloads/cache"
export HF_HOME="$WORK/downloads/huggingface"
export RAY_ADDRESS=local RAY_TMPDIR="/tmp/ray-$SLURM_JOB_ID"
mkdir -p "$TMPDIR" "$TIKTOKEN_CACHE_DIR" "$RAY_TMPDIR" "$XDG_CACHE_HOME"
case "$command" in
    run|teach|evaluate)
        RSI_STUDENT_API_URL=$("$CONTROL/bin/python" -c '
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(f"http://127.0.0.1:{sock.getsockname()[1]}/v1")
')
        RSI_STUDENT_API_KEY=$("$CONTROL/bin/python" -c 'import secrets; print(secrets.token_hex(32))')
        export RSI_STUDENT_API_URL RSI_STUDENT_API_KEY
        ;;
esac
exec "${cli[@]}" "$@"
