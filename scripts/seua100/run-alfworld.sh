#!/usr/bin/env bash
set -euo pipefail
set +x
umask 077
cd -- "$(dirname -- "$0")/../.."
model=${1:?Usage: run-alfworld.sh MODEL ASSIGNED_GPU [--resume [--resume-training]]}
gpu=${2:?Specify an assigned GPU index}
shift 2
[[ $model == 0.8B || $model == 4B ]] && [[ $gpu =~ ^[0-9]+$ ]] || exit 2
: "${TINKER_API_KEY:?Set TINKER_API_KEY in this session}"
export CUDA_VISIBLE_DEVICES="$gpu"
export RSI_SEU_BASE=/mnt/data2/cjk/rsiforteaching
export ALFWORLD_DATA="$HOME/data/alfworld"
hot="$HOME/rsiforteaching-io/alfworld"
export TMPDIR="$hot/tmp/$model" RAY_TMPDIR="$HOME/.rsi-ray/$model"
export HF_HOME="$RSI_SEU_BASE/cache/hf"
export TRITON_CACHE_DIR="$hot/cache/triton" CUDA_CACHE_PATH="$hot/cache/cuda"
export SGLANG_CACHE_DIR="$hot/cache/sglang" SGLANG_JIT_CACHE_DIR="$hot/cache/sglang-jit"
export TORCH_EXTENSIONS_DIR="$hot/cache/torch-extensions" TORCHINDUCTOR_CACHE_DIR="$hot/cache/torchinductor"
mkdir -p -- "$TMPDIR" "$RAY_TMPDIR" "$hot/cache"
python="$RSI_SEU_BASE/env/alfworld-controller/bin/python"
export PYTHONPATH="$PWD/src"
RSI_STUDENT_API_URL=$("$python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(f"http://127.0.0.1:{s.getsockname()[1]}/v1")')
RSI_STUDENT_API_KEY=$("$python" -c 'import secrets; print(secrets.token_hex(32))')
export RSI_STUDENT_API_URL RSI_STUDENT_API_KEY
exec "$python" -m rsiforteaching.cli run --method ours \
    --config "configs/experiments/alfworld-pilot-$model.yaml" \
    --local "configs/deployments/seua100/alfworld-$model.yaml" "$@"
