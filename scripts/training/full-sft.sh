#!/usr/bin/env bash
set -euo pipefail
interpreter=$1
if [[ $interpreter == /*/bin/python* ]]; then export PATH="${interpreter%/*}:$PATH"; fi
model_args=$2
shift 2
case "$model_args" in
  qwen3.5-0.8B.sh|qwen3.5-4B.sh) ;;
  *) echo "Unknown Qwen model configuration: $model_args" >&2; exit 2 ;;
esac
source "scripts/models/$model_args"
exec "$interpreter" train.py "${MODEL_ARGS[@]}" \
  --rollout-function-path slime.rollout.sft_rollout.generate_rollout \
  --input-key messages --tool-key tools --n-samples-per-prompt 1 \
  --loss-type custom_loss --loss-mask-type qwen3_5 --calculate-per-token-loss \
  --custom-loss-function-path rsiforteaching.training.masked_sft.loss \
  --custom-megatron-before-train-step-hook-path rsiforteaching.training.masked_sft.install \
  --no-gradient-accumulation-fusion \
  --attention-backend flash \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --disable-compute-advantages-and-returns --debug-train-only --rollout-shuffle "$@"
