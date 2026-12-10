#!/usr/bin/env bash
# Two independent model runs, each with four sequential allocations.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/../.."
export RSI_DATA=${RSI_DATA:-/net/scratch/hscra/plgrid/plgrunqilin/fat01}
export RSI_ROOT=${RSI_ROOT:-/net/home/plgrid/plgrunqilin/fat01}
export RSI_CREDENTIALS_FILE=${RSI_CREDENTIALS_FILE:-$RSI_ROOT/credentials.env}
export RSI_ARM_ENV=${RSI_ARM_ENV:-$RSI_DATA/containers/slime-arm.img}
export RSI_GPU_COUNT=1 RSI_WALLTIME=05:00:00
export ALFWORLD_DATA="$RSI_DATA/benchmark_data/alfworld"
tag=alfworld-gh200-pilot-64-32-r1-b8-ctx1
root=$RSI_DATA/outputs/helios/$tag
ledger=$RSI_DATA/logs/helios/$tag
for model in 0.8B 4B; do
    [[ ! -e $root/alfworld/qwen3.5-$model/ours ]] || {
        echo "Pilot output already exists for $model. Refusing a fresh submission." >&2; exit 1; }
done
[[ -r $RSI_ARM_ENV && -r $RSI_CREDENTIALS_FILE ]]
mkdir -p -- "$(dirname -- "$ledger")"
mkdir -- "$ledger" || { echo "Submission already recorded at $ledger" >&2; exit 1; }
trap 'echo "Submission stopped. Recorded segments: $ledger/jobs.tsv" >&2; if [[ -f $ledger/jobs.tsv ]]; then cat "$ledger/jobs.tsv" >&2; fi' ERR
for model in 0.8B 4B; do
    previous=
    for part in 1 2 3 4; do
        output=$(RSI_PREDECESSOR="$previous" bash scripts/helios/submit-gh200.sh run \
            --config "configs/experiments/alfworld-pilot-$model.yaml" \
            --local "configs/deployments/helios/alfworld-pilot-$model.yaml" --method ours)
        printf '%s\n' "$output"
        id=$(awk '$1=="Job" && NF==2 {print $2}' <<< "$output")
        [[ $id =~ ^[1-9][0-9]*$ ]]
        printf '%s\t%s\t%s\t%s\n' "$model" "$part" "$id" "${previous:--}" | tee -a "$ledger/jobs.tsv"
        previous=$id
    done
done
