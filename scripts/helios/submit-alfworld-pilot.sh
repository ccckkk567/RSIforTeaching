#!/usr/bin/env bash
# Two independent model runs, each with four sequential allocations.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/../.."
export RSI_DATA=${RSI_DATA:-/net/scratch/hscra/plgrid/plgrunqilin/fat01}
export RSI_ROOT=${RSI_ROOT:-/net/home/plgrid/plgrunqilin/fat01}
export RSI_CREDENTIALS_FILE=${RSI_CREDENTIALS_FILE:-$RSI_ROOT/credentials.env}
export RSI_ARM_ENV=${RSI_ARM_ENV:-$RSI_DATA/containers/slime-arm.img}
export RSI_GPU_COUNT=1 RSI_GPU_CORES=8 RSI_GPU_MEM=128G RSI_CPU_CORES=16 RSI_CPU_MEM=96G
export RSI_WALLTIME=05:00:00
export RSI_CPU_VENV="$RSI_DATA/env/rsiforteaching-alfworld-x86"
export ALFWORLD_DATA="$RSI_DATA/benchmark_data/alfworld"
tag=alfworld-pilot-64-32-r1-b8
root=$RSI_DATA/outputs/helios/$tag
ledger=$RSI_DATA/logs/helios/$tag
for model in 0.8B 4B; do
    [[ ! -e $root/alfworld/qwen3.5-$model/ours ]] || {
        echo "Pilot output already exists for $model. Refusing a fresh submission." >&2; exit 1; }
done
[[ -r $RSI_ARM_ENV && -r $RSI_CREDENTIALS_FILE ]]
mkdir -p -- "$(dirname -- "$ledger")"
mkdir -- "$ledger" || { echo "Submission already recorded at $ledger" >&2; exit 1; }
for model in 0.8B 4B; do
    previous=
    for part in 1 2 3 4; do
        output=$(RSI_PREDECESSOR="$previous" bash scripts/helios/submit.sh run \
            --config "configs/experiments/alfworld-pilot-$model.yaml" \
            --local "configs/deployments/helios/alfworld-pilot-$model.yaml" --method ours)
        printf '%s\n' "$output"
        id=$(awk '$1=="Job" && NF==2 {print $2}' <<< "$output")
        [[ $id =~ ^[1-9][0-9]*$ ]]
        printf '%s\t%s\t%s\t%s\n' "$model" "$part" "$id" "${previous:--}" | tee -a "$ledger/jobs.tsv"
        previous=$id
    done
done
