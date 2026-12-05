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
tag=pilot-v2-swegym-64-32-r1
variant=
first_args=()
case ${1:-} in
    --batch8) variant=-b8; tag+=-b8; first_args=(--resume) ;;
    "") ;;
    *) echo "Usage: $0 [--batch8]" >&2; exit 2 ;;
esac
root=$RSI_DATA/outputs/helios/$tag
ledger=$RSI_DATA/logs/helios/$tag
for model in 0.8B 4B; do
    [[ -n $variant || ! -e $root/swebench-verified/qwen3.5-$model/ours ]] || {
        echo "Pilot output already exists for $model. Refusing a fresh submission." >&2; exit 1; }
done
[[ -r $RSI_ARM_ENV && -r $RSI_CREDENTIALS_FILE ]]
mkdir -p -- "$(dirname -- "$ledger")"
if [[ -n $variant ]]; then
    [[ ! -e $ledger ]] || { echo "Submission already recorded at $ledger" >&2; exit 1; }
    source scripts/helios/cpu-modules.sh
    export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
    "${RSI_CPU_VENV:-$RSI_DATA/env/rsiforteaching-x86}/bin/python" scripts/helios/prepare-batch8.py
fi
mkdir -- "$ledger" || { echo "Submission already recorded at $ledger" >&2; exit 1; }
for model in 0.8B 4B; do
    previous=
    for part in 1 2 3 4; do
        args=()
        if [[ $part == 1 ]]; then args=("${first_args[@]}"); fi
        output=$(RSI_PREDECESSOR="$previous" bash scripts/helios/submit.sh run \
            --config "configs/experiments/swebench-pilot-v2$variant-$model.yaml" \
            --local "configs/deployments/helios/pilot-v2-swebench-$model.yaml" --method ours "${args[@]}")
        printf '%s\n' "$output"
        id=$(awk '$1=="Job" && NF==2 {print $2}' <<< "$output")
        [[ $id =~ ^[1-9][0-9]*$ ]]
        printf '%s\t%s\t%s\t%s\n' "$model" "$part" "$id" "${previous:--}" | tee -a "$ledger/jobs.tsv"
        previous=$id
    done
done
