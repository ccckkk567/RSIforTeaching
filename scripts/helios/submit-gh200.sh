#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ ${1:-} == run ]] || { echo "Usage: $0 run --config FILE --local FILE [run options]" >&2; exit 2; }
export RSI_REPO=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
export RSI_ROOT=${RSI_ROOT:-/net/home/plgrid/plgrunqilin/fat01}
export RSI_DATA=${RSI_DATA:-/net/scratch/hscra/plgrid/plgrunqilin/fat01}
export RSI_GROUP=${RSI_GROUP:-/net/storage/pr3/plgrid/plggdvps/plgrunqilin/fat01/RSIforTeaching}
export RSI_CONTROLLER_VENV=${RSI_CONTROLLER_VENV:-$RSI_DATA/env/rsiforteaching-alfworld-arm64}
export RSI_CREDENTIALS_FILE=${RSI_CREDENTIALS_FILE:-$RSI_ROOT/credentials.env}
export ALFWORLD_DATA=${ALFWORLD_DATA:-$RSI_DATA/benchmark_data/alfworld}
export RSI_ARM_SIF=${RSI_ARM_SIF:-$RSI_DATA/containers/sglang-v0.5.21-arm64.sif}
export RSI_ARM_ENV=${RSI_ARM_ENV:-$RSI_DATA/containers/slime-arm.img}
export RSI_MEGATRON=${RSI_MEGATRON:-$RSI_DATA/runtimes/Megatron-LM}
export RSI_GPU_COUNT=1 RSI_GPU_CORES=${RSI_GPU_CORES:-16} RSI_GPU_MEM=${RSI_GPU_MEM:-112G}
node_cpus=${RSI_NODE_CPUS:-24}
wall=${RSI_WALLTIME:-05:00:00}
[[ $node_cpus =~ ^[1-9][0-9]*$ && $RSI_GPU_CORES =~ ^[1-9][0-9]*$ ]] && (( RSI_GPU_CORES <= node_cpus )) || {
    echo "Set positive CPU counts with RSI_GPU_CORES <= RSI_NODE_CPUS" >&2; exit 2; }
logs="$RSI_DATA/logs/helios"
mkdir -p -- "$logs"
vars=RSI_ROOT,RSI_REPO,RSI_GROUP,RSI_DATA,RSI_CONTROLLER_VENV,RSI_ARM_SIF,RSI_ARM_ENV,RSI_MEGATRON,RSI_GPU_COUNT,RSI_GPU_CORES,RSI_GPU_MEM
for name in RSI_ARM_PYTHON_MODULE ALFWORLD_DATA RSI_CREDENTIALS_FILE HF_TOKEN TINKER_API_KEY SWANLAB_API_KEY; do
    [[ ! -v $name ]] || vars+=",$name"
done
dependency=()
if [[ -n ${RSI_PREDECESSOR:-} ]]; then
    [[ $RSI_PREDECESSOR =~ ^[1-9][0-9]*$ ]] || exit 2
    dependency=(--dependency="afterany:$RSI_PREDECESSOR")
    vars+=,RSI_PREDECESSOR
fi
id=$(sbatch "${dependency[@]}" --parsable --export="$vars" --chdir="$RSI_REPO" --output="$logs/%j.out" \
    --job-name=rsi-alfworld --partition=plgrid-gpu-gh200 --account=plggdvps01-gpu-gh200 --qos=lip \
    --nodes=1 --ntasks=1 --cpus-per-task="$node_cpus" --gres="gpu:$RSI_GPU_COUNT" \
    --mem="$RSI_GPU_MEM" --time="$wall" "$RSI_REPO/scripts/helios/run-gh200.sbatch" "$@")
id=${id%%;*}
printf 'Job %s\nsqueue -j %s\ntail -f %q\n' "$id" "$id" "$logs/$id.out"
