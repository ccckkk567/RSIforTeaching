#!/usr/bin/env bash
set -euo pipefail
umask 077
(( $# )) || { echo 'Usage: submit.sh run|teach|train|export-sft|evaluate|evaluate-round|check ...' >&2; exit 2; }
export RSI_REPO=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
source "$RSI_REPO/scripts/helios/cpu-modules.sh"
export PYTHONPATH="$RSI_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export RSI_ROOT=${RSI_ROOT:-/net/home/plgrid/plgrunqilin/fat01}
export RSI_DATA=${RSI_DATA:-/net/scratch/hscra/plgrid/plgrunqilin/fat01}
export RSI_GROUP=${RSI_GROUP:-/net/storage/pr3/plgrid/plggdvps/plgrunqilin/fat01/RSIforTeaching}
export RSI_CPU_VENV=${RSI_CPU_VENV:-$RSI_DATA/env/rsiforteaching-x86}
export RSI_ARM_SIF=${RSI_ARM_SIF:-$RSI_DATA/containers/sglang-v0.5.21-arm64.sif}
export RSI_ARM_ENV=${RSI_ARM_ENV:-$RSI_DATA/env/slime-arm}
export RSI_MEGATRON=${RSI_MEGATRON:-$RSI_DATA/runtimes/Megatron-LM}
export RSI_GPU_COUNT=${RSI_GPU_COUNT:-1} RSI_GPU_CORES=${RSI_GPU_CORES:-8}
export WEBSHOP_ROOT=${WEBSHOP_ROOT:-$RSI_GROUP/webshop-v4}
fields=$("$RSI_CPU_VENV/bin/python" "$RSI_REPO/scripts/helios/job-config.py" "$@")
mapfile -t job <<< "$fields"
if [[ ${job[6]} == webshop ]]; then
    cpu_cores=${RSI_CPU_CORES:-8}
    cpu_mem=${RSI_CPU_MEM:-64G}
else
    cpu_cores=${RSI_CPU_CORES:-16}
    cpu_mem=${RSI_CPU_MEM:-96G}
fi
export RSI_GPU_MEM=${RSI_GPU_MEM:-64G}
wall=${RSI_WALLTIME:-00:30:00}
for n in "$cpu_cores" "$RSI_GPU_COUNT" "$RSI_GPU_CORES"; do
    [[ $n =~ ^[1-9][0-9]*$ ]] || { echo 'Expected positive integer CPU/GPU counts' >&2; exit 2; }
done
[[ $wall =~ ^([0-9]{1,2}):([0-5][0-9]):([0-5][0-9])$ ]] &&
    (( 10#${BASH_REMATCH[1]}*3600 + 10#${BASH_REMATCH[2]}*60 + 10#${BASH_REMATCH[3]} <= 48*3600 )) &&
    [[ ! $wall =~ ^0+:00:00$ ]] || { echo 'Use walltime H[H]:MM:SS up to 48:00:00' >&2; exit 2; }
logs="$RSI_DATA/logs/helios"
mkdir -p -- "$logs"
vars=RSI_ROOT,RSI_REPO,RSI_GROUP,RSI_DATA,RSI_CPU_VENV,RSI_ARM_SIF,RSI_ARM_ENV,RSI_MEGATRON,RSI_GPU_COUNT,RSI_GPU_CORES,RSI_GPU_MEM
if [[ ${job[6]} == webshop ]]; then
    export WEBSHOP_PYTHON=${WEBSHOP_PYTHON:-$WEBSHOP_ROOT/webshop-python}
    vars+=,WEBSHOP_ROOT,WEBSHOP_PYTHON
elif [[ -n ${APPWORLD_ROOT:-} ]]; then
    : "${WORK:?Source configs/local/runtime.sh}" "${IMAGE:?Missing AppWorld SIF}"
    export WORK IMAGE APPWORLD_ROOT
    export TIKTOKEN_CACHE_DIR="$WORK/data/tiktoken"
    vars+=,WORK,IMAGE,APPWORLD_ROOT
fi
for name in TIKTOKEN_CACHE_DIR ALFWORLD_DATA RSI_CREDENTIALS_FILE HF_TOKEN TINKER_API_KEY SWANLAB_API_KEY; do
    [[ ! -v $name ]] || vars+=",$name"
done
dependency=()
if [[ -n ${RSI_PREDECESSOR:-} ]]; then
    [[ $RSI_PREDECESSOR =~ ^[1-9][0-9]*$ ]] || exit 2
    if [[ $1 == evaluate-round ]]; then
        dependency=(--dependency="afterok:$RSI_PREDECESSOR" --kill-on-invalid-dep=yes)
    else
        dependency=(--dependency="afterany:$RSI_PREDECESSOR")
        vars+=,RSI_PREDECESSOR
    fi
fi
cpu_component=()
if [[ ${job[6]} == appworld ]]; then
    export RSI_APPWORLD_ARM=${RSI_APPWORLD_ARM:-$RSI_GROUP/appworld-arm/worker.tar.gz}
    export RSI_ARM_CONTROL=${RSI_ARM_CONTROL:-$RSI_GROUP/webshop-arm-base/control}
    [[ -s $RSI_APPWORLD_ARM && -x $RSI_ARM_CONTROL/bin/python ]] || {
        echo "Prepare the AppWorld ARM worker and controller first" >&2
        exit 1
    }
    vars+=,RSI_APPWORLD_ARM,RSI_ARM_CONTROL
    cores=$((cpu_cores + RSI_GPU_CORES))
else
    cpu_component=(--partition=plgrid --account=plggdvps01-cpu --qos=normal
        --nodes=1 --ntasks=1 --cpus-per-task="$cpu_cores" --mem="$cpu_mem" --time="$wall" : "${dependency[@]}")
    cores=$RSI_GPU_CORES
fi
id=$(sbatch "${dependency[@]}" --parsable --export="$vars" --chdir="$PWD" --output="$logs/%j.out" \
    --job-name="${RSI_JOB_NAME:-rsi-helios}" "${cpu_component[@]}" \
    --partition=plgrid-gpu-gh200 --account=plggdvps01-gpu-gh200 --qos=lip \
    --nodes=1 --ntasks=1 --cpus-per-task="$cores" --gres="gpu:$RSI_GPU_COUNT" \
    --mem="$RSI_GPU_MEM" --time="$wall" "$RSI_REPO/scripts/helios/run.sbatch" "$@")
id=${id%%;*}
printf 'Job %s\nsqueue -j %s\ntail -f %q\n' "$id" "$id" "$logs/$id.out"
