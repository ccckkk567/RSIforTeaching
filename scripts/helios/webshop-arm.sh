#!/bin/bash
# Helios WebShop 4B R1-R3. Preview by default. Never cancel existing jobs.
set -eo pipefail
umask 077
cd "$(dirname "$0")/../.."
source configs/local/runtime.sh
source configs/local/webshop-runtime.sh
source scripts/helios/cpu-modules.sh
set -u
mode=${1:---preview}
[[ $# -le 1 && ( $mode == --preview || $mode == --submit ) ]] || exit 2
export RSI_REPO=$PWD PYTHONPATH="$PWD/src" RSI_GPU_COUNT=1 RSI_GPU_CORES=8 RSI_GPU_MEM=128G
export RSI_GROUP="$(dirname "$WEBSHOP_ROOT")" TIKTOKEN_CACHE_DIR="$WORK/data/tiktoken"
export RSI_WEBSHOP_ARM="$RSI_GROUP/webshop-arm-base"
export RSI_ARM_SIF=${RSI_ARM_SIF:-$RSI_DATA/containers/sglang-v0.5.21-arm64.sif}
export RSI_ARM_ENV=${RSI_ARM_ENV:-$RSI_DATA/containers/slime-arm.img}
export RSI_MEGATRON=${RSI_MEGATRON:-$RSI_DATA/runtimes/Megatron-LM}
export RSI_CREDENTIALS_FILE
cli=("$RSI_CPU_VENV/bin/python" -m rsiforteaching.cli)
args=(--config configs/experiments/webshop-v5.yaml --local configs/local/webshop-v5-sol.yaml --student qwen3.5-4B)
expert=$("${cli[@]}" expert-path "${args[@]}" --method expert_sft)
logs="$RSI_DATA/logs/helios"
vars=RSI_REPO,RSI_DATA,RSI_GROUP,RSI_ARM_SIF,RSI_ARM_ENV,RSI_MEGATRON,RSI_GPU_COUNT,RSI_GPU_CORES,RSI_GPU_MEM
vars+=,RSI_WEBSHOP_ARM,WEBSHOP_ROOT,TIKTOKEN_CACHE_DIR
if [[ $mode == --submit ]]; then
    exec 9>"$logs/.webshop-arm-4b.lock"
    flock -n 9 || exit 1
    [[ -x $RSI_WEBSHOP_ARM/control/bin/python && -x $RSI_WEBSHOP_ARM/3.10/bin/python ]]
    [[ -r $RSI_ARM_SIF && -r $RSI_ARM_ENV && -r $RSI_CREDENTIALS_FILE ]]
fi
queue=$(squeue -h -u "$USER" -o '%j %i')
declare -a dependencies=()
launch() {
    local name=$1 wall=$2 credentials=$3 id envs=$vars
    shift 3
    local -a dep=()
    if [[ $credentials == yes ]]; then envs+=,RSI_CREDENTIALS_FILE; fi
    if [[ $name == rsi-we4r3 && ${#dependencies[@]} -gt 0 ]]; then
        dep=("--dependency=afterok:$(IFS=:; echo "${dependencies[*]}")" --kill-on-invalid-dep=yes)
    fi
    local active
    active=$(awk -v name="$name" '$1==name {print $2}' <<< "$queue")
    if [[ $active ]]; then
        echo "Existing job $name, skip"
        if [[ $name == rsi-wx* ]]; then
            [[ $active =~ ^[0-9]+$ ]] || exit 1
            dependencies+=("$active")
        fi
        return
    fi
    if [[ $mode == --preview ]]; then
        echo "Plan $name $wall ${dep[*]} $*"
        id=$name
    else
        id=$(sbatch --parsable --partition=plgrid-gpu-gh200 --account=plggdvps01-gpu-gh200 --qos=lip \
            --nodes=1 --ntasks=1 --cpus-per-task=12 --gres=gpu:1 --mem="$RSI_GPU_MEM" \
            --time="$wall" --job-name="$name" --export="$envs" --chdir="$PWD" --output="$logs/%j.out" \
            "${dep[@]}" scripts/helios/run.sbatch "$@")
        id=${id%%;*}
        [[ $id =~ ^[0-9]+$ ]] || exit 1
        echo "$name $id"
    fi
    if [[ $name == rsi-wx* ]]; then dependencies+=("$id"); fi
}
for n in 1 2 3; do
    printf -v path '%s/round_%03d' "$expert" "$n"
    if [[ ! -s $path/collection.json ]]; then
        launch "rsi-wx4r$n" 01:00:00 yes collect-expert "${args[@]}" --round "$n"
    fi
done
run() {
    local method=$1 label=$2 wall=$3 credentials=$4 root
    shift 4
    root=$("${cli[@]}" path "${args[@]}" --method "$method")
    if [[ -f $root/state.json ]]; then
        local status
        status=$("$RSI_CPU_VENV/bin/python" -c 'import json,sys
s=json.load(open(sys.argv[1]))
print("done" if s["stage"]=="done" or s["round"]>3 else "partial")' "$root/state.json")
        if [[ $status == done ]]; then echo "Complete $label"; return; fi
        if [[ $mode == --submit ]] && ! grep -q "^$label " <<< "$queue"; then
            local override="RSI_WALLTIME_${method^^}"
            wall=${!override:?Set the corresponding RSI_WALLTIME_METHOD for a partial Run}
        fi
    fi
    launch "$label" "$wall" "$credentials" run "${args[@]}" --method "$method" "$@"
}
rounds=(--through-round 3 --pause-before-test)
run base rsi-wb4 00:45:00 no
run static_teaching rsi-ws4r3 02:45:00 yes "${rounds[@]}"
run ours rsi-wo4r3 03:45:00 yes "${rounds[@]}"
run expert_sft rsi-we4r3 00:45:00 no --expert-root "$expert" "${rounds[@]}"
