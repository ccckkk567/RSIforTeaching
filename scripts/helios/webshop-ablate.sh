#!/bin/bash
# Standalone Test and offline WebShop ablations on one GH200 per allocation.
set -eo pipefail
umask 077
cd "$(dirname "$0")/../.."
mode=${1:---preview}
[[ $# -le 2 && ( $mode == --preview || $mode == --submit ) && ( $# -lt 2 || $2 == --student-success || $2 == --retry-failed ) ]] || exit 2
retry=0
if [[ ${2:-} == --retry-failed ]]; then retry=1; fi
source configs/local/runtime.sh
source configs/local/webshop-runtime.sh
export TIKTOKEN_CACHE_DIR="$WORK/data/tiktoken"
export RSI_REPO=$PWD
logs="$RSI_DATA/logs/helios"
cfg=configs/experiments/webshop-v5.yaml
source scripts/helios/cpu-modules.sh
export PYTHONPATH="$PWD/src"
py="$RSI_CPU_VENV/bin/python"
local=configs/local/webshop-v5-sol.yaml
args=(--config "$cfg" --local "$local" --student qwen3.5-4B)

set -euo pipefail
umask 077
export RSI_GROUP="$(dirname "$WEBSHOP_ROOT")" RSI_GPU_COUNT=1 RSI_GPU_CORES=8 RSI_GPU_MEM=128G
export RSI_WEBSHOP_ARM="$RSI_GROUP/webshop-arm-base"
export RSI_ARM_SIF=${RSI_ARM_SIF:-$RSI_DATA/containers/sglang-v0.5.21-arm64.sif}
export RSI_ARM_ENV=${RSI_ARM_ENV:-$RSI_DATA/containers/slime-arm.img}
export RSI_MEGATRON=${RSI_MEGATRON:-$RSI_DATA/runtimes/Megatron-LM}
vars=RSI_REPO,RSI_DATA,RSI_GROUP,RSI_ARM_SIF,RSI_ARM_ENV,RSI_MEGATRON,RSI_GPU_COUNT,RSI_GPU_CORES,RSI_GPU_MEM,RSI_WEBSHOP_ARM,WEBSHOP_ROOT,TIKTOKEN_CACHE_DIR
exec 9>"$logs/.webshop-ablation.lock"; flock -n 9
queue=$(squeue -h -u "$USER" -o '%j %i')
submit() {
 local label=$1 wall=$2 dep=$3
 shift 3
 local opts=()
 if [[ -n "$dep" ]]; then opts=(--dependency=afterok:$dep --kill-on-invalid-dep=yes); fi
 if [[ $mode == --preview ]]; then echo "plan-$label"; return; fi
 sbatch --parsable --partition=plgrid-gpu-gh200 --account=plggdvps01-gpu-gh200 --qos=lip \
   --nodes=1 --ntasks=1 --cpus-per-task=12 --gres=gpu:1 --mem=128G --time="$wall" "${opts[@]}" \
   --job-name="$label" --export="$vars" --chdir="$PWD" --output="$logs/%j.out" scripts/helios/run.sbatch "$@"
}

active() {
    awk -v name="$1" '$1==name {print $2}' <<< "$queue"
}
point() {
    local method=$1 label=$2 n=$3 condition=$4 lr=$5 wall=$6
    shift 6
    local dep='' fields root existing job
    local -a spec=("${args[@]}" --method "$method")
    if [[ $condition ]]; then spec+=(--condition "$condition"); fi
    local -a evaluation=(evaluate-round "${spec[@]}" -- --source-round "$n" --split test --ablation-test)
    fields=$("$py" scripts/helios/job-config.py "${evaluation[@]}")
    root=${fields%%$'\n'*}
    if (( retry )); then
        [[ -f $root/state.json && -n $condition ]] || return 0
        [[ $("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["stage"])' "$root/state.json") == train ]] || return 0
    fi
    existing=$(active "${label}t$n")
    if [[ $existing || -d $root/standalone/round_00$n/test ]]; then
        echo "Existing Test ${label}t$n $existing"
        return
    fi
    if [[ $condition ]]; then
        dep=$(active "${label}r$n")
        if [[ $dep ]]; then
            [[ $dep =~ ^[0-9]+$ ]] || exit 1
        elif (( retry )); then
            dep=$(submit "${label}r$n" "$wall" '' ablate "${spec[@]}" --round "$n" --lr "$lr" "$@" --resume)
            dep=${dep%%;*}
        elif [[ -f $root/state.json ]]; then
            "$py" -c 'import json,sys
if json.load(open(sys.argv[1]))["stage"] != "done": raise SystemExit("Inspect interrupted run: "+sys.argv[1])' "$root/state.json"
        else
            [[ ! -e $root ]] || { echo "Inspect $root" >&2; exit 1; }
            dep=$(submit "${label}r$n" "$wall" '' ablate "${spec[@]}" --round "$n" --lr "$lr" "$@")
            dep=${dep%%;*}
        fi
    else
        test -s "$root/checkpoints/round_00$n/checkpoint.json"
    fi
    job=$(submit "${label}t$n" 00:19:00 "$dep" "${evaluation[@]}")
    echo "$method R$n ${condition:-original} lr=${lr:-original} train=${dep:-saved} test=$job"
}
if [[ ${2:-} == --student-success || $retry == 1 ]]; then
    for pair in ours:o static_teaching:s; do
        point "${pair%:*}" "rsi-w${pair#*:}4u" 1 student-success 5e-6 00:29:00 --student-success
    done
    if (( ! retry )); then exit 0; fi
fi
for pair in ours:o static_teaching:s expert_sft:e; do
    for n in 1 2; do point "${pair%:*}" "rsi-w${pair#*:}4" "$n" '' '' ''; done
done
for pair in ours:o static_teaching:s; do
    wall=00:29:00
    if [[ $pair == static* ]]; then wall=00:26:00; fi
    point "${pair%:*}" "rsi-w${pair#*:}4f" 1 full-prefix 5e-6 "$wall"
done
for rate in 50:5e-6 75:7.5e-6 100:1e-5; do
    for pair in ours:o static_teaching:s; do
        point "${pair%:*}" "rsi-w${pair#*:}4l${rate%:*}" 2 "reset-lr${rate%:*}" "${rate#*:}" 00:28:00
    done
done
