#!/bin/bash -l
# Two shared CPU collections and two independent chains of single-round SFT jobs.
set -eo pipefail
umask 077
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV RSI_GADI_AZURE_DIR AZURE_OPENAI_API_KEY OPENAI_API_KEY
if [[ -n ${PBS_JOBID:-} ]]; then
    source "${WORK:?}/scripts/runtime.sh"
    [[ ${EXPERT_ROUND:?} =~ ^[23]$ ]]
    exec 9>"$WORK/logs/expert-collection-42-R$EXPERT_ROUND.lock"
    flock -n 9 || exit 1
    cd "$REPO"
    module purge
    module load "$PYTHON_MODULE" apptainer
    export TMPDIR="${PBS_JOBFS:?}" PYTHONPATH="$REPO/src" HF_HUB_OFFLINE=1
    export RSI_GADI_AZURE_DIR="$WORK/azure_bridge"
    "$CONTROL/bin/python" -c 'import os
from rsiforteaching.integrations.gadi_azure import live_instance
print("Azure worker", live_instance(os.environ["RSI_GADI_AZURE_DIR"]).name)'
    exec "$CONTROL/bin/python" -u -m rsiforteaching.cli collect-expert \
        --config configs/experiments/appworld-v2.yaml --local configs/local/appworld.yaml \
        --method expert_sft --student qwen3.5-4B --seed 42 --expert-format json_schema \
        --round "$EXPERT_ROUND"
fi

source "$(dirname "$0")/runtime.sh"
[[ $# == 1 && ( $1 == check || $1 == submit ) ]] || {
    echo "Usage: bash expert23.sh check|submit" >&2
    exit 2
}
cd "$WORK/logs"
exec 8>expert23-submit.lock
flock -n 8 || exit 1
export TMPDIR="$WORK/tmp"
for script in expert expert23; do
    cmp "$WORK/scripts/$script.sh" "$REPO/scripts/pbs/$script.sh"
done
queue=$(qstat -u "$USER")
echo "$queue"
if grep -Eq '[[:space:]](expert08|expert4|ec[23]|es(08|4)r[23])[[:space:]]' <<< "$queue"; then
    echo "Expert jobs already present. Check jobs.log and qstat before proceeding." >&2
    exit 1
fi
module load "$PYTHON_MODULE"
(
    cd "$REPO"
    PYTHONPATH="$REPO/src" "$CONTROL/bin/python" -B - <<'PY'
import os
from pathlib import Path
from rsiforteaching.config import load_config
from rsiforteaching.data.expert import expert_root
from rsiforteaching.integrations.gadi_azure import live_instance
from rsiforteaching.state import read
from rsiforteaching.workflows.experiment import open_run

print("Worker", live_instance(Path(os.environ["WORK"]) / "azure_bridge").name)
for size in ("0.8B", "4B"):
    cfg = load_config("configs/experiments/appworld-v2.yaml", "expert_sft",
                      "configs/local/appworld.yaml", student="qwen3.5-" + size, seed=42)
    cfg["training"]["expert_root"] = str(expert_root(cfg))
    cfg["evaluation"]["skip_r0"] = True
    root = open_run(cfg, resume=True)
    state = read(root / "state.json")
    ckpt = read(root / "checkpoints/round_001/checkpoint.json")
    print(root, state["round"], state["stage"], state["student"])
    if ((state["round"], state["stage"]) != (2, "teaching")
            or state["student"] != ckpt["inference_model_path"] or not Path(state["student"]).is_dir()):
        raise SystemExit("Expected completed R1 and pending R2. Inspect the Run before resuming.")
for n in (2, 3):
    folder = expert_root(cfg) / f"round_{n:03}"
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"Existing collection data in {folder}. Inspect before submitting again.")
PY
)
[[ $1 == submit ]] || exit 0

submit_job() {
    local name=$1 queue=$2 resources=$3 wall=$4 script=$5 vars=$6
    shift 6
    local id
    id=$(qsub -P "$ACCOUNT" -q "$queue" -N "$name" -j oe -S /bin/bash \
        -l "$resources,walltime=$wall,storage=$STORAGE" -v "WORK=$WORK,$vars" \
        "$@" "$WORK/scripts/$script.sh") || return 1
    [[ -n $id ]] || return 1
    echo "$name $id $wall $*" | tee -a jobs.log >&2
    echo "$id"
}

cpu=ncpus=4,mem=16GB,jobfs=10GB
gpu=ncpus=12,ngpus=1,jobfs=100GB
c2=$(submit_job ec2 normal "$cpu" 00:20:00 expert23 EXPERT_ROUND=2)
c3=$(submit_job ec3 normal "$cpu" 00:20:00 expert23 EXPERT_ROUND=3)
for size in 0.8B 4B; do
    case $size in
        0.8B) tag=08; mem=90GB;  r2=00:45:00; r3=01:20:00 ;;
        4B)   tag=4;  mem=120GB; r2=00:55:00; r3=01:40:00 ;;
    esac
    s2=$(submit_job "es${tag}r2" gpuhopper "$gpu,mem=$mem" "$r2" expert \
        "STUDENT=qwen3.5-$size,EXPERT_ROUND=2" -W "depend=afterok:$c2")
    submit_job "es${tag}r3" gpuhopper "$gpu,mem=$mem" "$r3" expert \
        "STUDENT=qwen3.5-$size,EXPERT_ROUND=3" -W "depend=afterok:$c3:$s2" >/dev/null
done
