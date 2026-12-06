#!/bin/bash
set -euo pipefail
set +x
umask 077
source "$RSI_REPO/scripts/helios/arm-modules.sh"
source "$RSI_CONTROLLER_VENV/bin/activate"
export PYTHONPATH="$RSI_REPO/src"
if [[ -n ${RSI_CREDENTIALS_FILE:-} ]]; then
    set -a
    source "$RSI_CREDENTIALS_FILE"
    set +a
fi
# Prevent inherited env passthrough or bind requests from expanding task-container access.
for var in ${!APPTAINERENV_@} ${!SINGULARITYENV_@} APPTAINER_BIND APPTAINER_BINDPATH SINGULARITY_BIND SINGULARITY_BINDPATH; do
    unset "$var"
done
fields=$(python "$RSI_REPO/scripts/helios/job-config.py" "$@")
mapfile -t job <<< "$fields"
[[ ${job[6]} == alfworld ]] || { echo "Expected the ALFWorld runner" >&2; exit 2; }
export RSI_RUN_ROOT=${job[0]} RSI_OUTPUT_ROOT=${job[1]} RSI_INFERENCE_GPUS=${job[2]} RSI_TRAINING_GPUS=${job[3]}
export RSI_SLIME=${job[4]} RSI_MODEL=${job[5]} RSI_RUNNER=${job[6]}
export RSI_GPU_COMPONENT=${SLURM_JOB_ID:?}
export RSI_STUDENT_API_URL="http://127.0.0.1:$(python -c 'import secrets; print(20000 + secrets.randbelow(30000))')/v1"
RSI_STUDENT_API_KEY=$(python -c 'import secrets; print(secrets.token_hex(32))')
export RSI_STUDENT_API_KEY
mkdir -p -- "$RSI_RUN_ROOT"
exec 8>"$RSI_RUN_ROOT/.helios.lock"
flock -n 8 || { echo "Another workflow owns $RSI_RUN_ROOT" >&2; exit 1; }
attempts="$RSI_RUN_ROOT/logs/attempts"
if [[ -n ${RSI_PREDECESSOR:-} ]]; then
    # afterany also releases successors after TIMEOUT. Do not retry a failed experiment.
    records=$(sacct -X -n -P -j "$RSI_PREDECESSOR" -o JobID,State)
    status=$(awk -F'|' -v j="$RSI_PREDECESSOR" '$1==j {print $2;exit}' <<< "$records")
    case $status in
        TIMEOUT|COMPLETED) ;;
        *) echo "No resume after predecessor $RSI_PREDECESSOR state '${status:-unknown}'" >&2; exit 1 ;;
    esac
    stage=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["stage"])' "$RSI_RUN_ROOT/state.json")
    if [[ $stage == done ]]; then echo "Pilot already complete"; exit 0; fi
    set -- "$@" --resume
    if [[ $stage == train && -f $RSI_RUN_ROOT/checkpoints/round_001/megatron/latest_checkpointed_iteration.txt &&
          ! -f $RSI_RUN_ROOT/checkpoints/round_001/checkpoint.json ]]; then
        set -- "$@" --resume-training
    fi
fi
mkdir -p -- "$attempts" "$RSI_OUTPUT_ROOT"
RSI_ATTEMPT=$(mktemp -d "$attempts/$SLURM_JOB_ID.XXXXXXXX")
export RSI_ATTEMPT
RSI_CODE_REVISION=$(git -C "$RSI_REPO" rev-parse HEAD)
export RSI_CODE_REVISION
export TMPDIR="$RSI_ATTEMPT/cpu-tmp"
mkdir -p -- "$TMPDIR"
printf 'GH200 %s, job %s, attempt %s\n' "$(hostname)" "$SLURM_JOB_ID" "$RSI_ATTEMPT"
cleanup() {
    local rc=$?
    trap - EXIT
    bash "$RSI_REPO/scripts/helios/gpu-python.sh" cleanup || { (( rc != 0 )) || rc=1; }
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
python -u -m rsiforteaching.cli "$@"
