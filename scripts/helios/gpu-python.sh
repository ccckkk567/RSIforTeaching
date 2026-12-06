#!/bin/bash
# Synchronous srun: the CPU process owns only the step created for this invocation.
set -euo pipefail
umask 077
role=${1:?Expected inference or training}
shift
: "${RSI_ATTEMPT:?Run inside a Helios allocation}" "${RSI_GPU_COMPONENT:?}"
[[ -d $RSI_ATTEMPT && $RSI_GPU_COMPONENT =~ ^[0-9]+$ ]] || exit 2
shopt -s nullglob

# Return the numeric ID only after the ARM entry recorded this attempt and component.
owned_id() {
    local path=$1 attempt recorded_role job step node start run
    IFS=$'\t' read -r attempt recorded_role job step node start run < "$path/step" || return 1
    [[ $attempt == "${RSI_ATTEMPT##*/}" && "${path##*/}" == "$recorded_role".* &&
       $job == "$RSI_GPU_COMPONENT" && $step =~ ^[0-9]+$ && $run == "$RSI_RUN_ROOT" ]] || return 1
    printf '%s.%s\n' "$job" "$step"
}

# Query errors differ from a completed step. The unique --job-name also matches
# when Slurm displays the GPU component as leader+offset rather than its job ID.
step_state() {
    local path=$1 name lines id found target= alternate=
    name="rsi-${RSI_ATTEMPT##*/}-${path##*/}"
    if [[ -f $path/step ]]; then
        target=$(owned_id "$path") || return 1
        if [[ -n ${SLURM_JOB_ID_HET_GROUP_1:-} ]]; then alternate="${SLURM_JOB_ID:-}+1.${target#*.}"; fi
    fi
    lines=$(squeue --steps --noheader --jobs="$RSI_GPU_COMPONENT" --format='%i %j') || return 1
    while read -r id found; do
        if [[ $found == "$name" || ( -n $target && ( $id == "$target" || ( -n $alternate && $id == "$alternate" ) ) ) ]]; then
            printf 'active\n'; return 0
        fi
    done <<< "$lines"
    printf 'absent\n'
}

stop_record() {
    local path=$1 id state sig i
    for sig in TERM KILL; do
        state=$(step_state "$path") || return 1
        [[ $state == active ]] || return 0
        id=$(owned_id "$path") || { echo "Waiting for owned Step identity: $path" >&2; return 1; }
        if ! scancel --signal="$sig" "$id"; then
            [[ $(step_state "$path") == absent ]] && return 0
            return 1
        fi
        for (( i=0; i<5; i++ )); do
            state=$(step_state "$path") || return 1
            [[ $state == active ]] || return 0
            sleep 1
        done
    done
    echo "GPU Step $id still active" >&2
    return 1
}

assert_stopped() {
    local kind=$1 path state
    for path in "$RSI_ATTEMPT/$kind".*; do
        [[ -d "$path" ]] || continue
        # A killed local supervisor alone cannot certify remote cleanup.
        owned_id "$path" >/dev/null || { echo "Missing verified Step identity: $path" >&2; return 1; }
        state=$(step_state "$path") || return 1
        [[ $state == absent ]] || { echo "Previous $kind Step still active: $path" >&2; return 1; }
    done
}

case $role in
    assert-stopped) [[ ${1:-} == inference || ${1:-} == training ]] || exit 2; assert_stopped "$1"; exit ;;
    cleanup)
        bad=0
        for path in "$RSI_ATTEMPT/inference".* "$RSI_ATTEMPT/training".*; do
            [[ -d "$path" ]] || continue
            stop_record "$path" || bad=1
        done
        exit "$bad"
        ;;
    inference) assert_stopped inference; assert_stopped training; RSI_STAGE_GPUS=${RSI_INFERENCE_GPUS:?} ;;
    training) assert_stopped inference; RSI_STAGE_GPUS=${RSI_TRAINING_GPUS:?} ;;
    *) exit 2 ;;
esac
[[ $RSI_STAGE_GPUS =~ ^[1-9][0-9]*$ && $RSI_GPU_COUNT =~ ^[1-9][0-9]*$ ]] &&
    (( RSI_STAGE_GPUS <= RSI_GPU_COUNT )) || { echo 'Invalid GPU request for allocation' >&2; exit 2; }
RSI_STEP_DIR=$(mktemp -d "$RSI_ATTEMPT/$role.XXXXXXXX")
export RSI_STEP_DIR RSI_STAGE_GPUS
vars=RSI_ATTEMPT,RSI_STEP_DIR,RSI_STAGE_GPUS,RSI_REPO,RSI_GPU_COMPONENT,RSI_RUN_ROOT,RSI_OUTPUT_ROOT
vars+=,RSI_DATA,RSI_GROUP,RSI_ARM_SIF,RSI_ARM_ENV,RSI_SLIME,RSI_MEGATRON,RSI_MODEL
vars+=,RSI_GPU_CORES,RSI_GPU_MEM
if [[ -v RSI_RUNNER ]]; then vars+=,RSI_RUNNER; fi
argv=("$@")
if [[ $role == inference ]]; then
    # Slurm can persist Step argv. Put only the position and variable names on
    # that boundary; restore the actual SGLang argument on the assigned node.
    key_index_seen=
    for i in "${!argv[@]}"; do
        case ${argv[i]} in
            --api-key)
                index=$(( i + 1 ))
                [[ -z ${key_index_seen:-} && -n ${RSI_STUDENT_API_KEY:-} && ${argv[index]:-} == "$RSI_STUDENT_API_KEY" ]] ||
                    { echo 'Invalid managed service key argument' >&2; exit 2; }
                key_index_seen=1
                argv[index]='[RSI-STEP-KEY]'
                export RSI_KEY_ARG_INDEX=$index RSI_ARM_API_KEY="$RSI_STUDENT_API_KEY"
                vars+=,RSI_KEY_ARG_INDEX,RSI_ARM_API_KEY
                ;;
            --api-key=*) echo 'Use the managed service key argument' >&2; exit 2 ;;
        esac
    done
fi
pid=
finish() {
    local rc=$?
    trap - EXIT TERM INT HUP
    if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then
        # Client could still be waiting to launch; do not let it start a later Step.
        kill -TERM "$pid" 2>/dev/null || :
    fi
    stop_record "$RSI_STEP_DIR" || { (( rc != 0 )) || rc=1; }
    if [[ -n $pid ]]; then
        for (( i=0; i<3; i++ )); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
        kill -KILL "$pid" 2>/dev/null || :
        wait "$pid" 2>/dev/null || :
        stop_record "$RSI_STEP_DIR" || { (( rc != 0 )) || rc=1; }
    fi
    exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP
exec 3<&0
step_location=()
if [[ -n ${SLURM_JOB_ID_HET_GROUP_1:-} ]]; then step_location=(--het-group=1); fi
srun "${step_location[@]}" --nodes=1 --ntasks=1 --exact --cpus-per-task="${RSI_GPU_CORES:?}" \
    --gres="gpu:$RSI_STAGE_GPUS" --chdir="$PWD" --export="$vars" \
    --job-name="rsi-${RSI_ATTEMPT##*/}-${RSI_STEP_DIR##*/}" \
    "$RSI_REPO/scripts/helios/gpu-entry.sh" "$role" "${argv[@]}" <&3 3<&- &
pid=$!
rc=0
wait "$pid" || rc=$?
pid=
exit "$rc"
