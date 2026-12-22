#!/bin/bash
# The first external process must already be using the ARM host's environment.
set -euo pipefail
set +x
umask 077
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH LD_PRELOAD VIRTUAL_ENV CONDA_PREFIX BASH_ENV
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
role=$1
shift
[[ $(uname -m) == aarch64 ]] || { echo 'Expected aarch64 GPU component' >&2; exit 1; }
: "${SLURM_STEP_ID:?}" "${RSI_GPU_COMPONENT:?}" "${RSI_STAGE_GPUS:?}"
[[ $SLURM_STEP_ID =~ ^[0-9]+$ && $RSI_GPU_COMPONENT =~ ^[0-9]+$ && $RSI_STAGE_GPUS =~ ^[1-9][0-9]*$ ]] || exit 2
[[ $RSI_GPU_COMPONENT == "${SLURM_JOB_ID_HET_GROUP_1:-$SLURM_JOB_ID}" ]] ||
    { echo 'GPU component ID mismatch' >&2; exit 1; }
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "${RSI_ATTEMPT##*/}" "$role" "$RSI_GPU_COMPONENT" "$SLURM_STEP_ID" \
    "$(hostname)" "$(date -u +%FT%TZ)" "$RSI_RUN_ROOT" > "$RSI_STEP_DIR/step.tmp"
mv -- "$RSI_STEP_DIR/step.tmp" "$RSI_STEP_DIR/step"
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?Slurm did not set GPU visibility}"
(( ${#devices[@]} == RSI_STAGE_GPUS )) || { echo 'GPU visibility differs from requested Step' >&2; exit 1; }
[[ -r $RSI_ARM_SIF && -s $RSI_ARM_SIF ]] || { echo "Missing ARM SIF: $RSI_ARM_SIF" >&2; exit 1; }

gpu_home=$(mktemp -d "/tmp/rsi-gpu-home-${RSI_GPU_COMPONENT}.${SLURM_STEP_ID}.XXXXXXXX")
runtime_dir=
cleanup_gpu_files() {
    local rc=$?
    trap - EXIT
    if [[ -n $runtime_dir ]]; then
        rm -rf -- "$runtime_dir" || printf 'Could not clean training runtime: %s\n' "$runtime_dir" >&2
    fi
    rm -rf -- "$gpu_home" || printf 'Could not clean GPU HOME: %s\n' "$gpu_home" >&2
    exit "$rc"
}
trap cleanup_gpu_files EXIT
export APPTAINERENV_HOME=/home/rsi
opts=(--nv --cleanenv --containall --no-mount hostfs,bind-paths --home "$gpu_home:/home/rsi")
container_pwd=$PWD
command=(/opt/sglang/bin/python)
# A logical DATA path and its GROUP target may both occur in the saved config.
bind_dir() {
    local path=$1 mode=$2 real
    [[ $path == /* && $path != *[:,]* && -d $path ]] || { echo "Invalid shared directory: $path" >&2; exit 1; }
    real=$(realpath -e -- "$path")
    opts+=(--bind "$real:$path:$mode")
    if [[ $real != "$path" ]]; then opts+=(--bind "$real:$real:$mode"); fi
}
bind_dir "$RSI_REPO" ro
if [[ ${RSI_RUNNER:-harbor} == harbor ]]; then bind_dir "$RSI_REPO/benchmark_data" ro; fi
bind_dir "$RSI_OUTPUT_ROOT" rw
if [[ $RSI_MODEL == "$RSI_DATA/models/hfhub/"* ]]; then bind_dir "$RSI_DATA/models/hfhub" ro
else bind_dir "$RSI_MODEL" ro; fi
case $role in
    inference) ;;
    training)
        runtime_dir="$RSI_STEP_DIR/runtime"
        mkdir -p -- "$runtime_dir"
        opts+=(--workdir "$runtime_dir")
        export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor
        export APPTAINERENV_PYTORCH_ALLOC_CONF=expandable_segments:True
        printf 'Helios SFT memory mode: masked-head-v1 head_chunk_tokens=256 recompute=full/uniform/1 allocator=%s\n' "$APPTAINERENV_PYTORCH_ALLOC_CONF"
        printf 'Helios training runtime: host=%s tmp=/tmp ray=/tmp/ray triton=/tmp/triton inductor=/tmp/torchinductor\n' "$runtime_dir"
        if [[ -d $RSI_ARM_ENV ]]; then
            bind_dir "$RSI_SLIME" ro
            bind_dir "$RSI_MEGATRON" ro
            opts+=(--bind "$RSI_ARM_ENV:/opt/sglang:ro")
            export APPTAINERENV_PYTHONPATH="$RSI_REPO/src:$RSI_SLIME:$RSI_MEGATRON"
        elif [[ $RSI_ARM_ENV == *.img && -f $RSI_ARM_ENV && -r $RSI_ARM_ENV ]]; then
            opts+=(--mount "type=bind,src=$RSI_ARM_ENV,dst=/opt/sglang,image-src=/env,ro")
            container_pwd=/opt/sglang/rsi-src/slime
            export APPTAINERENV_PYTHONPATH="$RSI_REPO/src:$container_pwd"
            if [[ ${1:-} == train.py && $RSI_RUN_ROOT == */qwen3.5-4B/* &&
                  -f $RSI_RUN_ROOT/checkpoints/stream/megatron/latest_checkpointed_iteration.txt ]]; then
                export APPTAINERENV_RSI_RESUME_PATCH="$RSI_REPO/scripts/helios/adam_resume.py"
            fi
            command=(/bin/sh -ec '
                export LD_LIBRARY_PATH="/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                if [ -n "${RSI_RESUME_PATCH:-}" ]; then
                    /opt/sglang/bin/python "$RSI_RESUME_PATCH" /tmp/rsi-resume
                    export PYTHONPATH="/tmp/rsi-resume:$PYTHONPATH"
                fi
                exec /opt/sglang/bin/python "$@"
            ' rsi-training)
        else
            echo "Missing ARM training environment: $RSI_ARM_ENV" >&2
            exit 1
        fi
        # One fresh local Ray runtime, with a private container /tmp and driver.
        export APPTAINERENV_RAY_ADDRESS=local APPTAINERENV_RAY_TMPDIR=/tmp
        [[ ${RSI_GPU_CORES:?Missing GPU component CPU count} =~ ^[1-9][0-9]*$ ]] ||
            { echo 'RSI_GPU_CORES must be a positive integer' >&2; exit 2; }
        [[ ${RSI_GPU_MEM:?Missing GPU component host memory} =~ ^0*([1-9][0-9]*)([kKmMgGtT]?)$ ]] ||
            { echo 'RSI_GPU_MEM must be positive (K/M/G/T or MiB without suffix); whole-node 0 is unsupported' >&2; exit 2; }
        amount=${BASH_REMATCH[1]}
        case ${BASH_REMATCH[2]} in
            [Kk]) shift_bits=10 ;; [Mm]|'') shift_bits=20 ;;
            [Gg]) shift_bits=30 ;; [Tt]) shift_bits=40 ;;
        esac
        max_amount=$(( 9223372036854775807 >> shift_bits ))
        (( ${#amount} <= ${#max_amount} && 10#$amount <= max_amount )) ||
            { echo 'RSI_GPU_MEM exceeds the supported byte range' >&2; exit 2; }
        allocation=$(( 10#$amount << shift_bits ))
        ray_memory=$(( allocation / 4 * 3 ))
        ray_object_store=$(( allocation / 16 ))
        (( ray_memory > 0 && ray_object_store > 0 && ray_memory + ray_object_store < allocation )) ||
            { echo 'Invalid Ray host memory budget' >&2; exit 2; }
        printf -v APPTAINERENV_RAY_OVERRIDE_RESOURCES \
            '{"CPU":%s,"GPU":%s,"memory":%s,"object_store_memory":%s}' \
            "$RSI_GPU_CORES" "$RSI_STAGE_GPUS" "$ray_memory" "$ray_object_store"
        export APPTAINERENV_RAY_OVERRIDE_RESOURCES
        printf 'Helios training Ray budget: step=%s.%s CPU=%s GPU=%s allocation=%s memory_bytes=%s object_store_bytes=%s\n' \
            "$RSI_GPU_COMPONENT" "$SLURM_STEP_ID" "$RSI_GPU_CORES" "$RSI_STAGE_GPUS" "$RSI_GPU_MEM" "$ray_memory" "$ray_object_store"
        ;;
    *) exit 2 ;;
esac
# --containall provides per-invocation /tmp. Avoid writing into the shared ARM env.
export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
export APPTAINERENV_TMPDIR=/tmp APPTAINERENV_XDG_CACHE_HOME=/tmp/cache
export APPTAINERENV_TORCH_EXTENSIONS_DIR=/tmp/torch-extensions APPTAINERENV_TRITON_CACHE_DIR=/tmp/triton
export APPTAINERENV_PREPEND_PATH=/opt/sglang/bin APPTAINERENV_VIRTUAL_ENV=/opt/sglang
argv=("$@")
if [[ -v RSI_KEY_ARG_INDEX ]]; then
    [[ $role == inference && $RSI_KEY_ARG_INDEX =~ ^[1-9][0-9]*$ &&
       ${argv[RSI_KEY_ARG_INDEX-1]:-} == --api-key && ${argv[RSI_KEY_ARG_INDEX]:-} == '[RSI-STEP-KEY]' &&
       -n ${RSI_ARM_API_KEY:-} ]] || { echo 'Invalid managed service key position' >&2; exit 1; }
    argv[RSI_KEY_ARG_INDEX]=$RSI_ARM_API_KEY
    unset RSI_ARM_API_KEY RSI_KEY_ARG_INDEX
fi
apptainer exec "${opts[@]}" --pwd "$container_pwd" "$RSI_ARM_SIF" "${command[@]}" "${argv[@]}"
