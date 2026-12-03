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
trap 'rm -rf -- "$gpu_home" || echo "Could not clean GPU HOME: $gpu_home" >&2' EXIT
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
bind_dir "$RSI_REPO/benchmark_data" ro
bind_dir "$RSI_OUTPUT_ROOT" rw
if [[ $RSI_MODEL == "$RSI_DATA/models/hfhub/"* ]]; then bind_dir "$RSI_DATA/models/hfhub" ro
else bind_dir "$RSI_MODEL" ro; fi
case $role in
    inference) ;;
    training)
        if [[ -d $RSI_ARM_ENV ]]; then
            bind_dir "$RSI_SLIME" ro
            bind_dir "$RSI_MEGATRON" ro
            opts+=(--bind "$RSI_ARM_ENV:/opt/sglang:ro")
            export APPTAINERENV_PYTHONPATH="$RSI_SLIME:$RSI_MEGATRON"
        elif [[ $RSI_ARM_ENV == *.img && -f $RSI_ARM_ENV && -r $RSI_ARM_ENV ]]; then
            opts+=(--mount "type=bind,src=$RSI_ARM_ENV,dst=/opt/sglang,image-src=/env,ro")
            container_pwd=/opt/sglang/rsi-src/slime
            export APPTAINERENV_PYTHONPATH="$container_pwd"
            command=(/bin/sh -c '
                export LD_LIBRARY_PATH="/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                exec /opt/sglang/bin/python "$@"
            ' rsi-training)
        else
            echo "Missing ARM training environment: $RSI_ARM_ENV" >&2
            exit 1
        fi
        # One fresh local Ray runtime, with a private container /tmp and driver.
        export APPTAINERENV_RAY_ADDRESS=local APPTAINERENV_RAY_TMPDIR=/tmp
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
