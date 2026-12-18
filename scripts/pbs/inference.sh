#!/bin/bash
set -eo pipefail
umask 077
: "${WORK:?}" "${PBS_JOBID:?}" "${TMPDIR:?}"
mkdir -p "$TMPDIR/inference" "$TMPDIR/cache"
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_HF_HOME="$HF_HOME"
export APPTAINERENV_XDG_CACHE_HOME="$TMPDIR/cache"
export APPTAINERENV_PYTHONNOUSERSITE=1
if [[ -v CUDA_VISIBLE_DEVICES ]]; then export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"; fi
exec apptainer exec --nv --cleanenv --home "$TMPDIR/inference:/home/rsi" \
    --bind "$WORK:$WORK" --bind "$TMPDIR:$TMPDIR" --pwd /sgl-workspace/sglang \
    "$WORK/containers/sglang.sif" /opt/sglang/bin/python "$@"
