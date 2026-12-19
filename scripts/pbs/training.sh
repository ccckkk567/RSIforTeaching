#!/bin/bash
set -eo pipefail
umask 077
: "${WORK:?}" "${PBS_JOBID:?}" "${REPO:?}" "${RAY_TMPDIR:?}"
slime="$WORK/runtimes/slime"
mkdir -p "$TMPDIR/home" "$RAY_TMPDIR"
# Keep Ray's Unix socket paths under 108 bytes while retaining per-segment jobfs.
export APPTAINERENV_RAY_TMPDIR=/rsi-ray APPTAINERENV_RAY_ADDRESS=local
export APPTAINERENV_HF_HOME="$HF_HOME" APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_PYTHONNOUSERSITE=1
if [[ -v CUDA_VISIBLE_DEVICES ]]; then export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"; fi
exec apptainer exec --nv --cleanenv --home "$TMPDIR/home:/home/rsi" \
    --bind "$WORK:$WORK" --bind "$TMPDIR:$TMPDIR" \
    --bind "$RAY_TMPDIR:$APPTAINERENV_RAY_TMPDIR" --pwd "$slime" \
    "$WORK/containers/slime.sif" /bin/bash -ec '
        source /opt/slime/cuda-compat.sh
        export PYTHONPATH="$1/src:$2${PYTHONPATH:+:$PYTHONPATH}"
        shift 2
        exec /opt/sglang/bin/python "$@"
    ' training "$REPO" "$slime" "$@"
