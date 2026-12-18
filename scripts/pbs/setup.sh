#!/bin/bash -l
set -eo pipefail
umask 077
: "${PBS_JOBID:?Submit via PBS}" "${WORK:?}" "${PART:?}" "${STEP:?}"
source "$WORK/scripts/runtime.sh"
cd "$REPO"
exec 9>"$WORK/logs/$PART.lock"
flock -n 9 || { echo "$PART setup already active" >&2; exit 1; }
echo "$PBS_JOBID $PART $STEP"
unset PYTHONHOME VIRTUAL_ENV PYTHONPATH
module purge
module load "$PYTHON_MODULE" apptainer
unset PYTHONPATH
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
cache="$WORK/downloads/$PART"
mkdir -p "$cache" "$TIKTOKEN_CACHE_DIR"
# Layer extraction and environment builds can exceed the node-local default.
export TMPDIR="$WORK/tmp/$PBS_JOBID"
mkdir -p "$TMPDIR"
export APPTAINER_TMPDIR="$TMPDIR"
engine=(sglang==1.0.0 'cuda-toolkit[nvcc,cccl]==13.0.3' ninja packaging)
worker=appworld==0.1.3.post1
if [[ $STEP == download ]]; then
    source "$WORK/scripts/download.sh"
elif [[ $STEP == install ]]; then
    export PIP_NO_INDEX=1 HF_HUB_OFFLINE=1
    source "$WORK/scripts/install.sh"
else
    exit 2
fi
echo "Completed $PART $STEP"
