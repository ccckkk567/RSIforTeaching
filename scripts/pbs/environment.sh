# Source after defining WORK in the workspace runtime.sh.
export REPO="$WORK/code/RSIforTeaching"
export APPWORLD_ROOT="$WORK/data/appworld" IMAGE="$WORK/containers/python.sif"
export CONTROL="$WORK/envs/teaching" PYTHON_MODULE=python3/3.12.13
export TIKTOKEN_CACHE_DIR="$WORK/data/tiktoken" HF_HOME="$WORK/downloads/huggingface"
export PYTHONNOUSERSITE=1
GPU_MODULES=(apptainer gcc/13.2.0 cmake/3.31.6)
if [[ -n ${PBS_JOBID:-} ]]; then
    export TMPDIR="${PBS_JOBFS:-$WORK/tmp}/$PBS_JOBID"
    mkdir -p "$TMPDIR"
    export APPTAINER_TMPDIR="$TMPDIR" APPTAINER_CACHEDIR="$WORK/downloads/apptainer"
    export XDG_CACHE_HOME="$WORK/downloads/cache" RSI_ORION_JIT_TMP="$TMPDIR"
    export RAY_ADDRESS=local RAY_TMPDIR="$TMPDIR/ray"
fi
