#!/bin/bash -l
set +x
set -eo pipefail
umask 077
if [[ ${CONDA_DEFAULT_ENV:-} == base ]]; then conda deactivate; fi
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
source configs/local/runtime.sh
export PYTHONNOUSERSITE=1
export TMPDIR="$WORK/tmp/${SLURM_JOB_ID:?Run setup in a Slurm job}"
mkdir -p "$WORK/envs" "$TMPDIR"

case "${1:-}" in
world)
    [[ $APPWORLD_ROOT == "$WORK/data/appworld" ]] || { echo "Use WORK/data/appworld for APPWORLD_ROOT" >&2; exit 1; }
    export APPTAINER_CACHEDIR="$WORK/downloads/apptainer"
    export APPTAINER_TMPDIR="$TMPDIR"
    mkdir -p "$APPTAINER_CACHEDIR" "$WORK/containers" "$WORK/envs/appworld" "$APPWORLD_ROOT"
    if [[ ! -f $IMAGE ]]; then
        apptainer pull "$IMAGE" docker://python:3.11-slim-bookworm
    fi
    apptainer exec --cleanenv --containall --no-mount hostfs,bind-paths,cwd \
        --bind "$WORK/envs/appworld:/opt/venv:rw" \
        --bind "$APPWORLD_ROOT:/world:rw" \
        --bind "$PWD/scripts/appworld/prepare.py:/prepare.py:ro" \
        --env APPWORLD_ROOT=/world --env APPWORLD_CACHE=/world/cache \
        --env PIP_CACHE_DIR=/world/cache/pip --pwd /world "$IMAGE" /bin/sh -eu -c '
        if [ -f /opt/venv/pyvenv.cfg ]; then
            minor=$(python3 -c "import sys; print(sys.version_info.minor)")
            grep -q "^version = 3[.]${minor}[.]" /opt/venv/pyvenv.cfg || {
                echo "Worker venv does not match the Python image" >&2
                exit 1
            }
        elif [ -n "$(ls -A /opt/venv)" ]; then
            echo "Refusing to overwrite non-venv /opt/venv" >&2
            exit 1
        else
            python3 -m venv /opt/venv
        fi
        /opt/venv/bin/python -m pip install "appworld==0.1.3.post1"
        /opt/venv/bin/appworld install
        if [ ! -e /world/data ]; then
            /opt/venv/bin/appworld download data --root /world
        fi
        /opt/venv/bin/python /prepare.py
    '
    ;;
control)
    module purge
    module load "$PYTHON_MODULE"
    export PIP_CACHE_DIR="$WORK/downloads/pip"
    export TIKTOKEN_CACHE_DIR="$WORK/data/tiktoken"
    mkdir -p "$PIP_CACHE_DIR" "$TIKTOKEN_CACHE_DIR"
    if [[ -e $CONTROL && ! -f $CONTROL/pyvenv.cfg && -n $(ls -A "$CONTROL") ]]; then
        echo "Refusing to overwrite $CONTROL" >&2
        exit 1
    fi
    if [[ ! -x $CONTROL/bin/python ]]; then
        "${CONTROL_PYTHON:-python3.12}" -m venv "$CONTROL"
    fi
    "$CONTROL/bin/python" -m pip install -e '.[azure,tokenizer]'
    "$CONTROL/bin/python" -c 'import tiktoken; tiktoken.get_encoding("o200k_base")'
    ;;
*) echo "Usage: setup.sbatch world|control" >&2; exit 2 ;;
esac
