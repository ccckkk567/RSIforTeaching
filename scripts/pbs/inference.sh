#!/bin/bash
set -eo pipefail
venv="${WORK:?}/envs/inference"
site="$venv/lib/python3.12/site-packages"
export CUDA_HOME="$site/nvidia/cu13"
export CUDA_PATH="$CUDA_HOME" PATH="$venv/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$site/nvidia/nccl/lib:$site/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export CPATH="$CUDA_HOME/include:$CUDA_HOME/include/cccl${CPATH:+:$CPATH}"
unset PYTHONHOME VIRTUAL_ENV PYTHONPATH
exec "$venv/bin/python" "$@"
