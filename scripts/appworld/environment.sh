# Sourced by both Slurm entry points from the checkout root.
if [[ ${CONDA_DEFAULT_ENV:-} == base ]]; then
    if declare -F conda >/dev/null; then
        conda deactivate
    else
        # Slurm can inherit base's PATH and variables without the Conda shell function.
        if [[ -n ${CONDA_PREFIX:-} ]]; then
            PATH=":$PATH:"
            PATH=${PATH//:"$CONDA_PREFIX/bin":/:}
            PATH=${PATH#:}
            PATH=${PATH%:}
        fi
        unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_PROMPT_MODIFIER
    fi
fi
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
source configs/local/runtime.sh
