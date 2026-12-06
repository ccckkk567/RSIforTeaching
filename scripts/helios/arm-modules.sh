# Sourced by the ARM installer and batch controller.
[[ $(uname -m) == aarch64 ]] || { echo 'Expected a GH200 ARM host' >&2; return 1; }
if ! type module >/dev/null 2>&1; then
    for init in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh; do
        if [[ -r $init ]]; then source "$init"; break; fi
    done
fi
module load ML-bundle/25.10
if [[ -n ${RSI_ARM_PYTHON_MODULE:-} ]]; then module load "$RSI_ARM_PYTHON_MODULE"; fi
