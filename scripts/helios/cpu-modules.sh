# Sourced by CPU-side launchers before using the SCRATCH Python venv.
if ! type module >/dev/null 2>&1; then
    for init in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh; do
        if [[ -r $init ]]; then source "$init"; break; fi
    done
fi
module load GCCcore/13.3.0 Python/3.12.3
