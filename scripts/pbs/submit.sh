#!/usr/bin/env bash
# PBS writes each job's stdout/stderr under logs/.
set -euo pipefail
umask 077
source "$(dirname "$0")/runtime.sh"
cd "$WORK/logs"
export TMPDIR="$WORK/tmp"
job="$WORK/scripts/setup.sh"
common=(-P "$ACCOUNT" -l "storage=$STORAGE" -j oe -S /bin/bash)

submit() {
    local part=$1 mode=$2 dep=() id
    local cpu=4 mem=16GB time=02:00:00
    local disk=()
    if [[ $part == training || $part == inference ]]; then
        cpu=8; mem=32GB; time=04:00:00
        disk=(-l jobfs=200GB)
    fi
    if [[ $mode != install ]]; then
        id=$(qsub "${common[@]}" -N "$part" -q copyq -l ncpus=1,mem=8GB,walltime=06:00:00 \
            -v "WORK=$WORK,PART=$part,STEP=download" "$job")
        echo "$part download $id" | tee -a jobs.log
        [[ $mode != download ]] || return 0
        dep=(-W "depend=afterok:$id")
    fi
    id=$(qsub "${common[@]}" "${dep[@]}" "${disk[@]}" -N "$part" -q normal \
        -l "ncpus=$cpu,mem=$mem,walltime=$time" -v "WORK=$WORK,PART=$part,STEP=install" "$job")
    echo "$part install $id" | tee -a jobs.log
}

case ${2:-both} in both|download|install) ;; *) exit 2 ;; esac
case ${1:-} in
    all) for part in appworld models inference training; do submit "$part" "${2:-both}"; done ;;
    appworld|models|inference|training) submit "$1" "${2:-both}" ;;
    *) echo "Usage: bash submit.sh all|appworld|models|inference|training [download|install]" >&2; exit 2 ;;
esac
