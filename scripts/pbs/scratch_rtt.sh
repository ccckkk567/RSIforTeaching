#!/bin/bash -l
# Run once from azuretest. Each invocation submits one short gpuhopper job.
set -eo pipefail
umask 077
source /scratch/wd09/sy3812/accept/scripts/runtime.sh
module load "$PYTHON_MODULE"
test "$ACCOUNT" = ba54 && test "$STORAGE" = scratch/wd09 || exit 1
cd "$WORK/logs"
if [[ -n ${PBS_JOBID:-} ]]; then
    exec "$CONTROL/bin/python" -Bu "$REPO/scripts/pbs/scratch_rtt.py" client "${RTT_DIR:?}"
fi
[[ $(hostname -s) == azuretest ]] || exit 1
queue=$(qstat -u "$USER")
if grep -qw scratchrtt <<< "$queue"; then
    echo "Existing scratchrtt job found. Check qstat before retrying." >&2
    exit 1
fi
export TMPDIR="$WORK/tmp"
RTT_DIR=$(mktemp -d "$WORK/tmp/rtt.XXXXXXXX")
id=$(qsub -P "$ACCOUNT" -q gpuhopper -N scratchrtt -j oe -S /bin/bash \
    -l "ncpus=12,ngpus=1,mem=48GB,walltime=00:05:00,storage=$STORAGE" \
    -v "RTT_DIR=$RTT_DIR" "$REPO/scripts/pbs/scratch_rtt.sh")
echo "scratchrtt $id $RTT_DIR" | tee -a jobs.log
exec "$CONTROL/bin/python" -Bu "$REPO/scripts/pbs/scratch_rtt.py" server "$RTT_DIR"
