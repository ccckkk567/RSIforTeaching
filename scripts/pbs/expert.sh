#!/bin/bash -l
set -eo pipefail
umask 077
if [[ -z ${PBS_JOBID:-} ]]; then
    source "$(dirname "$0")/runtime.sh"
    case ${1:-} in
        0.8B) name=expert08; hours=02 ;;
        4B) name=expert4; hours=04 ;;
        *) echo "Usage: bash expert.sh 0.8B|4B" >&2; exit 2 ;;
    esac
    cd "$WORK/logs"
    export TMPDIR="$WORK/tmp"
    id=$(qsub -P "$ACCOUNT" -q gpuhopper -N "$name" -j oe -S /bin/bash \
        -l "ncpus=12,ngpus=1,mem=90GB,jobfs=100GB,walltime=$hours:00:00,storage=$STORAGE" \
        -v "WORK=$WORK,STUDENT=qwen3.5-$1" "$WORK/scripts/expert.sh")
    echo "expert_sft $1 R1 $id" | tee -a jobs.log
    exit 0
fi
source "${WORK:?}/scripts/runtime.sh"
cd "$REPO"
exec 9>"$WORK/logs/$STUDENT-expert.lock"
flock -n 9 || exit 1
unset PYTHONHOME VIRTUAL_ENV PYTHONPATH RSI_GADI_AZURE_DIR AZURE_OPENAI_API_KEY OPENAI_API_KEY
module purge
module load "$PYTHON_MODULE" "${GPU_MODULES[@]}"
export PYTHONPATH="$REPO/src" HF_HUB_OFFLINE=1
export TMPDIR="${PBS_JOBFS:?}" RAY_TMPDIR="$PBS_JOBFS/r"
py="$CONTROL/bin/python"
RSI_STUDENT_API_URL=$("$py" -c 'import socket
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    print(f"http://127.0.0.1:{s.getsockname()[1]}/v1")')
RSI_STUDENT_API_KEY=$("$py" -c 'import secrets; print(secrets.token_hex(32))')
export RSI_STUDENT_API_URL RSI_STUDENT_API_KEY
cli=("$py" -u -m rsiforteaching.cli)
args=(--config configs/experiments/appworld-v2.yaml --local configs/local/appworld.yaml
      --student "$STUDENT" --seed 42 --method expert_sft)
expert=$("${cli[@]}" expert-path "${args[@]}" --expert-format json_schema)
round=${EXPERT_ROUND:-1}
[[ $round =~ ^[123]$ ]]
test -s "$expert/round_00$round/collection.json"
if [[ $round != 1 ]]; then
    run=$("${cli[@]}" path "${args[@]}")
    "$py" - "$run" "$round" <<'PY'
import sys
from pathlib import Path
from rsiforteaching.state import read

root, n = Path(sys.argv[1]), int(sys.argv[2])
state = read(root / "state.json")
if state["round"] != n or state["stage"] == "done":
    raise SystemExit(f"Expected R{n}, found {state['round']} {state['stage']} in {root}")
PY
fi
echo "$PBS_JOBID $STUDENT Expert SFT R$round"
exec "${cli[@]}" run "${args[@]}" --expert-root "$expert" --skip-r0 --through-round "$round" --resume-if-exists
