#!/bin/bash -l
set +x
set -eo pipefail
umask 077
source scripts/appworld/environment.sh
method=$1
target=$2
shift 2
cd "$REPO"
export ALFWORLD_DATA="${ALFWORLD_DATA:-$WORK/data/alfworld}"
export TIKTOKEN_CACHE_DIR="$WORK/data/tiktoken" TMPDIR="$WORK/tmp/${SLURM_JOB_ID:?}"
export PYTHONNOUSERSITE=1 PYTHONPATH="$REPO/src" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
mkdir -p "$TMPDIR" "$TIKTOKEN_CACHE_DIR"
if [[ -n ${PYTHON_MODULE:-} ]]; then
    module purge
    module load "$PYTHON_MODULE"
fi
unset AZURE_OPENAI_API_KEY TINKER_API_KEY
case "$target" in
    alf08|alf4|alfworld|manifests|download)
        bench=alfworld
        CONTROL=${ALF_CONTROL:-$WORK/envs/alfworld} ;;
    app08|app4|appworld|all) bench=appworld ;;
    *) exit 2 ;;
esac
python="$CONTROL/bin/python"
cli=("$python" -u -m rsiforteaching.cli)
root="$WORK/outputs/rsi-v1.2"
if [[ $method == collect ]]; then
    exec "${cli[@]}" collect --root "$root" --out "$root/results"
fi
if [[ $method == prepare ]]; then
    if (( ${#GPU_MODULES[@]} )); then module load "${GPU_MODULES[@]}"; fi
    if [[ ! -x $python ]]; then "${CONTROL_PYTHON:-python3.12}" -m venv "$CONTROL"; fi
    [[ -f $CONTROL/pyvenv.cfg ]]
    if ! "$python" -c 'import alfworld, transformers, openai, tiktoken, pydantic, jinja2
from packaging.version import Version
assert pydantic.VERSION.startswith("2.") and Version(jinja2.__version__) >= Version("3.1.6")'; then
        "$python" -m pip install -e '.[azure,alfworld,tokenizer]'
    fi
    "$python" -c 'import tiktoken; tiktoken.get_encoding("o200k_base")'
    if [[ $target == download ]]; then
        mkdir -p "$ALFWORLD_DATA"
        for item in 0.2.2/json_2.1.1_json.zip 0.4.0/json_2.1.2_tw-pddl.zip; do
            curl -fL --retry 3 "https://github.com/alfworld/alfworld/releases/download/$item" -o "$TMPDIR/games.zip"
            unzip -nq "$TMPDIR/games.zip" -d "$ALFWORLD_DATA"
        done
    fi
    exec "$python" scripts/setup/prepare_alfworld_formal.py "$ALFWORLD_DATA/json_2.1.1" \
        "$WORK/data/rsiforteaching/v1.2/alfworld"
fi

student=qwen3.5-4B
if [[ $target == alf08 || $target == app08 ]]; then student=qwen3.5-0.8B; fi
local_yaml="$TMPDIR/local.yaml"
"$python" scripts/orion/local_settings.py "$bench" "$root" "$local_yaml"
args=(--config "configs/experiments/$bench-formal.yaml" --local "$local_yaml" --student "$student" --seed 42)
export XDG_CACHE_HOME="$WORK/downloads/cache" HF_HOME="$WORK/downloads/huggingface"
export RAY_ADDRESS=local RAY_TMPDIR="/tmp/ray-$SLURM_JOB_ID"
mkdir -p "$RAY_TMPDIR" "$XDG_CACHE_HOME"
if [[ $method == expert || $method == expert_sft ]]; then
    [[ ${1:-} == json_schema ]] || { echo "Missing Expert format" >&2; exit 2; }
    expert_log="$WORK/logs/rsi-v1.2/$1"
    expert_args=("${args[@]}" --expert-format "$1")
    shift
    source_dir=$("${cli[@]}" expert-path "${expert_args[@]}")
fi
if [[ $method == expert ]]; then
    n=${SLURM_ARRAY_TASK_ID:?}
    exec 8>"$expert_log/$bench-$n.lock"
    flock -n 8 || { echo "Collection already active" >&2; exit 1; }
    printf -v report '%s/round_%03d/collection.json' "$source_dir" "$n"
    if [[ ! -s $report ]]; then
        "$python" scripts/orion/azure_key.py collect-expert "${expert_args[@]}" --round "$n"
    fi
    echo "$report" > "$expert_log/$bench-$n.ready"
    exit 0
fi
if (( ${#GPU_MODULES[@]} )); then module load "${GPU_MODULES[@]}"; fi
export RSI_ORION_JIT_TMP="$TMPDIR"
export SGLANG_CACHE_DIR="$XDG_CACHE_HOME/sglang"
export SGLANG_JIT_CACHE_DIR="$SGLANG_CACHE_DIR/jit"
mkdir -p "$SGLANG_JIT_CACHE_DIR"
if [[ $method != base ]]; then
    base=$("${cli[@]}" path "${args[@]}" --method base)
    if [[ $method == expert_sft ]]; then
        args+=(--expert-root "$source_dir")
    fi
    args+=(--shared-r0 "$base")
fi
args+=(--method "$method")
run=$("${cli[@]}" path "${args[@]}")
echo "Run $run"
exec 8>"$WORK/logs/rsi-v1.2/$target-$method.lock"
flock -n 8 || { echo "Run already active" >&2; exit 1; }
RSI_STUDENT_API_URL=$("$python" -c '
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(f"http://127.0.0.1:{sock.getsockname()[1]}/v1")
')
RSI_STUDENT_API_KEY=$("$python" -c 'import secrets; print(secrets.token_hex(32))')
export RSI_STUDENT_API_URL RSI_STUDENT_API_KEY
if [[ $method == ours || $method == static_teaching ]]; then
    exec "$python" scripts/orion/azure_key.py run "${args[@]}" "$@"
fi
exec "${cli[@]}" run "${args[@]}" "$@"
