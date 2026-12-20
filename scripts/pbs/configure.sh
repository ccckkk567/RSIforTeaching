#!/usr/bin/env bash
# Install the workspace scripts without changing shared shell startup files.
set -euo pipefail
umask 077
: "${WORK:?}" "${ACCOUNT:?}" "${STORAGE:?}"
[[ $WORK == /* && $WORK != *[[:space:]]* ]]
cd "$WORK/code/RSIforTeaching"
mkdir -p configs/local "$WORK"/{scripts,logs,envs,containers,downloads,models,data,outputs,tmp,runtimes}
bin="$WORK/scripts"
for name in submit setup environment download install azure online v3; do
    install -m 700 "scripts/pbs/$name.sh" "$bin/$name.sh"
done
for name in training inference; do
    install -m 700 "scripts/pbs/$name.sh" "$bin/$name-python"
done
if [[ ! -e $bin/runtime.sh ]]; then
    {
        printf 'export WORK=%q ACCOUNT=%q STORAGE=%q\n' "$WORK" "$ACCOUNT" "$STORAGE"
        echo 'source "$WORK/scripts/environment.sh"'
    } > "$bin/runtime.sh"
fi
if [[ ! -e configs/local/runtime.sh ]]; then
    printf 'source %q\n' "$bin/runtime.sh" > configs/local/runtime.sh
fi
if [[ ! -e configs/local/appworld.yaml ]]; then
    cat > configs/local/appworld.yaml <<EOF
output_root: $WORK/outputs
model_paths:
  qwen3.5-0.8B: $WORK/models/Qwen3.5-0.8B
  qwen3.5-4B: $WORK/models/Qwen3.5-4B
student:
  api_url_env: RSI_STUDENT_API_URL
  api_key_env: RSI_STUDENT_API_KEY
inference:
  python: $bin/inference-python
  tp: 1
  bind_host: 127.0.0.1
  readiness: log-and-http
  startup_timeout: 1800
  extra_args: [--attention-backend, triton, --mm-attention-backend, triton_attn]
training:
  slime_path: $WORK/runtimes/slime
  python: $bin/training-python
  nodes: 1
  gpus_per_node: 1
EOF
fi
echo "PBS scripts installed in $bin"
