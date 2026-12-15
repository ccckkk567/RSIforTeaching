#!/usr/bin/env bash
set -euo pipefail
interpreter=$1
if [[ $interpreter == /*/bin/python* ]]; then export PATH="${interpreter%/*}:$PATH"; fi
shift
if [[ -n ${RSI_ORION_JIT_TMP:-} ]]; then
    source "$(dirname "$0")/../orion/cudart.sh"
fi
exec "$interpreter" -m sglang.launch_server "$@" --reasoning-parser qwen3 --tool-call-parser qwen3_coder
