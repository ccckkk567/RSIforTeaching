#!/usr/bin/env bash
set -euo pipefail
interpreter=$1
shift
exec "$interpreter" -m sglang.launch_server "$@" --reasoning-parser qwen3 --tool-call-parser qwen3_coder
