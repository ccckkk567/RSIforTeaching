#!/usr/bin/env bash
set -euo pipefail
: "${1:?Pass an experiment YAML file}"
: "${2:?Pass a machine-local YAML file}"
config=$1
local_config=$2
shift 2
exec rsiforteaching run --config "$config" --local "$local_config" "$@"
