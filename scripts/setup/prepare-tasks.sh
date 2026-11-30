#!/usr/bin/env bash
set -euo pipefail
: "${1:?Pass a Harbor registry dataset name@version}"
: "${2:?Pass the destination directory}"
exec harbor datasets download "$1" --export --output-dir "$2"
