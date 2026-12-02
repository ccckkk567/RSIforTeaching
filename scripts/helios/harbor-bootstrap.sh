#!/usr/bin/env bash
set -e
export HOME=/root WORKDIR="${1:-/app}" HARBOR_STAGING=/staging/env_files
shift
export DEBIAN_FRONTEND=noninteractive TMUX_TMPDIR="${TMUX_TMPDIR:-/tmp/.runtime-tmux}"
mkdir -p -- "$HOME" "$WORKDIR" "$TMUX_TMPDIR"

wheels=/opt/rsi-harbor-wheelhouse
venv=/opt/harbor-server
export HARBOR_PYTHON="$venv/bin/python3"
if [[ ! -f "$venv/.rsi-runtime-ready" ]]; then
    sys_python=/usr/bin/python3
    [[ -x $sys_python ]] || sys_python=$(command -v python3)
    echo "[runtime] Installing Harbor control service from $wheels" >&2
    "$sys_python" -m venv --without-pip "$venv"
    pip_version=$(sed -n 's/^pip==//p' "$wheels/requirements.txt")
    PYTHONPATH="$wheels/pip-$pip_version-py3-none-any.whl" PIP_CONFIG_FILE=/dev/null \
        "$HARBOR_PYTHON" -m pip --isolated --disable-pip-version-check install \
        --no-index --find-links "$wheels" --only-binary=:all: --no-cache-dir --ignore-installed \
        -r "$wheels/requirements.txt"
    touch "$venv/.rsi-runtime-ready"
fi

if [[ -f "$HARBOR_STAGING/setup.sh" ]]; then
    source "$HARBOR_STAGING/setup.sh"
fi
exec "$HARBOR_PYTHON" "$@"
