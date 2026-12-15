#!/usr/bin/env bash
set -eu
umask 077
: "${WORK:?missing WORK}" "${REPO:?missing REPO}" "${IMAGE:?missing IMAGE}"
: "${APPWORLD_ROOT:?missing APPWORLD_ROOT}" "${1:?missing trial directory}"
[[ $# == 1 && $1 == /* ]]
exec apptainer exec --cleanenv --containall --no-mount hostfs,bind-paths,cwd \
    --bind "$WORK/envs/appworld:/opt/venv:ro" \
    --bind "$APPWORLD_ROOT/data:/world/data:ro" \
    --bind "$REPO/scripts/appworld/worker.py:/worker.py:ro" \
    --bind "$1:/world/experiments/outputs:rw" \
    --env APPWORLD_ROOT=/world --env APPWORLD_CACHE=/tmp/appworld \
    --pwd /tmp "$IMAGE" /opt/venv/bin/python -I -u /worker.py
