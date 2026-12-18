#!/bin/bash -l
# Submit from the workspace scripts directory, or run within a PBS allocation.
set -eo pipefail
umask 077
unset AZURE_OPENAI_API_KEY OPENAI_API_KEY TINKER_API_KEY HF_TOKEN
if [[ ${1:-} == analysis ]]; then
    case "${PBS_QUEUE:-}" in
        analysis|analysis-exec) ;;
        *) echo "analysis is ARE-only. Run bash azure.sh inside the allocated ARE session." >&2; exit 2 ;;
    esac
fi
if [[ -z ${PBS_JOBID:-} ]]; then
    source "$(dirname "$0")/runtime.sh"
    cd "$WORK/logs"
    export TMPDIR="$WORK/tmp"
    queue=${1:-}
    case "$queue" in
        copyq) resources=ncpus=1,mem=4GB ;;
        gpuhopper) resources=ncpus=12,ngpus=1,mem=48GB ;;
        *) echo "Usage: bash azure.sh copyq|gpuhopper, or bash azure.sh inside a PBS allocation" >&2; exit 2 ;;
    esac
    id=$(qsub -P "$ACCOUNT" -q "$queue" -N azure -j oe -S /bin/bash \
        -l "$resources,walltime=00:05:00,storage=$STORAGE" -v "WORK=$WORK" "$WORK/scripts/azure.sh")
    echo "azure $queue $id" | tee -a jobs.log
    exit 0
fi

if [[ -z ${WORK:-} ]]; then
    source "$(dirname "$0")/runtime.sh"
else
    source "$WORK/scripts/runtime.sh"
fi
echo "Job $PBS_JOBID queue ${PBS_QUEUE:-unknown} host $(hostname)"
module load "$PYTHON_MODULE"
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
cd "$REPO"
export PYTHONDONTWRITEBYTECODE=1
timeout 60 "$CONTROL/bin/python" -u - <<'PY'
import socket
from urllib.parse import urlsplit

import httpx
from rsiforteaching.config import load_config

config = load_config("configs/experiments/appworld-v2.yaml", method="ours",
                     local="configs/local/appworld.yaml")
url = config["teacher"]["base_url"].rstrip("/") + "/responses"
target = urlsplit(url)
if target.scheme != "https" or not target.hostname or target.username or target.query:
    raise SystemExit("Unexpected Azure endpoint")
print("Endpoint", target.hostname, target.path)
try:
    socket.getaddrinfo(target.hostname, 443, type=socket.SOCK_STREAM)
    print("DNS OK")
except OSError as exc:
    print("Local DNS failed", exc.errno)

# GET without credentials or a body cannot create a Responses generation.
try:
    with httpx.stream("GET", url, timeout=12, follow_redirects=False) as response:
        print("TLS OK, HTTP", response.status_code)
        print("Azure request ID present", any(
            h in response.headers for h in ("apim-request-id", "x-ms-request-id", "x-request-id")))
        if response.status_code == 403:
            print("Access denied. Check endpoint network policy and permissions.")
        elif response.status_code in (404, 405):
            print("HTTPS reachable. GET route unavailable or method unsupported.")
        elif response.status_code == 401:
            print("Authentication required as expected.")
        else:
            print("Review HTTP status before using the endpoint.")
except httpx.HTTPError as exc:
    print("HTTPS failed", type(exc).__name__, type(exc.__cause__).__name__)
    raise SystemExit(1)
PY
