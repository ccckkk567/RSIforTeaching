#!/bin/bash
#SBATCH --job-name=rsi-awarm
#SBATCH --partition=plgrid-gpu-gh200
#SBATCH --account=plggdvps01-gpu-gh200
#SBATCH --qos=lip
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
# Submit from the checkout after sourcing configs/local/runtime.sh.
cd "${SLURM_SUBMIT_DIR:?}"
export RSI_GROUP=${RSI_GROUP:-/net/storage/pr3/plgrid/plggdvps/plgrunqilin/fat01/RSIforTeaching}
export IMAGE=${RSI_ARM_SIF:-$RSI_DATA/containers/sglang-v0.5.21-arm64.sif}
ARM_WORLD="$RSI_GROUP/appworld-arm"
mkdir -p "$ARM_WORLD"
temp=$(mktemp -d /tmp/rsi-aw.XXXXXXXX)
trap 'rm -rf -- "$temp"' EXIT
export UV_CACHE_DIR="$temp/cache" UV_PYTHON_INSTALL_DIR="$temp/python" UV_PYTHON_BIN_DIR="$temp/bin" UV_SYSTEM_CERTS=true
uv="$RSI_GROUP/webshop-arm-base/uv"
"$uv" python install 3.11.18
mkdir -p "$temp/envs" "$temp/trial"
mv "$temp/python/cpython-3.11.18-linux-aarch64-gnu" "$temp/envs/appworld"
py="$temp/envs/appworld/bin/python3.11"
[[ -e "$temp/envs/appworld/bin/python" ]] || ln -s python3.11 "$temp/envs/appworld/bin/python"
"$py" -I -c 'import sys,importlib.metadata as m
for d in m.distributions(path=[sys.argv[1]]):
 print(d.name+"=="+d.version)' "$WORK/envs/appworld/lib/python3.11/site-packages" > "$temp/packages.txt"
"$uv" pip install --python "$py" --target "$temp/envs/appworld/lib/python3.11/site-packages" --no-deps -r "$temp/packages.txt"
APPWORLD_CACHE="$temp/awcache" "$py" -I -c 'from appworld.install import install_package; install_package()'
export WORK="$temp" REPO="$PWD"
bash scripts/appworld/worker.sh "$temp/trial" <<'END' > "$temp/result"
{"op":"start","task_id":"82e2fac_1","trial":"check","max_steps":5,"command_timeout_sec":30,"output_chars":2000}
{"op":"step","code":"print(1+1)"}
{"op":"evaluate","counts":true}
{"op":"close"}
END
"$py" -I -c 'import sys,json
r=list(map(json.loads,sys.stdin))
assert [x["op"] for x in r]==["start","step","evaluate","close"] and not r[1]["execution_error"]
print("worker verified",r[2])' < "$temp/result"
tar -C "$temp" -czf "$ARM_WORLD/worker-$SLURM_JOB_ID.tar.gz" envs/appworld
cp "$temp/packages.txt" "$ARM_WORLD/packages-$SLURM_JOB_ID.txt"
echo "Verified worker archive: $ARM_WORLD/worker-$SLURM_JOB_ID.tar.gz"
