#!/usr/bin/env bash
# Run once inside an ARM allocation. Keep the native builds off the login node.
set -euo pipefail
umask 077
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
source "$repo/scripts/helios/arm-modules.sh"
export RSI_DATA=${RSI_DATA:-/net/scratch/hscra/plgrid/plgrunqilin/fat01}
venv=${RSI_CONTROLLER_VENV:-$RSI_DATA/env/rsiforteaching-alfworld-arm64}
build_root="$RSI_DATA/build/alfworld-controller-arm64"
wheels="$build_root/wheels-cp312"
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-/net/storage/pr3/plgrid/plggdvps/plgrunqilin/fat01/RSIforTeaching/cache/pip-arm64}
unset PYTHONPATH PYTHONHOME
command -v python3 >/dev/null
python3 -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Select ARM Python 3.12 using RSI_ARM_PYTHON_MODULE")'
mkdir -p -- "$(dirname "$venv")" "$wheels"
python3 -m venv "$venv"
source "$venv/bin/activate"
work=$(mktemp -d "$build_root/build.XXXXXXXX")
export TMPDIR="$work/tmp"
mkdir "$TMPDIR"
constraints="$repo/scripts/helios/alfworld-arm-constraints.txt"
module list 2>&1
python -V
shopt -s nullglob
build_wheel() {
    local project=$1 version=$2 patch_file=$3 prefix=$4
    local matches=("$wheels"/"$prefix"-"$version"-*.whl)
    if (( ${#matches[@]} == 1 )); then return; fi
    # Fetch the published source directly. Fast Downward's metadata hook compiles it.
    local url
    url=$(python - "$project" "$version" <<'PY'
import json, sys, urllib.request
name, version = sys.argv[1:]
with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json") as response:
    files = json.load(response)["urls"]
print(next(f["url"] for f in files if f["packagetype"] == "sdist"))
PY
)
    local src="$work/$project"
    mkdir "$src"
    curl -fsSL --retry 3 "$url" -o "$work/$project.tar.gz"
    tar -xzf "$work/$project.tar.gz" --strip-components=1 -C "$src"
    patch --batch -d "$src" -p1 < "$repo/scripts/setup/patches/$patch_file"
    python -m pip wheel --no-deps "$src" -w "$wheels"
}
build_wheel fast-downward-textworld 20.6.4 fast-downward-20.6.4-build.patch fast_downward_textworld
build_wheel textworld 1.6.2 textworld-1.6.2-pddl-install.patch textworld
python -m pip install -c "$constraints" "$wheels"/fast_downward_textworld-20.6.4-*.whl "$wheels"/textworld-1.6.2-*.whl
python -m pip install -c "$constraints" -e "$repo[teacher,tokenizer,tracking,alfworld]"
python -m pip list | grep -Ei '^(alfworld|textworld|fast-downward-textworld|fast_downward_textworld|tinker|torch|transformers|swanlab) '
rm -rf -- "$work"
