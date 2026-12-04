#!/bin/bash
# Run inside the writable ext3 image mounted at the base venv's original prefix.
set -euo pipefail
umask 077
env_dir=/opt/sglang
build=$env_dir/.build
src=$env_dir/rsi-src
export HOME=$build/home TMPDIR=$build/tmp TMP=$build/tmp TEMP=$build/tmp
export XDG_CACHE_HOME=$build/cache CUDA_CACHE_PATH=$build/cuda-cache
export TORCH_EXTENSIONS_DIR=$build/torch-extensions TRITON_CACHE_DIR=$build/triton
export CARGO_HOME=$build/cargo RUSTUP_HOME=$build/rustup CARGO_BUILD_JOBS=4
export MAX_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=4 MAKEFLAGS=-j4 NVTE_BUILD_THREADS_PER_JOB=1
export PATH="$env_dir/bin:$CARGO_HOME/bin:$PATH" VIRTUAL_ENV=$env_dir
export TORCH_CUDA_ARCH_LIST=9.0 NVTE_CUDA_ARCHS=90
export LD_LIBRARY_PATH="$env_dir/lib/python3.12/site-packages/nvidia/nccl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_CACHE_DIR=$build/pip-cache
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$src"
cd "$build"
for name in slime Megatron-LM; do
    cp -a --no-preserve=ownership "/mnt/$name" "$src/"
done
py=$env_dir/bin/python
pip=("$py" -m pip)
export PIP_CONSTRAINT=$env_dir/rsi-constraints.txt
"$py" - <<'PY' > "$PIP_CONSTRAINT"
from importlib import metadata

for name in ("torch", "torchvision", "torchaudio", "cuda-python", "cuda-bindings",
             "sglang", "sglang-kernel", "sgl-kernel", "sgl-deep-gemm", "transformers",
             "tokenizers", "triton", "flashinfer-python", "flashinfer-cubin"):
    try:
        print(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        pass
print("setuptools>=80,<82")
print("pyarrow==25.0.1")
print("numpy==2.3.5")
print("scipy==1.18.1")
print("straw-queue==0.1.8")
PY
sglang_version=$("$py" -c 'from importlib.metadata import version; print(version("sglang"))')
requirements=$env_dir/rsi-slime-requirements.txt
{
    echo '# sunabako excluded from the ARM SFT environment'
    sed '/^[[:space:]]*sunabako\([[:space:]<>=!~;#].*\)\?$/Id' "$src/slime/requirements.txt"
} > "$requirements"

echo 'Installing build tools, Rust and Straw Queue'
"${pip[@]}" install 'setuptools>=80,<82' wheel packaging ninja cmake pybind11 scikit-build-core
curl -fsSL --retry 3 https://sh.rustup.rs -o rustup-init.sh
sh rustup-init.sh -y --profile minimal --default-toolchain stable --no-modify-path
"${pip[@]}" install --no-binary=straw-queue straw-queue==0.1.8
"${pip[@]}" install -r "$requirements" "sglang==$sglang_version" \
    numpy==2.3.5 scipy==1.18.1 pyarrow==25.0.1 'kernels<0.15.0'
"${pip[@]}" install flash-linear-attention==0.5.2 tilelang==0.1.12
"${pip[@]}" install --no-deps flash-attn-3==3.0.0 --index-url https://download.pytorch.org/whl/cu130

echo 'Building Transformer Engine, Apex and torch_memory_saver'
"${pip[@]}" uninstall -y transformer-engine transformer-engine-cu12 transformer-engine-cu13 transformer-engine-torch
NVTE_WITH_NCCL_EP=0 "${pip[@]}" install --no-build-isolation 'transformer_engine[pytorch,core_cu13]==2.18.0'
NVCC_APPEND_FLAGS='--threads 1' "${pip[@]}" install --no-build-isolation \
    --config-settings '--build-option=--cpp_ext --cuda_ext --parallel 4' \
    git+https://github.com/NVIDIA/apex.git@10417aceddd7d5d05d7cbf7b0fc2daad1105f8b4
TMS_CUDA_MAJOR=13 "${pip[@]}" install --force-reinstall --no-deps --no-build-isolation \
    git+https://github.com/zhuzilin/torch_memory_saver.git@bdab8c55f490a00a746ec34e301391617f5ca878
"${pip[@]}" install --no-deps nvidia-resiliency-ext==0.7.0

echo 'Installing the patched Megatron source and Slime'
"${pip[@]}" install --no-build-isolation "$src/Megatron-LM"
# Megatron declares the extension optional. A usable training image needs it.
compgen -G "$env_dir/lib/python3.12/site-packages/megatron/core/datasets/helpers_cpp*.so" >/dev/null ||
    { echo 'Megatron native dataset helper missing after installation' >&2; exit 1; }
"${pip[@]}" install --no-deps --no-build-isolation -e "$src/slime"
"${pip[@]}" install --no-deps --force-reinstall nvidia-nccl-cu13==2.30.7

echo 'Recording installed versions'
"${pip[@]}" freeze --all > "$env_dir/requirements-installed.txt"
"$py" - <<'PY' > "$env_dir/rsi-build-metadata.json"
import json
import platform
import subprocess
from datetime import datetime, timezone

def revision(name):
    return subprocess.check_output(
        ["git", "-c", f"safe.directory=/mnt/{name}", "-C", f"/mnt/{name}", "rev-parse", "HEAD"],
        text=True,
    ).strip()

print(json.dumps({
    "built_at": datetime.now(timezone.utc).isoformat(),
    "base_sif": "sglang-v0.5.21-arm64.sif",
    "architecture": platform.machine(),
    "python": platform.python_version(),
    "slime_revision": revision("slime"),
    "megatron_revision": revision("Megatron-LM"),
    "excluded": ["sunabako"],
}, indent=2))
PY
cd "$env_dir"
rm -rf -- "$build"
