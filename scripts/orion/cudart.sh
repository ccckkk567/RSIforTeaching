# Sourced only by the inference process. Query the actual launcher, which
# sets CUDA_HOME inside the inference venv independently of the controller.
cuda_root=$("$interpreter" -c '
import os, sysconfig
print(os.environ.get("CUDA_HOME") or os.path.join(sysconfig.get_path("purelib"), "nvidia", "cu13"))
')
[[ $cuda_root == /* ]] || { echo "Invalid inference CUDA_HOME" >&2; exit 1; }

# CUDA 13 wheels can ship only lib/libcudart.so.13. The installed SGLang
# passes -L.../lib64 -lcudart, which requires the unversioned link name.
for runtime in "$cuda_root"/{lib,lib64}/libcudart.so{.13,.13.*,}; do
    [[ -f $runtime && -r $runtime ]] || continue
    link_dir=$(mktemp -d "$RSI_ORION_JIT_TMP/cudart.XXXXXXXX")
    ln -s "$runtime" "$link_dir/libcudart.so"
    if [[ $runtime == *.so.13.* ]]; then
        ln -s "$runtime" "$link_dir/libcudart.so.13"
    fi
    export LIBRARY_PATH="$link_dir${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$link_dir:${runtime%/*}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    echo "SGLang JIT libcudart.so -> $runtime"
    return 0
done
echo "Missing CUDA runtime under $cuda_root/{lib,lib64}. Check the inference venv." >&2
exit 1
