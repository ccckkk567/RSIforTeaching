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
    # FlashInfer's sampling JIT also links -lcuda. Resolve the node's
    # driver through the inference launcher, including module search paths.
    driver=$("$interpreter" -c '
import ctypes as ct
import os

class DlInfo(ct.Structure):
    _fields_ = [("fname", ct.c_char_p), ("base", ct.c_void_p),
                ("sname", ct.c_char_p), ("saddr", ct.c_void_p)]

cuda = ct.CDLL("libcuda.so.1")
dladdr = ct.CDLL("libdl.so.2").dladdr
dladdr.argtypes = [ct.c_void_p, ct.POINTER(DlInfo)]
info = DlInfo()
if not dladdr(cuda.cuInit, ct.byref(info)) or not info.fname:
    raise SystemExit("Could not locate the loaded NVIDIA driver libcuda.so.1")
print(os.path.realpath(os.fsdecode(info.fname)))
')
    if [[ $driver != /* || ! -f $driver || ! -r $driver || $driver == */stubs/* ]]; then
        echo "Expected a readable GPU driver library, got $driver" >&2
        exit 1
    fi
    # Keep the driver alias on the linker's search path only.
    mkdir "$link_dir/driver"
    ln -s "$driver" "$link_dir/driver/libcuda.so"
    export LIBRARY_PATH="$link_dir:$link_dir/driver${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$link_dir:${runtime%/*}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    echo "SGLang JIT libcudart.so -> $runtime"
    echo "FlashInfer JIT libcuda.so -> $driver"
    return 0
done
echo "Missing CUDA runtime under $cuda_root/{lib,lib64}. Check the inference venv." >&2
exit 1
