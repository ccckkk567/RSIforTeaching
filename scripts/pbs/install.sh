# Sourced by setup.sh on normal. No network access required.
build_image() {
    local dest="$WORK/containers/$1.sif"
    if [[ ! -e $dest ]]; then
        test -s "$cache/$1.tar"
        local staged="$WORK/containers/.$1.$PBS_JOBID.sif"
        apptainer build --mksquashfs-args "-processors 4 -mem 4G" "$staged" "docker-archive:$cache/$1.tar"
        apptainer inspect "$staged" >/dev/null
        mv -n "$staged" "$dest"
    fi
    apptainer inspect "$dest" >/dev/null
}

install_env() {
    local env=$1 wheels=$2
    shift 2
    [[ -f $env/pyvenv.cfg ]] || python3.12 -m venv "$env"
    export PIP_FIND_LINKS="$wheels"
    "$env/bin/python" -m pip install --upgrade pip setuptools wheel
    "$env/bin/python" -m pip install "$@"
    "$env/bin/python" -m pip check
}

case $PART in
appworld)
    install_env "$CONTROL" "$cache/control" -e '.[azure,tokenizer]'
    "$CONTROL/bin/python" -c 'import openai, transformers, tiktoken; tiktoken.get_encoding("o200k_base")'
    build_image python
    mkdir -p "$WORK/envs/appworld" "$APPWORLD_ROOT"
    apptainer exec --cleanenv --containall --no-mount hostfs,bind-paths,cwd \
        --bind "$WORK/envs/appworld:/opt/venv:rw" --bind "$APPWORLD_ROOT:/world:rw" \
        --bind "$cache:/packages:ro" --bind "$REPO/scripts/appworld/prepare.py:/prepare.py:ro" \
        --env APPWORLD_ROOT=/world --env APPWORLD_CACHE=/world/cache --pwd /world \
        "$IMAGE" /bin/sh -eu -c '
            export PIP_NO_INDEX=1 PIP_FIND_LINKS=/packages/worker PIP_NO_CACHE_DIR=1
            test -f /opt/venv/pyvenv.cfg || python3 -m venv /opt/venv
            export PATH=/opt/venv/bin:$PATH
            python -m pip install --upgrade pip setuptools wheel
            python -m pip install "$1"
            python -m pip check
            appworld install
            if [ ! -e /world/data ]; then
                python -c "
from appworld.common.constants import PASSWORD, SALT
from appworld.common.utils import unpack_bundle
unpack_bundle(\"/packages/data.bundle\", \"/world\", PASSWORD, SALT)
"
            fi
            python /prepare.py --v2
        ' setup "$worker"
    "$CONTROL/bin/python" - <<'PY'
from rsiforteaching.config import load_config, run_dir
from pathlib import Path
for size in ("0.8B", "4B"):
    c = load_config("configs/experiments/appworld-v2.yaml", local="configs/local/appworld.yaml",
                    student="qwen3.5-" + size, method="base")
    print(run_dir(c))
    for split, expected in c["benchmark"]["data"]["counts"].items():
        ids = Path(c["benchmark"]["splits"][split]).read_text().splitlines()
        if len(ids) != expected or len(set(ids)) != expected:
            raise ValueError(split)
        print(split, expected)
PY
    ;;
inference)
    build_image sglang
    apptainer exec --cleanenv "$WORK/containers/sglang.sif" /opt/sglang/bin/python - <<'PY'
from importlib.metadata import version
print("sglang", version("sglang"), "torch", version("torch"))
assert version("sglang").split("+")[0] == "1.0.0"
PY
    ;;
models)
    python3.12 - <<'PY'
import json, os
from pathlib import Path
for model in ("Qwen3.5-0.8B", "Qwen3.5-4B"):
    root = Path(os.environ["WORK"]) / "models" / model
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    assert index and (root / "tokenizer.json").is_file() and (root / "config.json").is_file()
    for shard in set(index.values()):
        with (root / shard).open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            assert 0 < length <= 100_000_000
            tensors = json.loads(f.read(length))
            tensors.pop("__metadata__", None)
            assert set(tensors) >= {k for k, v in index.items() if v == shard}
            assert f.tell() + max(t["data_offsets"][1] for t in tensors.values()) == os.fstat(f.fileno()).st_size
    print(model, len(index))
PY
    ;;
training)
    build_image slime
    test -s "$WORK/runtimes/slime/train.py"
    for size in 0.8B 4B; do test -s "$WORK/runtimes/slime/scripts/models/qwen3.5-$size.sh"; done
    apptainer exec --cleanenv "$WORK/containers/slime.sif" /bin/bash -ec \
        'test -r /opt/slime/cuda-compat.sh; /opt/sglang/bin/python --version'
    ;;
*) exit 2 ;;
esac
