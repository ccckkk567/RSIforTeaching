# Sourced by setup.sh on normal. No network access required.
build_image() {
    local dest="$WORK/containers/$1.sif"
    if [[ ! -e $dest ]]; then
        apptainer build "$dest" "docker-archive:$cache/$1.tar"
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
    install_env "$WORK/envs/inference" "$cache/packages" "${engine[@]}"
    "$WORK/scripts/inference-python" - <<'PY'
from importlib.metadata import version
import json, os
from pathlib import Path
from safetensors import safe_open
print("sglang", version("sglang"), "torch", version("torch"))
for model in ("Qwen3.5-0.8B", "Qwen3.5-4B"):
    root = Path(os.environ["WORK"]) / "models" / model
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    assert index and (root / "tokenizer.json").is_file() and (root / "config.json").is_file()
    for shard in set(index.values()):
        with safe_open(root / shard, framework="pt", device="cpu") as f:
            assert set(f.keys()) >= {k for k, v in index.items() if v == shard}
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
