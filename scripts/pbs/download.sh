# Sourced by setup.sh on copyq. Convert archives only in the CPU job.
fetch() {
    [[ ! -s $2 ]] || return 0
    curl -fsSL --retry 4 --connect-timeout 30 "$1" -o "$2.part"
    mv "$2.part" "$2"
}

image() {
    local dest="$cache/$1.tar"
    [[ ! -s $dest ]] || return 0
    fetch https://github.com/google/go-containerregistry/releases/download/v0.20.3/go-containerregistry_Linux_x86_64.tar.gz "$cache/tools.tar.gz"
    echo "36c67a932f489b3f2724b64af90b599a8ef2aa7b004872597373c0ad694dc059  $cache/tools.tar.gz" | sha256sum -c -
    tar -xzf "$cache/tools.tar.gz" -C "$TMPDIR" crane
    "$TMPDIR/crane" pull --platform linux/amd64 "$2" "$dest.part"
    mv "$dest.part" "$dest"
}

packages() {
    local target=$1
    shift
    python3 -m pip download --dest "$target" --prefer-binary pip setuptools wheel "$@"
}

case $PART in
appworld)
    python3 - <<'PY' > "$cache/requirements.txt"
import tomllib
with open("pyproject.toml", "rb") as f:
    project = tomllib.load(f)["project"]
print(*project["dependencies"], *project["optional-dependencies"]["azure"],
      *project["optional-dependencies"]["tokenizer"], sep="\n")
PY
    packages "$cache/control" -r "$cache/requirements.txt"
    url=https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken
    fetch "$url" "$TIKTOKEN_CACHE_DIR/$(printf %s "$url" | sha1sum | cut -d' ' -f1)"
    fetch https://s3.us-west-2.amazonaws.com/appworld.dev/data-0.1.0.bundle "$cache/data.bundle"
    image python python:3.11-slim-bookworm
    module unload "$PYTHON_MODULE"
    module load python3/3.11.7
    unset PYTHONPATH
    python3 -c 'import sys; assert sys.version_info[:2] == (3, 11)'
    packages "$cache/worker" "$worker"
    ;;
inference)
    # The host glibc 2.28 cannot load the manylinux_2_34 SGLang wheel.
    image sglang lmsysorg/sglang:v1.0.0-cu130
    ;;
models)
    for model in Qwen3.5-0.8B Qwen3.5-4B; do
        dest="$WORK/models/$model"
        mkdir -p "$dest"
        fetch "https://huggingface.co/api/models/Qwen/$model" "$cache/$model.json"
        python3 - "$cache/$model.json" <<'PY' > "$cache/files"
import json, re, sys
with open(sys.argv[1]) as f:
    metadata = json.load(f)
assert re.fullmatch("[0-9a-f]{40}", metadata["sha"])
for entry in metadata["siblings"]:
    name = entry["rfilename"]
    if re.fullmatch(r"[\w.-]+", name) and not name.startswith("."):
        print(metadata["sha"], name)
PY
        while read -r rev file; do
            fetch "https://huggingface.co/Qwen/$model/resolve/$rev/$file" "$dest/$file"
        done < "$cache/files"
    done
    ;;
training)
    slime="$WORK/runtimes/slime"
    rev=e3b669fd1919b12e9c30749cbb11becfd6a271ce
    if [[ ! -e $slime ]]; then
        git clone --no-checkout --filter=blob:none https://github.com/THUDM/slime.git "$slime"
        git -C "$slime" checkout --detach "$rev"
    fi
    [[ $(git -C "$slime" rev-parse HEAD) == "$rev" ]]
    image slime slimerl/slime:nightly-dev-20261027a-cu130
    ;;
*) exit 2 ;;
esac
