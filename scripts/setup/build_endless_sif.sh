#!/usr/bin/env bash
# Build a zero-based slice of the committed train + dev lists on an x86 CPU node.
set -euo pipefail
[[ $# == 4 ]] || { echo "Usage: $0 BASE_SIF SIF_ROOT FIRST COUNT" >&2; exit 2; }
base=$(realpath -e -- "$1")
dest=$(realpath -m -- "$2")/endless-terminals
first=$3
count=$4
[[ $first =~ ^(0|[1-9][0-9]{0,2})$ && $count =~ ^[1-9][0-9]{0,2}$ ]] && (( first + count <= 320 )) ||
    { echo "Invalid zero-based slice: $first + $count" >&2; exit 2; }
[[ $(uname -m) == x86_64 ]] || { echo "An x86_64 builder is required" >&2; exit 1; }
repo=$(cd "$(dirname "$0")/../.." && pwd)
splits="$repo/configs/splits/v1/terminalbench"
mapfile -t train < <(sed 's/\r$//' "$splits/train.txt")
mapfile -t dev < <(sed 's/\r$//' "$splits/dev.txt")
tasks=("${train[@]}" "${dev[@]}")
[[ ${#train[@]} == 256 && ${#dev[@]} == 64 && $(printf '%s\n' "${tasks[@]}" | sort -u | wc -l) -eq 320 ]] ||
    { echo "Expected distinct 256/64 Endless manifests" >&2; exit 1; }
for entry in "${tasks[@]}"; do
    [[ $entry =~ ^\.\./\.\./\.\./\.\./benchmark_data/tasks/endless-terminals/task_[0-9]+_[0-9a-f]+$ ]] ||
        { echo "Invalid manifest path: $entry" >&2; exit 1; }
done

valid_image() {
    [[ -r $1 && -s $1 ]] && apptainer sif list "$1" | grep -Ei 'FS .*System/(amd64|x86_64)' >/dev/null
}
valid_image "$base" && apptainer exec --cleanenv --containall "$base" sh -ec \
    '. /etc/os-release; test "$ID" = ubuntu && test "$VERSION_ID" = 22.04' ||
    { echo "Expected x86 Ubuntu 22.04 base SIF at $base" >&2; exit 1; }
mkdir -p -- "$dest"
for entry in "${tasks[@]:first:count}"; do (
    id=${entry##*/}
    image="$dest/$id.sif"
    echo "Building or checking $id"
    if [[ -e $image || -L $image ]]; then
        valid_image "$image" && exit 0
        echo "$id: invalid existing SIF at $image" >&2
        exit 1
    fi
    work=$(mktemp -d "${TMPDIR:-/tmp}/endless.XXXXXXXX")
    stage=
    trap 'rc=$?; rm -rf -- "$work"; if [[ -n $stage ]]; then rm -rf -- "$stage"; fi; if ((rc)); then echo "$id: build failed ($rc)" >&2; fi' EXIT
    stage=$(mktemp -d "$dest/.build-$id.XXXXXXXX")
    cd "$work"
    cp -a -- "$splits/$entry/environment/." .
    grep -Eiq '^[[:space:]]*Bootstrap:[[:space:]]*localimage[[:space:]]*$' container.def
    grep -Eiq '^[[:space:]]*From:[[:space:]]*\./ubuntu_22\.04\.sif[[:space:]]*$' container.def
    ln -s -- "$base" ubuntu_22.04.sif
    apptainer build --fakeroot "$stage/$id.tmp.sif" container.def
    valid_image "$stage/$id.tmp.sif"
    # Serialize publication on the shared filesystem without replacing a winner.
    exec 9>"$dest/.$id.lock"
    flock -x 9
    if [[ -e $image || -L $image ]]; then
        valid_image "$image"
    else
        mv -T -- "$stage/$id.tmp.sif" "$image"
    fi
); done
