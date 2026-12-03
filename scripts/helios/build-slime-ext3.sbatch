#!/bin/bash
#SBATCH --job-name=build-slime-ext3
#SBATCH --partition=plgrid-gpu-gh200
#SBATCH --account=plggdvps01-gpu-gh200
#SBATCH --qos=lip
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --export=NONE
set -euo pipefail
umask 077
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
scratch=/net/scratch/hscra/plgrid/plgrunqilin/fat01
repo=/net/home/plgrid/plgrunqilin/fat01/code/RSIforTeaching
sif=$scratch/containers/sglang-v0.5.21-arm64.sif
image=${1:-$scratch/containers/slime-arm.img}
gib=${2:-128}
[[ $(uname -m) == aarch64 && $gib =~ ^[1-9][0-9]*$ ]] || exit 2
[[ $image == /*.img && $image != *[:,]* && $(realpath -e -- "$(dirname -- "$image")") == "$scratch/containers" ]] ||
    { echo 'Expected a target .img in the SCRATCH containers directory' >&2; exit 2; }
exec 9>>"$image.lock"
flock -n 9 || { echo "Another build owns $image" >&2; exit 1; }
building="$image.building-${SLURM_JOB_ID:?}"
for path in "$image" "$building"; do
    [[ ! -e $path && ! -L $path ]] || { echo "Already exists: $path" >&2; exit 1; }
done

seed=$(mktemp -d)
trap 'rm -rf -- "$seed"' EXIT
mkdir "$seed/env"
echo "Creating sparse ext3 image $building (${gib} GiB)"
truncate -s "${gib}G" "$building"
mkfs.ext3 -F -m 0 -N 1048576 -d "$seed" "$building"

opts=(--nv --contain --cleanenv --no-mount hostfs,bind-paths,cwd --pwd / --bind /etc/resolv.conf:/etc/resolv.conf:ro)
echo 'Copying the base SGLang environment'
apptainer exec "${opts[@]}" --mount "type=bind,src=$building,dst=/mnt/rsi-env,image-src=/env" \
    "$sif" cp -a --no-preserve=ownership /opt/sglang/. /mnt/rsi-env/
echo 'Installing the ARM training environment'
apptainer exec "${opts[@]}" --mount "type=bind,src=$building,dst=/opt/sglang,image-src=/env" \
    --bind "$scratch/runtimes/slime:/mnt/slime:ro" \
    --bind "$scratch/runtimes/Megatron-LM:/mnt/Megatron-LM:ro" \
    --bind "$repo/scripts/helios/install-slime-arm.sh:/mnt/install-slime-arm.sh:ro" \
    "$sif" /bin/bash /mnt/install-slime-arm.sh

mv -nT -- "$building" "$image"
[[ ! -e $building ]] || { echo "Target appeared during publication: $image" >&2; exit 1; }
echo "TRAINING IMAGE READY: $image"
