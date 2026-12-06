# ALFWorld pilot on Helios

Review the GitHub changes before running these commands. Use a separate SCRATCH checkout so that queued SWE jobs keep their original code, CPU environment and outputs.

## Prepare once on the x86 host

```bash
set -e
export RSI_DATA=/net/scratch/hscra/plgrid/plgrunqilin/fat01
export RSI_REPO="$RSI_DATA/code/RSIforTeaching-alfworld"
export RSI_CPU_VENV="$RSI_DATA/env/rsiforteaching-alfworld-x86"
export ALFWORLD_DATA="$RSI_DATA/benchmark_data/alfworld"
export PIP_CACHE_DIR=/net/storage/pr3/plgrid/plggdvps/plgrunqilin/fat01/RSIforTeaching/cache/pip
mkdir -p "$RSI_DATA/code" "$RSI_DATA/env" "$PIP_CACHE_DIR"
if [[ ! -d "$RSI_REPO/.git" ]]; then
    git clone --branch hpc/helios https://github.com/ccckkk567/RSIforTeaching.git "$RSI_REPO"
fi
cd "$RSI_REPO"
test "$(git branch --show-current)" = hpc/helios
git pull --ff-only origin hpc/helios
source scripts/helios/cpu-modules.sh
python -m venv "$RSI_CPU_VENV"
source "$RSI_CPU_VENV/bin/activate"
python -m pip install -e '.[teacher,tokenizer,tracking,alfworld]'
alfworld-download --data-dir "$ALFWORLD_DATA"
python scripts/setup/prepare_alfworld_pilot.py --data-root "$ALFWORLD_DATA/json_2.1.1"
```

The committed train and dev manifests come from the [official release downloader](https://github.com/alfworld/alfworld/blob/0.4.2/scripts/alfworld-download). Preparation reuses them. Both models have their own checkpoint, teaching memory, Skills, logs and outputs. Keep the existing credentials file, original HF snapshots, SGLang image and Slime/Megatron runtime. The official downloader includes an unused detector file. No expert trajectories enter training.

## Submit after review

```bash
bash scripts/helios/submit-alfworld-pilot.sh
```

Each model has an independent chain of four 5-hour allocations on GPU QoS lip, with one GH200 per allocation. The x86 CPU component runs native TextWorld in one local Python child process per active trial. Fast Downward modifies process-wide state during game initialization. Model clients and all learning updates remain in the parent. Only accepted actions reach the environment. Dev uses the student alone. The workflow runs Dev0, eight teaching batches, successful-step export, BF16 full SFT, checkpoint activation, paired Dev1 and teacher feedback. An incomplete training batch leaves the run at export if there are no full updates.

Within an existing configured allocation the workflow command for 0.8B is

```bash
python -m rsiforteaching.cli run --config configs/experiments/alfworld-pilot-0.8B.yaml \
  --local configs/deployments/helios/alfworld-pilot-0.8B.yaml --method ours
```

A TIMEOUT successor uses --resume. Interrupted training with a saved iteration also uses --resume-training. Completed runs exit early. A failed or cancelled predecessor stops the chain. Keep the checkout, manifests and environment unchanged while the chain runs.

## Read progress and results

```bash
tag=alfworld-pilot-64-32-r1-b8
jobs="$RSI_DATA/logs/helios/$tag/jobs.tsv"
cat "$jobs"
sacct -X -j "$(cut -f3 "$jobs" | paste -sd,)" -o JobID,State,Elapsed,ExitCode
run="$RSI_DATA/outputs/helios/$tag/alfworld/qwen3.5-0.8B/ours"
cat "$run/state.json"
find "$run/rollouts" -name trajectory.jsonl | head
python -m rsiforteaching.cli summarize --run-dir "$run"
```

Each batch record gives its task order, Teacher version and Memory cursor. Rollout observations show the executed action and native score, done and won. The paired outcomes and evidence excerpts are in evaluations/dev/feedback_001.json. Training iteration and elapsed time are in checkpoints/round_001/checkpoint.json. Interpret independent Dev changes separately from assisted teaching success. The comparison covers one round and has no static-teacher control.
