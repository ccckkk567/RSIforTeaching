# 实验配置与 HPC 核对

| 方法 | 教学阶段 | SFT | Teacher 跨任务学习 |
|---|---|---|---|
| base | 直接评估初始模型 | 无 | 无 |
| expert_sft | Kimi 独立使用任务消息与原生工具 | 有 | 无 |
| static_teaching | 固定 seed；每个任务独立 Pre/Post 会话 | 有 | 无 |
| ours | 相同的 Pre/Post；每个任务开始时固定 TeacherView | 有 | 逐轨迹及学习反馈 Reflection 后共享 Evolution |

## V1 实验协议

四个入口为 `swebench-0.8B.yaml`、`swebench-4B.yaml`、`terminalbench-0.8B.yaml` 和 `terminalbench-4B.yaml`，位于 `configs/experiments/`。默认 SWE 写入 `runs/v1/<benchmark>/<variant>/<method>`，Terminal 写入 `runs/v1-endless/<benchmark>/<variant>/<method>`。比较结果应标明 RSIforTeaching 的自定义 Agent、预算和测试集；Terminal 使用普通工程任务子集。

| 设置 | V1 |
|---|---|
| 数据 | SWE-Gym train/dev 256/64，SWE-bench Verified test 500。Endless Terminals 工程任务 train/dev 256/64，Terminal-Bench 2.1 工程子集 test 73。划分 seed 42 |
| 轮次与评估 | 3 轮，每轮每个 train 任务一次新 rollout。dev 参与 Teacher 学习反馈，test 仅独立评估最终 Student，每题一次。Base 直接评估初始模型 |
| 执行预算 | 教学与独立评估并发均为 4，每题最多 64 个响应步骤，单命令 120 秒。教学与评估的 Agent 时限分别为 7200 和 3600 秒 |
| Student | 两种 Qwen3.5 均启用 thinking，清除历史 CoT。窗口 65536、输出上限 16384、HTTP 超时 600 秒。temperature 0.6、top_p 0.95、top_k 20、presence_penalty 0 |
| Teacher | Kimi-K3.1-Pro 256K，窗口 262144、输出上限 16384，temperature 0.5、top_p 0.95。按 renderer 的实际输入 token 数预留输出空间，超限记 issue |
| 学习 | 每条教学轨迹完成后反思，并发 2。累计 16 次已完成的 reflection 触发异步演化，轮末处理余量。历史预算 10000 字符，允许一次格式修正 |
| SFT | 本轮成功示范的 step 样本，全参数 BF16，1 epoch，global/micro batch 32/1，序列长 65536，shuffle，训练与 rollout seed 均为 42 |
| 优化器 | Megatron adam 与解耦 weight decay 0.1，betas 0.9/0.98，clip 1.0。学习率 1e-5，cosine，warmup 比例 0.1，最低 1e-6，attention/hidden dropout 均为 0 |

一轮教学处理 256 个任务。SFT 的一条样本对应一个获采纳的响应步骤。固定版 slime 的一个 epoch 训练 `floor(导出样本数 / 32)` 个完整 batch，最多剩余 31 条尾部样本。例如导出 100 条时训练 96 条。`data/sft_samples` 记录导出数，实际迭代见 checkpoint。零样本轮跳过训练，非零但不足 32 条会报错。跨轮继承 HF 权重并重新建立优化器和调度器，同轮恢复使用 Megatron checkpoint 与数据游标。

### 数据准备与部署

六份清单位于 `configs/splits/v1/`。SWE 按 repo 比例抽样，Terminal 从固定发布版的 strict lane 按 seed 42 打乱后筛选。固定来源与生成规则见[清单说明](../configs/splits/v1/README.md)和[上游记录](references.md)。

在数据准备环境安装 `.[data]` 或 README 中的完整 extra。部署使用 `prepare`，它按已提交的清单将选中的任务写入共享项目的 `benchmark_data/tasks/`。复现选题时才运行 `python scripts/setup/prepare_v1_data.py select --benchmark all`。两个动作均支持单一领域和 `--references DIR`。

```bash
python scripts/setup/prepare_v1_data.py prepare --benchmark all
rsiforteaching run --config configs/experiments/swebench-0.8B.yaml --local configs/local/hpc.yaml --method ours
# 同一实验中断后
rsiforteaching run --config configs/experiments/swebench-0.8B.yaml --local configs/local/hpc.yaml --method ours --resume
```

从新的 HPC 示例填写可用的 Harbor 环境后端、对应尺寸的 Student 权重路径、SGLang 解释器和 TP、slime checkout、训练解释器、节点与每节点 GPU 数，按资源填写并行参数。已有 local 配置需移除旧的空 `benchmark.version` 和 `benchmark.splits`，以便继承 V1 固定值。凭据通过环境提供。模型下载、容器、推理和训练在实际分配上运行。

training.pool 可为 round、cumulative 或 explicit。explicit 指定 training.index，为 JSONL，每行含来自本次 run 成功索引的 id。导出不会静默裁掉目标。无成功样本时 dataset.json 的 samples 为 0；该轮直接跳过训练和学习反馈。一个完整的样本仍可能超过训练长度，需显式调整实验设置。

如需核对原生 tokenizer 与 slime token mask，可在有实际模型文件的训练环境对一条导出样本执行：

```bash
export HF_MODEL_DIR TRAIN_JSONL
cd "$SLIME_DIR"
"$TRAIN_PYTHON" - <<'PY'
import json, os
from transformers import AutoTokenizer
from slime.utils.mask_utils import MultiTurnLossMaskGenerator
with open(os.environ["TRAIN_JSONL"], encoding="utf-8") as f:
    row = json.loads(next(f))
tok = AutoTokenizer.from_pretrained(os.environ["HF_MODEL_DIR"])
ids, mask = MultiTurnLossMaskGenerator(tok, tokenizer_type="qwen3_5").get_loss_mask(row["messages"], tools=row["tools"])
assert len(ids) == len(mask) and any(mask)
print(tok.decode([i for i, keep in zip(ids, mask) if keep]))
PY
```

检查打印内容是否对应当前目标及目标结束标记。该 token 级检查、真实模型服务、容器、训练、重载和 benchmark 均需在部署环境运行。示例 seed、预算、参数及工具选择尚未通过效果实验验证。

### Orion Terminal 数据与镜像

在 Orion 的 `main` checkout 运行下列命令。先确认 `benchmark_data` 的现有共享路径和 Terminal-Bench 2.1 的旧镜像位置。工作流复用原来的 Python 和 GPU 启动方式。

```bash
ROOT=/scratch/prjsnnn0000269/Students/shuming/cjk
EXT=/scratch/prjsnnn0000269/Students/shuming/storage_ext/cjk
export REPO="$ROOT/code/RSIforTeaching" DATA_ENV="$ROOT/envs/rsi-data" REFS="$ROOT/references"
export SIF_ROOT="$EXT/containers/RSIforTeaching/tasks"
export BASE="$EXT/containers/RSIforTeaching/base/ubuntu_22.04.sif"
export LOGS="$ROOT/logs/endless-orion"
cd "$REPO"
git status --short
git switch main
git pull --ff-only origin main
test -e benchmark_data && realpath benchmark_data
mkdir -p "$LOGS"
# 沿用本机已批准的 CPU 分区和模块。ioqueue 为已有部署示例。
module load python/3.12.5-amd
cpu=(--partition=ioqueue --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=8G)
```

以下三步适用于两个集群。Helios 先按其部署文档设置目录和 Slurm 资源。数据任务通过 `PYTHONPATH` 显式加载当前 checkout，复用 `$REFS/endless-terminals-1k` 和已有完整任务。

```bash
prep=$(sbatch --parsable "${cpu[@]}" --time=02:00:00 --job-name=endless-prepare \
  --output="$LOGS/%x-%j.log" \
  --wrap='cd "$REPO" && export PYTHONPATH="$REPO/src" &&
          "$DATA_ENV/bin/python" -c "import rsiforteaching; print(rsiforteaching.__file__)" &&
          "$DATA_ENV/bin/python" scripts/setup/prepare_v1_data.py prepare --benchmark terminalbench --references "$REFS"')
deps=("${prep%%;*}")
```

优先复用经来源核验的 x86 Ubuntu 22.04 基础 SIF。已有基础镜像作业正在运行时，先将其实际 ID 填入 `BASE_JOB`。需要重新拉取时，`BASE_REF` 可指定已确认的 amd64 OCI digest。新作业将实际可查询的 digest、拉取来源和基座文件哈希写入日志。

```bash
export BASE_REF="${BASE_REF:-docker://ubuntu:22.04}"
if [[ -n ${BASE_JOB:-} ]]; then
  deps+=("${BASE_JOB%%;*}")
elif [[ ! -s "$BASE" ]]; then
  basejob=$(sbatch --parsable "${cpu[@]}" --time=01:00:00 --job-name=endless-base \
    --output="$LOGS/%x-%j.log" \
    --wrap='set -eu
      test "$(uname -m)" = x86_64
      mkdir -p "$(dirname "$BASE")"
      part="$BASE.$SLURM_JOB_ID.tmp.sif"
      trap "rm -f -- \"$part\"" EXIT
      if [ ! -s "$BASE" ]; then
        if command -v skopeo >/dev/null; then
          digest=$(skopeo inspect --override-arch amd64 --format "{{.Digest}}" "$BASE_REF") || digest=
          if [ -n "$digest" ]; then
            BASE_REF="docker://ubuntu@$digest"
          fi
        fi
        echo "Pulling $BASE_REF"
        apptainer pull "$part" "$BASE_REF"
        apptainer sif list "$part"
        mv -nT -- "$part" "$BASE"
      fi
      sha256sum "$BASE"')
  deps+=("${basejob%%;*}")
fi
dependency=$(IFS=:; echo "${deps[*]}")
sample=$(sbatch --parsable "${cpu[@]}" --time=02:00:00 --job-name=endless-sample \
  --dependency="afterok:$dependency" --output="$LOGS/%x-%j.log" \
  --wrap='bash "$REPO/scripts/setup/build_endless_sif.sh" "$BASE" "$SIF_ROOT" 0 2')
squeue -j "${sample%%;*}"
sacct -j "${sample%%;*}" --format=JobID,State,ExitCode,Elapsed
tail -n 80 "$LOGS/endless-sample-${sample%%;*}.log"
```

在已分配的 x86 CPU 节点完成下文的代表任务 Harbor 验收后，提交 32 个分片，每片 10 题，同时最多运行 16 个。保留已经完成的镜像和原有 Apptainer 缓存。失败分片按同一参数重提，脚本按题复用通过格式检查的镜像。

```bash
array=$(sbatch --parsable "${cpu[@]}" --time=04:00:00 --job-name=endless-build \
  --array=0-31%16 --output="$LOGS/%x-%A_%a.log" \
  --wrap='bash "$REPO/scripts/setup/build_endless_sif.sh" "$BASE" "$SIF_ROOT" "$((SLURM_ARRAY_TASK_ID * 10))" 10')
squeue -j "${array%%;*}"
sacct -j "${array%%;*}" --format=JobID,State,ExitCode,Elapsed
# 按固定清单中的镜像计算进度
awk -F/ '{print $NF}' configs/splits/v1/terminalbench/{train,dev}.txt |
  while read -r id; do
    if [[ -s "$SIF_ROOT/endless-terminals/$id.sif" ]]; then printf '%s\n' "$id"; fi
  done | wc -l
```

选中的原生 definitions 在构建时使用本地 `ubuntu_22.04.sif`，并可能通过站点批准的渠道安装公开依赖。选中 definitions 中两个 `%files` 段没有拷贝条目。原始定义保留，Jupiter 的 aarch64 wheel 只作溯源。已知 Helios fakeroot mode 4 可能在更新容器内 `/etc/group` 时失败。记录任务 ID、实际日志与 fakeroot 模式后，可改用站点批准的 x86 builder 构建同一任务。

### Terminal 本地 SIF 验收

已固定的 Harbor Singularity 后端使用共享主机网络和 localhost 控制服务。Endless 的 `strict_isolated` 是发布方的隔离标签。运行前请在两站核对站点政策、任务网络契约、主机网络可见性和文件系统挂载。无法满足时，该站暂停 Agent 验收及正式运行。验证环境只使用最小任务挂载，保护 HOME、GROUP、SCRATCH、参考解法和凭据。Harbor bootstrap 可能在线尝试安装依赖。受限环境由站点批准的构建环节预置 x86 依赖及控制服务所需的 Python 包，再做实机核对。

Orion 的两种模型尺寸分别复制对应的机器 local YAML，例如 `configs/local/orion-terminal-0.8B.yaml` 和 `configs/local/orion-terminal-4B.yaml`。保留原工作流的模型、并行和路径配置，合并以下覆盖项。原 Terminal-Bench 2.1 镜像应按 `docker_image` 中的 `/` 和 `:` 换成 `_`，无 tag 加 `:latest`，放在 `SIF_ROOT` 根目录或由其中的明确软链接指向现有 SIF。

```yaml
name: v1-endless-orion
benchmark:
  environment:
    type: null
    import_path: rsiforteaching.integrations.local_sif:LocalSIFEnvironment
    kwargs:
      sif_root: /scratch/prjsnnn0000269/Students/shuming/storage_ext/cjk/containers/RSIforTeaching/tasks
```

在 Orion 获批的 CPU 分配、工作流 Python 环境内，确认 Harbor 的 `singularity` 命令可用。使用刚建好的两题运行独立的 Oracle → Nop，对每题分别检查 1 和 0。Oracle 能写入任务状态并获得 1，随后以全新 trial 运行的 Nop 应获得 0。输出保存在独立验收目录。

```bash
command -v singularity
VERIFY=$(mktemp -d "$LOGS/harbor.XXXXXXXX")
head -n 2 configs/splits/v1/terminalbench/train.txt |
while read -r rel; do
  task=$(realpath "configs/splits/v1/terminalbench/$rel")
  for agent in oracle nop; do
    out="$VERIFY/${task##*/}/$agent"
    mkdir -p "$out"
    harbor run --path "$task" --agent "$agent" --max-retries 0 \
      --env rsiforteaching.integrations.local_sif:LocalSIFEnvironment \
      --ek "sif_root=$SIF_ROOT" --no-force-build --jobs-dir "$out" || exit
    python - "$out" "$agent" <<'PY' || exit
from pathlib import Path
import sys
from harbor.models.trial.result import TrialResult
paths = list(Path(sys.argv[1]).glob("*/*/result.json"))
assert len(paths) == 1, paths
result = TrialResult.model_validate_json(paths[0].read_bytes())
assert result.reward_valid and not result.recorded_exceptions(), paths[0]
assert result.verifier_result.rewards.get("reward") == int(sys.argv[2] == "oracle"), paths[0]
print(paths[0], result.verifier_result.rewards)
PY
  done
done
```

全部镜像构建后，在同一个工作流环境检查三份清单。脚本会打印每个缺失镜像或无法解析的任务并以失败退出。检查通过且实际环境符合上述条件后，从原有 GPU 作业按所需方法运行。

```bash
CFG=configs/experiments/terminalbench-0.8B.yaml
LOCAL=configs/local/orion-terminal-0.8B.yaml
python - "$CFG" "$LOCAL" <<'PY'
from pathlib import Path
import sys
from harbor.models.task.config import TaskConfig
from rsiforteaching.config import load_config
from rsiforteaching.integrations.harbor import task_paths
from rsiforteaching.integrations.local_sif import resolve_sif
bench = load_config(sys.argv[1], local=sys.argv[2])["benchmark"]
sif_root = Path(bench["environment"]["kwargs"]["sif_root"])
errors = []
for split in ("train", "dev", "test"):
    tasks = task_paths(bench, split)
    assert len(tasks) == bench["data"]["counts"][split], split
    for task in tasks:
        try:
            spec = TaskConfig.model_validate_toml((task / "task.toml").read_text())
            resolve_sif(task / "environment", sif_root, spec.environment.docker_image)
        except (ValueError, OSError) as error:
            errors.append(f"{task.name}: {error}")
if errors:
    sys.exit("\n".join(errors))
print("Terminal SIF paths verified: 256/64/73")
PY
bash scripts/hpc/run.sh "$CFG" "$LOCAL" --method ours
```


## 按轮汇总与 SwanLab

`rsiforteaching summarize --run-dir "$RUN"` 读取已有 run 文件并输出 JSON。可传多个目录。原有顶层统计继续保留，`rounds` 按实际出现的轮次升序排列。复制回本地的 run 也能读取，数据集及模型元数据中的 HPC 路径仅供溯源。

| 每轮字段 | 口径 |
|---|---|
| `student_performance` | dev 和 test 各自使用原始评估分数，分母为全部 END 结果。无效数为 total 减 passed、failed。缺少评估时为 null，任务明细见对应 metrics_path。 |
| `teaching` | 教学 passed 除以全部教学 END 结果，分母含无效结果。demonstrations 单独按成功索引中的 rollout ID 去重。 |
| `behavior` | 全部教学任务中，有 accepted 且无 issue 的 decision 每步计一次。student、teacher_act、revise 共用三类响应总数作分母，分母为空时占比为 null。expert 单列。 |
| `teacher_evolution` | experiences 来自 Memory，每份演化文件计一次。adopted 表示更新获采用。versions_used 记录每个非空 Teacher 版本实际绑定的教学任务数。具体改动见 evolution 文件和 harness_versions 下的 Skills。 |
| `data`、`training`、`usage` | dataset 提供样本数、pool 和入选轨迹数，累计池可含以前的示范。checkpoint 提供训练秒数和 iteration。Student 的教学、dev、test 用量分开，包含被拒绝的 proposal。Teacher 的 pre/post、expert、两类 reflection 和全部 evolution attempts 按各自记录计入。 |

`supervised_target_tokens` 为 null，留待后续按训练 mask 离线统计。输入和输出 token 仅累加已知值，缺失字段的调用数见 `missing_token_usage_calls`。整个 run 的 Teacher 用量来自全局调用日志，每轮用量来自能归属到该轮的 Reply。两个视图有重叠，中断时全局日志还可能多出未写入轮次文件的调用。成本仅覆盖已记录的用量。训练秒数取自 checkpoint。

### 在 HPC 启用上报

在工作流环境安装 `python -m pip install -e '.[harbor,teacher,tokenizer,tracking]'`。基础配置默认关闭上报。新实验可复制 HPC 示例，或在已有的 `configs/local/hpc.yaml` 中加入以下配置。组织空间填写其 username。

```yaml
tracking:
  mode: online
  project: RSIforTeaching
  workspace: null
```

通过集群环境提供 `SWANLAB_API_KEY` 或使用 SDK 已有登录状态，再执行原启动命令。

```bash
bash scripts/hpc/run.sh configs/experiments/swebench-0.8B.yaml configs/local/hpc.yaml --method ours
```

SwanLab 以 round 为 step，baseline dev 为 step 0。完成教学轮次后发布该轮的成功率、示范数、响应计数和占比、适用的 Teacher 演化计数、SFT 样本数、训练耗时和各角色已记录的 token 数。Ours 等到学习反馈及其演化结束。零样本轮在工作流跳过训练后发布。最终 test 使用独立指标名，可与最后一轮 dev 共用 step，并附上已知的全局 Teacher token 总量。Base 只记录评估及其用量。缺失的评估、训练和无分母的占比会略过。公开上报内容为实验参数与标量，原始轨迹、模型输出、Experience 和 Skills 留在 run 目录。硬件、环境、Git 和终端日志自动采集均关闭。

### 续跑与导入

online 实验标识保存在 `logs/swanlab.json`。工作流续跑时先按序补交完整轮次，再继续当前阶段。SwanLab 按指标名判断 step，同一指标已有的历史点无法用普通 log 覆盖。分阶段停止会结束该次 SDK 会话。

旧结果（含独立 evaluate）可显式在线导入。该命令只在内存中启用 online，保留原 config.yaml，继续输出 JSON。多个目录依次发布到各自的实验。

```bash
rsiforteaching summarize --run-dir "$RUN" --swanlab
```

`tracking.mode: offline` 使用本地 `swanlog`，每次初始化会产生独立记录段。SDK 因网络情况转为离线时，可用原生同步命令发送该段。指定目标实验时使用已有 ID。

```bash
swanlab sync /path/to/swanlog/run-directory
swanlab sync /path/to/swanlog/run-directory --id EXISTING_RUN_ID
```
