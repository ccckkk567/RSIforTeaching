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

在 Orion 的 `main` checkout 执行以下命令。先确认 `benchmark_data` 指向现有共享数据，使用站点已有的 CPU 分区和模块。

```bash
ROOT=/scratch/prjsnnn0000269/Students/shuming/cjk
EXT=/scratch/prjsnnn0000269/Students/shuming/storage_ext/cjk
export REPO="$ROOT/code/RSIforTeaching" DATA_ENV="$ROOT/envs/rsi-data" REFS="$ROOT/references"
export SIF_ROOT="$EXT/containers/RSIforTeaching/tasks"
export BASE="$EXT/containers/RSIforTeaching/base/ubuntu_22.04.sif"
export LOGS="$ROOT/logs/endless-orion"
cd "$REPO"
git switch main
git pull --ff-only origin main
module load python/3.12.5-amd
cpu=(--partition=ioqueue --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=8G)
```

两站设置好各自的目录变量和 `cpu` 后，使用同一组命令准备固定清单和构建镜像。数据环境需要已有的 `.[data]` 依赖。使用已有 x86 Ubuntu 22.04 基础 SIF 时直接复用。基础镜像作业已提交时，将作业 ID 填入 `BASE_JOB`。需要新拉取时，`BASE_REF` 可指定已确认的 OCI digest。

```bash
mkdir -p "$LOGS"
prep=$(sbatch --parsable "${cpu[@]}" --time=02:00:00 --job-name=endless-prepare \
  --output="$LOGS/%x-%j.log" \
  --wrap='cd "$REPO" && PYTHONPATH="$REPO/src" "$DATA_ENV/bin/python" scripts/setup/prepare_v1_data.py prepare --benchmark terminalbench --references "$REFS"')
dependency=${prep%%;*}

export BASE_REF="${BASE_REF:-docker://ubuntu:22.04}"
if [[ -z ${BASE_JOB:-} && ! -s "$BASE" ]]; then
  BASE_JOB=$(sbatch --parsable "${cpu[@]}" --time=01:00:00 --job-name=endless-base \
    --output="$LOGS/%x-%j.log" \
    --wrap='set -eu
      mkdir -p "$(dirname "$BASE")"
      part="$BASE.$SLURM_JOB_ID.tmp.sif"
      trap "rm -f -- \"$part\"" EXIT
      echo "Pulling $BASE_REF"
      apptainer pull "$part" "$BASE_REF"
      mv -nT -- "$part" "$BASE"')
fi
if [[ -n ${BASE_JOB:-} ]]; then dependency+=:${BASE_JOB%%;*}; fi

array=$(sbatch --parsable "${cpu[@]}" --time=04:00:00 --job-name=endless-build \
  --dependency="afterok:$dependency" --array=0-31%16 --output="$LOGS/%x-%A_%a.log" \
  --wrap='bash "$REPO/scripts/setup/build_endless_sif.sh" "$BASE" "$SIF_ROOT" "$((SLURM_ARRAY_TASK_ID * 10))" 10')
jid=${array%%;*}
squeue -j "$jid"
sacct -j "$jid" --format=JobID,State,ExitCode,Elapsed
tail -n 80 "$LOGS/endless-build-${jid}_0.log"
awk -F/ '{print $NF}' configs/splits/v1/terminalbench/{train,dev}.txt |
  while read -r id; do
    if [[ -s "$SIF_ROOT/endless-terminals/$id.sif" ]]; then printf '%s\n' "$id"; fi
  done | wc -l
```

每个作业处理 10 题，最多 16 路。重提失败分片会复用已有镜像。构建使用发布版的原生 definition 和 x86 依赖。遇到 fakeroot 报错时，保留任务 ID 和作业日志，并使用站点批准的构建方式。

### Terminal 本地 SIF 验收

Orion 为每个尺寸使用独立的 local YAML，沿用已有工作流设置并合并以下字段。Terminal-Bench 2.1 复用原 SIF，按 `docker_image` 中的 `/` 和 `:` 换成 `_`，无 tag 加 `:latest`。在 `SIF_ROOT` 根目录使用符合该命名的文件或软链接。

```yaml
name: v1-endless-orion
benchmark:
  environment:
    type: null
    import_path: rsiforteaching.integrations.local_sif:LocalSIFEnvironment
    kwargs:
      sif_root: /scratch/prjsnnn0000269/Students/shuming/storage_ext/cjk/containers/RSIforTeaching/tasks
```

固定 Harbor 后端使用共享主机网络和 localhost 控制服务。实机运行前核对站点允许的网络和挂载条件。需核对原 verifier 时，在 CPU 分配上用现有 Harbor CLI 对一条已构建的任务分别跑 `oracle` 和 `nop`，检查预期奖励 1 和 0。验收用单独输出目录。

```bash
dir=configs/splits/v1/terminalbench
task=$(realpath "$dir/$(head -n 1 "$dir/train.txt")")
verify=$(mktemp -d "$LOGS/harbor.XXXXXXXX")
for agent in oracle nop; do
  harbor run --path "$task" --agent "$agent" --env rsiforteaching.integrations.local_sif:LocalSIFEnvironment \
    --ek "sif_root=$SIF_ROOT" --no-force-build --jobs-dir "$verify/$agent" || break
done
```

镜像和实机环境确认后，在原有 Orion 工作流分配中启动对应尺寸。

```bash
bash scripts/hpc/run.sh configs/experiments/terminalbench-0.8B.yaml configs/local/orion-terminal-0.8B.yaml --method ours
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
