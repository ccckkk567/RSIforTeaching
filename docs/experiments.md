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
| 数据 | Harbor-adapted SWE-Gym 固定发布版 train/dev 256/64，SWE-bench Verified test 500。Endless Terminals strict_isolated train/dev 256/64，Terminal-Bench 2.1 工程子集 test 73。划分 seed 42 |
| 轮次与评估 | 3 轮，每轮每个 train 任务一次新 rollout。dev 参与 Teacher 学习反馈，test 仅独立评估最终 Student，每题一次。Base 直接评估初始模型 |
| 执行预算 | 教学与独立评估并发均为 4，每题最多 64 个响应步骤，单命令 120 秒。教学与评估的 Agent 时限分别为 7200 和 3600 秒 |
| 可见历史 | 每条 rollout 内 Student 可用一次正常决策步骤纠正格式。每次命令的 stdout、stderr 分别保留最多 10000 个正文字符，超限时展示首尾。后续推理、反思和 SFT 使用同一可见观察 |
| Student | 两种 Qwen3.5 均启用 thinking，清除历史 CoT。窗口 65536、输出上限 16384、HTTP 超时 600 秒。temperature 0.6、top_p 0.95、top_k 20、presence_penalty 0 |
| Teacher | Kimi-K3.1-Pro 256K，窗口 262144、输出上限 16384，temperature 0.5、top_p 0.95。按 renderer 的实际输入 token 数预留输出空间，超限记 issue |
| 学习 | 每条教学轨迹完成后反思，并发 2。累计 16 次已完成的 reflection 触发异步演化，轮末处理余量。历史预算 10000 字符，允许一次格式修正 |
| SFT | 本轮成功示范的 step 样本，全参数 BF16，1 epoch，global/micro batch 32/1，序列长 65536，shuffle，训练与 rollout seed 均为 42 |
| 优化器 | Megatron adam 与解耦 weight decay 0.1，betas 0.9/0.98，clip 1.0。学习率 1e-5，cosine，warmup 比例 0.1，最低 1e-6，attention/hidden dropout 均为 0 |

一轮教学处理 256 个任务。SFT 的一条样本对应一个获采纳的响应步骤。固定版 slime 的一个 epoch 训练 `floor(导出样本数 / 32)` 个完整 batch，最多剩余 31 条尾部样本。例如导出 100 条时训练 96 条。`data/sft_samples` 记录导出数，实际迭代见 checkpoint。零样本轮跳过训练，非零但不足 32 条会报错。跨轮继承 HF 权重并重新建立优化器和调度器，同轮恢复使用 Megatron checkpoint 与数据游标。

### 数据准备与部署

六份清单位于 `configs/splits/v1/`。SWE 按 repo 比例抽样，Terminal 从固定发布版的 strict lane 按 seed 42 打乱后筛选。固定来源与生成规则见[清单说明](../configs/splits/v1/README.md)和[上游记录](references.md)。

本批次 SWE-Gym 的 train/dev 按原清单完整复制固定发布任务，正式运行从原始 Student 权重和完整的第 0 轮 Dev64 baseline 开始。SWE 的每条 Agent 命令先激活 `testbed` Conda 环境。

Teacher 的 Post 和轨迹 Reflection 共用 Reply 输入副本，只省略 `raw` 中已由规范化字段表达的副本及指定的 API 封套字段。完整 `response`、独有字段、错误证据和磁盘日志都保留。输入表示的变化可能影响模型行为。

在数据准备环境安装 `.[data]` 或 README 中的完整 extra。部署使用 `prepare`，它按已提交的清单将选中的任务写入共享项目的 `benchmark_data/tasks/`。复现选题时才运行 `python scripts/setup/prepare_v1_data.py select --benchmark all`。两个动作均支持单一领域和 `--references DIR`。

```bash
python scripts/setup/prepare_v1_data.py prepare --benchmark all
rsiforteaching run --config configs/experiments/swebench-0.8B.yaml --local configs/local/hpc.yaml --method ours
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

### 2026-12-03 正式 SWE 实验恢复

LocalSIF 对无显式命令时限的请求交由外层 deadline 限制读取时间，使长时间 verifier 可以用足任务预算。
Evolution 单次输出上限增至 32768，纠错时使用原始 Skills 快照、未采纳的提案和具体错误。
teaching 恢复先重试失败记录的原输入区间，再处理达到阈值的积压。失败任务从完整 trial 重跑。
修复可能改变生成成本、更新内容和后续任务使用的 Teacher 版本。

对已停止的两个正式 run 分别运行 `scripts/setup/migrate_evolution_budget.py`，
传入各自原有的 `--config`、`--local` 和 `--method ours`。脚本备份原配置，
在 `logs/evolution-repair.json` 记录分界。两组都迁移成功后按原配置执行 `run --resume`；
已有有效评分、经验和 SwanLab run ID 将继续使用。
