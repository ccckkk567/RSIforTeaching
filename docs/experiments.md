# 实验配置与 HPC 核对

| 方法 | 教学阶段 | SFT | Teacher 跨任务学习 |
|---|---|---|---|
| base | 直接评估初始模型 | 无 | 无 |
| expert_sft | Kimi 独立使用任务消息与原生工具 | 有 | 无 |
| static_teaching | 固定 seed；每个任务独立 Pre/Post 会话 | 有 | 无 |
| ours | 相同的 Pre/Post；每个任务开始时固定 TeacherView | 有 | 逐轨迹及学习反馈 Reflection 后共享 Evolution |

configs/experiments/ 下四份模型 × 任务组合使用示例预算。正式实验需确定任务版本及三份清单、模型路径、思考历史投影、轮数、并发、时间和步数预算、Memory 字符预算、演化批次、学习率、batch、epoch、最大序列长度、并行和资源。两种 Qwen 均显式启用当前 thinking。Pre/Post 协议路径在 interaction 下。比较方法时保持同一 dev/test 集及评估预算。指标以全部 END 结果计分母，同时保留基础设施错误、verifier 错误和未知奖励。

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
