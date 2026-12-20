# 实验配置与 HPC 核对

[AppWorld v2 九轮实验](appworld-v2.md) 使用独立输出根和分层排班。教学、评测和反思并发均按 Attempt 记录。旧版正式三轮实验请使用 [Orion v1.2 操作说明](orion-v1.2.md)。下文保留 Pilot 与通用实验管理入口。

## 现行实验管理

用户指定在 Gadi 上运行 AppWorld 时，先读 [Gadi 操作与排错](gadi.md)，使用 PBS。以下 Orion 的 Slurm 参数只适用于 Orion。

新实验从原始学生权重、当前 Seed Skills 和空 Memory 开始。正式结果重新跑。保留旧 Run 供历史查阅，不迁移、续跑、汇总或清理它们。开发使用 main，当前运行环境为 Orion。旧集群脚本可能仍拼四层路径或缺少新参数，恢复使用前需重新核对。

### 入口与命名

[ALFWorld](../configs/experiments/alfworld.yaml) 和 [AppWorld](../configs/experiments/appworld.yaml) 默认组名 `pilot`、Qwen3.5-4B、seed 42、原生 thinking、Azure `gpt-6.2-sol`，显式教学 reasoning 和前缀缓存。两个 Pilot 分别使用 64/32 和 12/6 题，运行一轮并关闭 Test。正式入口单独配置三轮教学、双评测和最终 Test。保留 Kimi 配置以及 `teacher.prompt_cache: legacy`。

一次独立实验为一个 Run。每次启动形成一个 Attempt。`config.load_config` 按一级 includes、入口、显式 local、CLI 的顺序合并。`config.run_dir` 唯一决定目录，`run`、`teach`、`path` 共用参数。

```text
<output_root>/<name>/<benchmark.name>/<student.variant>/<method>/[<condition>/]seed-<seed>/
```

方法为 `base`、`expert_sft`、`static_teaching`、`ours`。组名和条件只作标签，不自动选择数据、权重或教法。条件可省略，不能用空串、路径分隔符或 `seed-数字`。seed 是非负整数，0 有效，传给 Slime 训练，不重新抽取固定划分，也不保证远程输出可复现。同一 Run 可用于多张研究表。改变科学设置并保留旧结果时应显式区分条件。

在已有 `configs/local/alfworld.yaml` 或 `configs/local/appworld.yaml` 中按需合并以下字段，保留机器的解释器、容器、数据和资源设置。`$WORK` 应已导出，调度日志放在 `$WORK/logs`。

```yaml
output_root: $WORK/outputs
model_paths:
  qwen3.5-0.8B: $WORK/models/Qwen3.5-0.8B
  qwen3.5-4B: $WORK/models/Qwen3.5-4B
```

`--student` 在原模型片段位置切换 variant 和 model_args，保留实验的 generation 与 thinking。只有选中的绝对权重路径进入配置。默认尺寸可继续使用单个 `student.model_path`。切换尺寸需要匹配的映射、指定的来源学生或外部评测 checkpoint。`path` 仅输出绝对路径，不创建 Run 或加载权重。

```bash
cd "$WORK/code/RSIforTeaching"
args=(--student qwen3.5-4B --method ours --seed 42)
RUN=$(bash scripts/appworld/run.sh path "${args[@]}")
printf '%s\n' "$RUN"

# ALFWorld 在已激活的控制侧环境中查询
rsiforteaching path --config configs/experiments/alfworld.yaml \
  --local configs/local/alfworld.yaml --student qwen3.5-0.8B --method expert_sft --seed 42
```

示例 AppWorld 路径是 `$WORK/outputs/pilot/appworld/qwen3.5-4B/ours/seed-42`。若从父目录到 output_root 的任一级已有 state.json，新建会停止。保留原件，改用干净输出根或在同一组参数中增加 `--name pilot-gpt` 并重查路径。只换 seed 或 condition 仍可能嵌套。

### 启动与恢复

在已分配的计算节点重新设置数组和 RUN。以下命令按场景选一条。`run` 和 `teach` 的新建与恢复必须使用相同的身份参数。`config.yaml` 保存有效设置，`state.json` 决定阶段与游标。同一 Run 只启动一个工作流进程。已存在状态时必须显式 `--resume`，无状态时不能续跑。

```bash
bash scripts/appworld/run.sh run "${args[@]}"
bash scripts/appworld/run.sh run "${args[@]}" --resume
bash scripts/appworld/run.sh run "${args[@]}" --resume --resume-training
bash scripts/appworld/run.sh evaluate --source-run "$RUN" --source-round 1 --split official_dev
```

`--resume-training` 限当前 train 阶段已有可用训练迭代和对应数据游标。分阶段时，`teach` 从 baseline 或 teaching 开始，`export-sft` 和 `train` 用 `--run-dir "$RUN" --round 1` 读取已保存配置。AppWorld 脚本为普通启动、查询和手动评测补默认实验入口及缺省 local。显式传 `--config` 或 `--source-run` 时不补任何 YAML。

### 复用学生或教师

以下两个片段可分别合入完整实验入口。`run` 相对输出根或为绝对路径。只接受目录与保存身份相符的工作流。`source` 记录选择，`resolved_source` 记录实际路径、方法、轮次及 iteration 或版本。恢复时核对原选择并沿用已保存结果，不重新选择版本。

```yaml
name: motivation
condition: after-expert-r1
source:
  student:
    run: main/alfworld/qwen3.5-0.8B/expert_sft/seed-42
    round: 1
```

学生 variant 必须相同。R0 为来源配置的实际起点。RN 读取 `checkpoints/round_NNN/checkpoint.json` 中的 `inference_model_path` 和 iteration，优先于基础权重，不按目录猜测最新模型。

```yaml
name: teacher-transfer
method: static_teaching
condition: from-0.8B
source:
  teacher:
    run: main/alfworld/qwen3.5-0.8B/ours/seed-42
    round: 3
```

教师可跨尺寸，须同环境。仅 `ours` 和 `static_teaching` 接受 Skills。显式 `teacher.seed_skills_dir` 与来源必须一致。只将指定 Skills 复制到目标 `harness_versions/v000/skills`，不导入 Memory、反馈游标、作答或训练状态。冻结重教用 `static_teaching`，本地始终为 v000，源版本单列。

R0 教师取 v000。Ours 只在已进入下一轮或本轮进入 test/done 后发布轮末教师，按演化记录顺序取该轮最后一次 `student_learning` 的 `adopted` 或 `no_op` 的 `version_after`。例如 batch 更新到 v004 后轮末不改，R1 即 v004。R2 的变化不影响 R1。`versions_used` 统计有效教学轨迹实际用到的版本，反馈文件中的 `teacher_versions` 只反映 SFT 来源。缺失的快照在汇总中留空，明确请求时会报错。

### 独立评测

用 `evaluate --source-run ... --source-round 6 --split test --eval-concurrency 8 --inference-seed 43` 可单独指定评测并发和 SGLang 服务种子。两者随评测配置保存，续评时须保持一致。训练 seed 不变。跨并发汇总时分别标注设置，报告单次结果和重复评测的均值、样本标准差。

来源模式须同时传 `--source-run` 和 `--source-round`，支持 R0，不能同时传 `--config`、`--checkpoint` 或 `--student`。沿用来源保存的任务、预算、学生和评分配置。精简 `--local` 仅允许 `inference` 下的 python、tp、startup_timeout、bind_host、readiness 及 `student` 下的 api_url_env、api_key_env。结果在 `$RUN/standalone/round_NNN/<split>/<eval_id>/`。

手动评测用 `evaluate --config ... --checkpoint ... --split dev`，可用 `--student` 选尺寸。结果在对应 base 路径下的 `standalone/external/<split>/<eval_id>/`。无需已有 Base Run，不为其创建状态，来源方法和轮次留空。两种模式均以 base 执行，无 Teacher，独立保存配置、状态、Attempt、轨迹和指标。父 Run 的 Dev、Memory 和反馈保持不变。

AppWorld 中断后用原命令附加 `--resume-dir "$EVAL_DIR"`，指向完整 eval_id 目录。以有效 metrics.json 判定成绩。`dev` 为 train_feedback，`official_dev` 单列，`test` 是 test_normal 的别名，`test_challenge` 单列。测试仅导出聚合指标，不参与反馈。其他环境仅支持 dev 和 test。

### 离线汇总

```bash
bash scripts/appworld/run.sh summarize --run-dir "$RUN"
bash scripts/appworld/run.sh collect --root "$WORK/outputs" --out "$WORK/results"
```

两条命令可在登录节点执行。也可直接用 `rsiforteaching summarize` 和 `rsiforteaching collect`。只在显式汇总 stage 为 done 的工作流时写入可重建的 `summary.json`。`collect` 离线查找标准 seed 叶子及其 standalone，默认将以下四张表重建到输出根同级 results 目录。解析失败打印路径与原因，继续处理其他实验。保留原始日志、模型和其他文件。

| 文件 | 每行及统计口径 |
| --- | --- |
| runs.csv | 每个工作流一行。run_id 为相对输出根的完整 POSIX 路径。包含身份、教师、thinking、来源、进度、最新 workflow Attempt 与 job_id。忽略手动上报和空目录。 |
| rounds.csv | 含 R0。`dev_delta_pp` 为相邻同口径 Dev 成功率差乘 100。专家响应、采纳动作、导出 SFT 样本分别统计。记录教师版本、HF 路径与 checkpoint 中的训练秒数。 |
| evaluations.csv | 每次有效评测一行。独立评测保留 eval_id 和真实来源，外部评测以自身相对路径标识。success_rate 为 0–1，TGC 和 SGC 为百分数。独立评测不进入轮次增益。 |
| costs.csv | 按 Run、轮次、purpose、教学 phase、provider、deployment 和 cache_mode 分组。只读 `logs/attempts/*/teacher_calls.jsonl`，Pre、Post 和已记录重试逐条计数。usage_calls 为输入与输出齐全的调用数，各字段的 _calls 为已知值个数。缺失量留空，真实零保留。缓存读写不再加到输入量，不估算命中率或金额。 |

不自动选择最优轮次或跨 seed 求平均。

## 历史研究设置

下文保留旧协议与配置示例供查阅。新运行的路径与恢复约定以上文为准。

[V2 Pilot 提交说明](helios-pilot-v2.md)列出两个新配置和每模型 4 × 5 小时的独立作业链。Dev0 和 Dev1 使用同一份 Dev32。Test 未运行。

| 方法 | 教学阶段 | SFT | Teacher 跨任务学习 |
|---|---|---|---|
| base | 直接评估初始模型 | 无 | 无 |
| expert_sft | Kimi 独立使用任务消息与原生工具 | 有 | 无 |
| static_teaching | 固定 seed；每个任务独立 Pre/Post 会话 | 有 | 无 |
| ours | 相同的 Pre/Post；每个任务开始时固定 TeacherView | 有 | 逐轨迹及学习反馈 Reflection 后共享 Evolution |

## V1 实验协议

四个入口为 `swebench-0.8B.yaml`、`swebench-4B.yaml`、`terminalbench-0.8B.yaml` 和 `terminalbench-4B.yaml`，位于 `configs/experiments/`。默认 SWE 写入 `runs/v1-ctx1/<benchmark>/<variant>/<method>`，Terminal 写入 `runs/v1-endless-ctx1/<benchmark>/<variant>/<method>`。比较结果应标明 RSIforTeaching 的自定义 Agent、预算和测试集；Terminal 使用普通工程任务子集。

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

一轮教学处理 256 个任务。SFT 的一条样本对应一个获采纳的响应步骤。固定版 slime 的一个 epoch 训练 `floor(导出样本数 / 32)` 个完整 batch，最多剩余 31 条尾部样本。例如导出 100 条时训练 96 条。`data/sft_samples` 记录导出数，实际迭代见 checkpoint。零样本或不足一个完整 batch 时停止在 export。跨轮继承 HF 权重并重新建立优化器和调度器，同轮恢复使用 Megatron checkpoint 与数据游标。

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

`rsiforteaching summarize --run-dir "$RUN"` 读取已有 run 文件并输出 JSON。可传多个目录。原有顶层统计继续保留，`rounds` 按实际出现的轮次升序排列。目录须与保存的配置一致。

| 每轮字段 | 口径 |
|---|---|
| `student_performance` | dev 和 test 各自使用原始评估分数，分母为全部 END 结果。无效数为 total 减 passed、failed。缺少评估时为 null，任务明细见对应 metrics_path。 |
| `teaching` | 教学 passed 除以全部教学 END 结果，分母含无效结果。demonstrations 单独按成功索引中的 rollout ID 去重。 |
| `behavior` | 全部教学任务中，有 accepted 且无 issue 的 decision 每步计一次。student、teacher_act、revise 共用三类响应总数作分母，分母为空时占比为 null。expert 单列。 |
| `teacher_evolution` | experiences 来自 Memory，每份演化文件计一次。adopted 表示更新获采用。versions_used 记录每个非空 Teacher 版本实际绑定的教学任务数。具体改动见 evolution 文件和 harness_versions 下的 Skills。 |
| `data`、`training`、`usage` | dataset 提供样本数、pool 和入选轨迹数，累计池可含以前的示范。checkpoint 提供训练秒数和 iteration。Student 的教学、dev、test 用量分开，包含被拒绝的 proposal。Teacher 只按 Attempt 内的调用日志计数。 |

`supervised_target_tokens` 为 null，留待后续按训练 mask 离线统计。输入和输出 token 仅累加已知值，缺失字段的调用数见 `missing_token_usage_calls`。整个 Run 和每轮的教师用量均按 Attempt 调用日志统计，两个视图不能相加。成本仅覆盖已记录的用量。训练秒数取自 checkpoint。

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

SwanLab 以 round 为 step，baseline dev 为 step 0。完成教学轮次后发布该轮的成功率、示范数、响应计数和占比、适用的 Teacher 演化计数、SFT 样本数、训练耗时和各角色已记录的 token 数。Ours 等到学习反馈及其演化结束。最终 test 使用独立指标名，可与最后一轮 dev 共用 step，并附上已知的全局 Teacher token 总量。Base 只记录评估及其用量。缺失的评估、训练和无分母的占比会略过。公开上报内容为实验参数与标量，原始轨迹、模型输出、Experience 和 Skills 留在 run 目录。硬件、环境、Git 和终端日志自动采集均关闭。

### 续跑与独立运行日志

实验根目录保存初始配置、阶段、科研轨迹、经验、Skills、评估和 checkpoint。每次启动的运行日志放在 `logs/attempts/<attempt>/`，其中 `attempt.json` 记录起止状态，`effective_config.yaml` 记录实际配置。推理服务写入 `inference.log`，每次 Teacher 返回写入 `teacher_calls.jsonl`，训练写入 `train-round-NNN.log`。checkpoint 的 seconds 只计最后一次成功的训练调用；中断的训练输出保存在各自的日志中。

已有 state 的实验使用 `--resume`。可更换 tracking 的 mode、project、workspace 和 inference.startup_timeout。缺少 state 或其他配置有差异时，续跑会报告错误。在 train 阶段恢复同轮已保存的训练迭代及匹配的数据游标时，同时指定 `--resume-training`。独立的 train 命令也支持同轮恢复。

教学恢复先按完成编号补齐本轮已生成的 Reflection，再处理冻结的 Evolution 区间、版本和消费位置，最后激活 Student 并继续未完成任务。已有有效结果和 checkpoint 继续复用；缺少有效评分的任务重跑整个 trial。基础设施失败保留诊断记录。未完成更新留下无法解释的 Skills 或 Memory 时，流程会报告矛盾并保留现场。

每个启用 SwanLab 的 attempt 单独初始化，云端 ID 和 SDK 文件保存在该次日志目录。工作流仅发布本次完成的轮次或 Test，使用实验的实际轮次作为 step。显式运行 `summarize --swanlab` 可以在新的云 run 展示已完成的历史。普通 `summarize` 离线读取科研文件以及所有 attempt 的 Teacher 调用日志，忽略根目录旧调用日志。
