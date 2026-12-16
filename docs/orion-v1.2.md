# Orion v1.2 正式实验

直接运行四组正式 Base。每组的 Feedback 与独立 Dev 都完成后，由操作端查看简报，按组放行。Base 末尾与训练 R3-E2 各做一次 Test。不要用 Test 选择权重或决定放行。

| 组 | 学生 | 教学 A × 3 | Feedback | 独立 Dev | Test |
| --- | --- | ---: | ---: | ---: | ---: |
| alf08 | Qwen3.5-0.8B | 128 × 3 | 96 | 140 | 134 |
| alf4 | Qwen3.5-4B | 128 × 3 | 96 | 140 | 134 |
| app08 | Qwen3.5-0.8B | 72 × 3 | 18 | 57 | 168 |
| app4 | Qwen3.5-4B | 72 × 3 | 18 | 57 | 168 |

两份配置为 [ALFWorld](../configs/experiments/alfworld-formal.yaml) 和 [AppWorld](../configs/experiments/appworld-formal.yaml)。每轮从固定 A 开始，顺序种子依次为 42、43、44。训练 seed 始终是 42。只有 Ours 使用相邻两轮 Feedback 做慢反馈，保留 R3 慢更新。独立 Dev、Test 都不参与学习。

## 1. 同步和准备

在 Orion 登录终端执行。确认当前 main 工作区干净，且没有作业正在读取这份 checkout，再快进。沿用现场已分配的 ACCOUNT 和 [runtime.sh](appworld.md)。不要从目录名推断账号。

```bash
export WORK=/scratch/prjsnnn0000269/Students/shuming/cjk
export REPO="$WORK/code/RSIforTeaching"
cd "$REPO"
git status -sb
git pull --ff-only origin main
git log -1 --oneline
source configs/local/runtime.sh
export ACCOUNT="${ACCOUNT:?Set the assigned Orion account}"
ls -l "$WORK/scripts/"{inference,training}-python "$WORK/models/"Qwen3.5-{0.8B,4B}
ls "$WORK/runtimes/rsiforteaching/slime/scripts/models/"qwen3.5-{0.8B,4B}.sh
ls -l "$WORK/containers/slime.sif" "$IMAGE" "$CONTROL/bin/python"
ls configs/local/
grep -E 'bind|PYTHONPATH|slime.sif' "$WORK/scripts/training-python"
```

核对训练启动器绑定 WORK、模型链接目标所在的共享缓存，以及仓库 src 和 Slime checkout。两个容器目录沿用现场路径。参考版本为 Slime e3b669fd1919，训练前核对 train.py 的周期保存、actor.py 的零基 HF 导出及 model.py 在 step 后调用 zero_grad 的语义。单 GPU、TP=1、单 rank。预留约 350 GB 保存 72 份 BF16 HF 权重，另留 Megatron 状态和轨迹空间。

[作业脚本](../scripts/orion/job.sbatch) 读取 configs/local/appworld.yaml 和 alfworld.yaml。缺后者时 ALFWorld 复用 alfworld-4B.yaml。当前环境显式设置的权重优先。AppWorld 缺少的尺寸先查 alfworld.yaml 的 model_paths，再按尺寸查旧 ALFWorld YAML，最后使用已存在的 $WORK/models/Qwen3.5-0.8B 或 Qwen3.5-4B 目录。检查两组解释器、Slime 目录、模型路径和 ALFWORLD_DATA，保留现场运行参数。脚本只在作业临时目录生成覆盖文件，统一使用 $WORK/outputs/rsi-v1.2。不要使用原先默认 Kimi 的外部 run.sbatch。

首次准备 ALFWorld 用已安装的 $WORK/envs/alfworld，可用 ALF_CONTROL 指定现场其他兼容 venv。沿用 runtime.sh 的模块和已跑通过的 CPython 3.12。仅依赖缺失时用 venv + pip 补齐。准备作业缓存 o200k_base，读取 $ALFWORLD_DATA/json_2.1.1，生成或比对 $WORK/data/rsiforteaching/v1.2/alfworld 下的五份清单。D 保留不用。

```bash
bash scripts/orion/submit.sh prepare
export LOG="$WORK/logs/rsi-v1.2"
cat "$LOG/jobs.tsv"
tail -n 40 "$LOG/rsi-prepare-$(cat "$LOG/prepare.id").out"
```

若只装了旧 96 题，改用下列作业补齐官方 JSON 和 TextWorld 文件，跳过已有文件。两种准备作业不要并行。

```bash
bash scripts/orion/submit.sh prepare download
```

AppWorld 已装好时跳过以下两条。仅当缺少 worker 或主控时，按需选择相应行。

```bash
sbatch -A "$ACCOUNT" -p ioqueue -N 1 -n 1 -c 8 -t 12:00:00 -J world -o "$WORK/logs/%x-%j.out" scripts/appworld/setup.sbatch world
sbatch -A "$ACCOUNT" -p ioqueue -N 1 -n 1 -c 4 -t 04:00:00 -J control -o "$WORK/logs/%x-%j.out" scripts/appworld/setup.sbatch control
```

## 2. 四组 R0 与两套 Expert 采集

确认准备成功，且已按第 3 节配置 Azure Key 后执行。start 并行提交 4 个 GPU Base 和两个三轮 CPU 数组。只有采集调用付费 API。每个环境共用 4B tokenizer 和一套示范。可用 EXPERT_PARALLEL 限制每个数组并发。

```bash
bash scripts/orion/submit.sh start alf08 alf4 app08 app4
squeue -u "$USER"
grep '^R0 ' "$LOG"/rsi-*-base-*.out
```

也可以分开提交。仅运行 Base 用 `bash scripts/orion/submit.sh r0 alf08 alf4 app08 app4`，仅采集用 `bash scripts/orion/submit.sh expert alfworld appworld`。后续 release 复用活动数组或完成的采集，只补缺失轮次。

Orion 的 GPU 作业将 SGLang JIT 缓存放在 `$WORK/downloads/cache/sglang/jit`。推理启动器在作业临时目录给 CUDA 13 运行库和节点实际加载的 NVIDIA 驱动补充链接名，分别供 SGLang 的 `-lcudart` 和 FlashInfer 的 `-lcuda` 使用。驱动链接目录只加入推理进程的 `LIBRARY_PATH`，不改共享 venv、训练启动器或已有 Run 配置。

若启动或采样失败，查看 Slurm 输出中 Starting student inference 指向的 inference.log，核对 `SGLang JIT libcudart.so ->`、`FlashInfer JIT libcuda.so ->` 和最后的链接错误。采样模块可能在服务就绪后才编译，需结合实际生成请求和评测进度确认。对已创建 state.json 的 Base 用 `bash scripts/orion/submit.sh resume alf08 base` 等命令续跑。

Orion 正式 Expert 采集和训练查找来源时都显式指定 `--expert-format json_schema`。Azure Responses 返回必填的 explanation 和 content，前者是基于可见信息的任务说明，后者是唯一执行的动作或 Python 单元。两项通过原有校验后才进入轨迹。部署不接受严格结构化输出时作业报错，不自动降级或追加格式重试。学生、Static 和 Ours 的协议保持不变。

Expert 保持系统消息和初始任务不变，按原生多轮格式追加已执行动作和观察，使用 Azure 默认隐式缓存。按同一 `source_id` 查看相邻调用的 `usage.cached_tokens`，缺失值留空。多轮输入沿用 `json_schema` 目录，切换前按环境核对旧采集和训练引用，避免在已有单条 JSON 输入轨迹的目录中混用两种协议。

切换协议前先确认旧 Expert 数组已停止。新采集写入 `_expert/<环境>/json_schema/seed-42/`，作业 ID、锁和完成标记在 `$LOG/json_schema/`。保留旧目录和调用账本，两套费用按来源分开统计。旧示范和失败均不复用。可先用 `EXPERT_ROUND=1 bash scripts/orion/submit.sh expert alfworld appworld` 只提交正式第一轮。核对后不设 EXPERT_ROUND 再执行 expert，自动补齐其余轮次。此变量只影响 expert 子命令，release 始终检查全部三轮。

简报逐池列出题数、成功率及出现各类情况的任务数和比例。first_generation_limit 取第一个 decision，any_generation_limit 和 format 取任一 decision 的 issue_kind，context_limit 取 agent.stop，repeated_action 表示同题执行过完全相同的去首尾空白动作。重复本身不判错。关注 0.8B 首步大面积截断、服务报错与 worker 失败。低分本身可以放行。Test 留在 Base，简报不显示 Test。

## 3. 凭据与分组放行

首次使用或轮换 Azure Key 时，在个人工作目录对应的 Orion 终端静默输入。set 只更新 $WORK/dep-prep-credentials.env 中的 AZURE_OPENAI_API_KEY，保留原有 Tinker 等条目，文件权限为 600。同一 Linux 账号的其他使用者仍能读取该文件。check 只检查本地配置，不验证服务。

```bash
"$CONTROL/bin/python" scripts/orion/azure_key.py set
"$CONTROL/bin/python" scripts/orion/azure_key.py check
```

提交时无需 export 密钥。Static、Ours 和需要补采的 Expert 作业在计算节点按名称读取 Azure Key，不执行凭据文件内的命令。

### 训练放行前的现场核对

在登录终端只读检查两个启动器和实际使用的 Slime 目录。如果 local YAML 的 slime_path 与下例不同，使用该 YAML 中的路径。

```bash
grep -n 'slime_path' configs/local/*.yaml
grep -nE 'SLIME=|--pwd|PYTHONPATH' "$WORK/scripts/training-python"
SLIME="$WORK/runtimes/rsiforteaching/slime"
grep -nE 'optimizer\.zero_grad\(|custom_before_train_step_hook\(|forward_backward_func\(|optimizer\.step\(' "$SLIME/slime/backends/megatron_utils/model.py"
grep -nE 'should_run_periodic_action|save_checkpoint\(' "$SLIME/train.py"
grep -nE 'save\(rollout_id|save_hf_model_to_path' "$SLIME/slime/backends/megatron_utils/actor.py"
df -h "$WORK"
quota -s
```

在同一训练步内应依次看到 zero_grad、before_train_step_hook、前反向、可跳过的 optimizer.step 和末尾的 zero_grad。核对保存使用零基 rollout_id。顺序不符时先暂停训练放行。首轮用 consumption.jsonl 核对实际更新与样本消费。

df 只能显示文件系统剩余空间。quota 若只显示个人限额或无输出，还要向项目方核对 scratch 项目剩余额度。约 350 GB 只覆盖 HF。按每次保存 4B 状态 50 GB、0.8B 状态 10 GB 粗估，两种尺寸各 36 份 Megatron 状态另需约 2.16 TB。按实际保存大小调整放行规模，保留已有权重和恢复状态。

### 只运行或恢复 R1

已有共享 R0 和两套 R1 Expert 示范时，先确认旧作业已退出，再在已同步的 main 执行。只选部分组时保留对应组名即可。

```bash
bash scripts/orion/submit.sh r1 alf08 alf4 app08 app4
```

每组提交 Expert SFT、Static Teaching、Ours 各一份，默认申请单卡 `testqueue,h200p`。按这三种方法的顺序，0.8B 时限为 2、3、4 小时，4B 为 3、4、6 小时，可显式设置 GPU_TIME。命令只检查 R1 的 json_schema 示范，不补采。跳过队列中的同名或同 ID 作业及上次日志已确认完成 R1 的作业。旧作业仍在运行时先等它退出，随后重跑同一提交命令即可。

计算节点通过 `python -m rsiforteaching.cli run --through-round 1 --resume-if-exists` 执行，保留 Run 的三轮配置。不要用 `python -` 通过标准输入运行工作流，ALFWorld 的 spawn 子进程需要重新导入主模块。

- 无状态且目录为空或不存在时新建。已有状态时检查配置，并从原目录的新 Attempt 继续。
- 在 train 阶段先复用已发布的 checkpoint.json。中断在 E1 前且只有统计文件时从本轮起点重跑 SFT。已有迭代时按 tracker 检查模型、游标和 HF 导出，缺失或出现未完成的 E2 保存时停止检查，不删除文件。
- 在 activate、dev 或 feedback 阶段恢复时不重新训练。两套评测和 Ours 慢反馈结束后停在 `round=2, stage=teaching`，尚未执行 R2。已越过 R1 时不再创建 Attempt。普通 `resume` 默认会继续后续轮次。

### 连续运行三轮

各组简报正常、现场条件满足后按组放行。全部放行时执行

```bash
bash scripts/orion/submit.sh release alf08 alf4 app08 app4
```

分批时按实际确认情况分别执行。

```bash
bash scripts/orion/submit.sh release alf4 app4
bash scripts/orion/submit.sh release alf08 app08
```

Static 和 Ours 各自启动。同环境两个尺寸共享 Expert。每轮 ready 文件指向 collection.json，已完成轮次免等待。脚本按轮记录数组子任务 ID，复用活动子任务，只补交缺失且已不在队列的轮次。Expert GPU 的 afterok 只关联这些实际需要等待的子任务。不要删除日志目录内的提交记录。

CPU 默认使用 ioqueue 24 小时，Expert 每任务 4 核，准备与汇总每任务 8 核。GPU 使用 testqueue,h200p 双分区 16 核单卡，Base 默认 6 小时，训练默认 18 小时。超过时限时可在提交前设置 GPU_QUEUE=h200p 和 GPU_TIME=72:00:00。CPU_QUEUE、CPU_TIME、CPU_CPUS、GPU_CPUS 同样可调。

首次提交默认每个数组同时运行 1 轮，教学并发 4/2，反思并发 2/1。EXPERT_PARALLEL 只限制各自数组，补交的新数组可能与旧数组并行。查看 HTTP 400/429、时延、评分、显存和训练日志。首次出现 student_learning 和 evolution 时核对 high、32768，其他阶段为 medium、16384。限流持续时减少同时运行的作业。不要自动降预算。

## 4. 单 Run 恢复

独立 Expert 采集中断后可用 `TEACH_CONCURRENCY=1 bash scripts/orion/submit.sh expert alfworld` 降低补交任务的并发。只放宽 teaching.concurrency 和 learning.reflection_concurrency，原始配置不变，实际值保存在每次 Attempt 中。学习 batch、任务超时、题集和采样参数仍须一致。若依赖在 GPU 作业提交后才失败，Slurm 可能取消该作业，补采后对已取消且无 state 的 GPU 作业执行 retry。

先查看 jobs.tsv、sacct 和相应 Run 的 state.json，确认旧进程已退出。以下为互斥示例。resume 使用相同配置和来源。仅当 train 阶段有本轮有效的 Megatron iteration 和匹配的 global_dataset_state_dict 游标时加 --resume-training。retry 用于尚未创建 state 的作业，例如数组失败导致的依赖取消。重试 Expert 时仅补缺失采集轮次，需要补采时设置 Azure 密钥。另一尺寸若也被 Slurm 取消，单独 retry。

```bash
cat "$LOG/jobs.tsv"
sacct -X -j "$(cat "$LOG/alf08-ours.id")" --format=JobID,State,Elapsed,ExitCode
bash scripts/orion/submit.sh resume alf08 ours
bash scripts/orion/submit.sh resume alf08 ours --resume-training
bash scripts/orion/submit.sh retry alf4 expert_sft
```

计算节点调用 path 解析 Run。训练入口传 --shared-r0，Expert 另传 --expert-root。expert-path 返回环境级采集目录，collect-expert --round N 使用 4B tokenizer。每轮先用本 Run 当前学生导出，再连续训练两遍。E1 和 E2 分别保存到 hf_{S-1} 与 hf_{2S-1}，S 为监督样本数整除 batch。只激活 E2。不足一批时保留数据并停在 export。

## 5. 汇总

```bash
bash scripts/orion/submit.sh collect
```

完成后查看 $WORK/outputs/rsi-v1.2/results 下的 summary.json 主表、runs.csv、rounds.csv、evaluations.csv 和 costs.csv。完整矩阵应有 16 个 Run、36 次 SFT、72 份 HF、3600 次逻辑教学、3000 次实际教学采集、8636 条去重评测、168/12 次快慢演化。核对作业日志中有无跳过的异常目录。各 Run 的 R0 曲线引用保留，原始评测按来源、池和轮次去重。费用按 cost_source 计一次，consumers 列出使用者。无真实单价时只报用量。缺失用量和缺失的 sacct 分配时长留空。

supervised_target_tokens 在主控用模板全量长度减去生成前缀长度，按一次遍历统计。consumed_supervised_tokens 来自训练中实际参与 loss 的 mask。consumption.jsonl 按 rollout 记录消费、更新和负对数似然，恢复时同一编号取最后一次，loss 按监督 token 加权。dropped_samples 是名义样本位差额。GPU 分配秒数来自 sacct，训练秒数来自各次 Slime 进程计时，遇到缺失的结束记录留空。
