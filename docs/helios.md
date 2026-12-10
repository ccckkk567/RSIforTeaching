# Helios 正式 SWE 实验

批次 `formal-swegym-scratch-20261203-03-ctx1` 在两份 `configs/deployments/helios/formal-swebench-*.yaml` 中定义。0.8B 和 4B 各自从原始 HF 权重、seed Skills 和第 0 轮 Dev64 开始，使用 `ours` 完成教学、SFT、评估和最终 Test500。首次提交使用 `run`，后续使用同一配置和 `--resume`。旧 GROUP 实验作为历史数据保留。

## 数据和运行环境

代码和凭据位于 HOME。活跃输出位于 `$RSI_DATA/outputs/helios`。先在普通 CPU 作业中用 rsync 复制已部署的 SWE 任务、wheelhouse 和带补丁的 Megatron。已位于物理 SCRATCH 的资源直接复用。同步前查看当前配额和源、目的的真实路径。仓库的 `benchmark_data` 在使用旧入口的作业停止后切换；保留两套 SWE 目录名及已有 TB 数据入口。

提交脚本默认使用 `$RSI_DATA/env/rsiforteaching-x86`、`$RSI_DATA/env/slime-arm`、`$RSI_DATA/runtimes/Megatron-LM` 和 `$RSI_DATA/runtime-assets/harbor-wheelhouse`。实际 ARM 环境和 Megatron 可分别通过 `RSI_ARM_ENV` 和 `RSI_MEGATRON` 指定。训练容器内的 Python 前缀仍是 `/opt/sglang`。环境副本的解释器链接、pyvenv.cfg 和 .pth 中的路径须与实际部署一致。

## 作业与日志

正式作业申请 CPU normal 和 GH200 lip 两个组件。CPU 节点保留 Harbor sandbox 和 Apptainer 构建临时空间。每个 GPU Step 仍使用节点本地的独立 HOME，挂载到容器的 `/home/rsi`，供 FlashInfer 等依赖写入。推理 Step 的临时目录保持原配置。

训练 Step 将 Apptainer 的 `--workdir` 设为 SCRATCH 上的 `$RSI_STEP_DIR/runtime`。容器的 `/tmp` 和 `/var/tmp` 分别由其中的 `tmp` 和 `var_tmp` 承载。Ray、Triton、Torch Extensions 和 XDG 继续使用原有的 `/tmp` 路径，Inductor 显式使用 `/tmp/torchinductor`。此设置不改变 `/dev/shm` 或 Ray 预算，仍受 SCRATCH 容量和 inode 配额约束。

容器退出后，入口清理本 Step 的 runtime 和 GPU HOME，并返回原退出码。临时 Ray 内部日志随 runtime 清理。Step 身份文件、训练主日志、SwanLab、数据及 checkpoint 保留。若 SIGKILL 或节点故障留下 runtime，仅在确认对应作业和 Step 均已结束后，按该次训练日志中 `Helios training runtime` 打印的精确路径手工清理。不要删除其父目录。

Slurm 主日志在 `$RSI_DATA/logs/helios/<JobID>.out`。正式命令取得实验写锁后建立 `<RUN>/logs/attempts/<JobID.random>/`；恢复起点和运行日志路径见主日志。CPU 临时文件、推理和训练输出、Teacher 调用、SwanLab 本地记录及跨节点 Step 身份记录都在这一次的目录。standalone evaluate 在自己的 UUID 目录记录应用日志，launcher 协调目录单独保留。

每次正式启动建立新 SwanLab run，轮末只上报本次完成的结果。离线 summarize 可跨 attempt 汇总同一实验。实验根保留配置、state、评分、轨迹、Memory、Skills、训练数据及 checkpoint，恢复规则见[实验设置](experiments.md)。停止写入后，按批次、模型和方法将整个实验和相关 Slurm 主日志归档到 GROUP。正常续跑仍使用原 SCRATCH 根。

## 在 SCRATCH 构建 ARM 训练镜像

单个普通 GH200 作业从现有 ARM SIF 复制基础环境，使用 SCRATCH 中固定的 slime 和已打补丁的 Megatron 源码完成安装。默认创建逻辑大小 128 GiB、含 1,048,576 个内部 inode 的 sparse ext3 文件。安装缓存、Rust 和编译临时文件位于镜像内。实际空间占用可用 `du -h` 查看。

先确认使用原 checkout 的作业都已退出，再在登录节点更新并提交构建。旧作业仍在运行时只做 `git fetch`，不要更新它们正在读取的文件。第一次 ext3 挂载会实际检验站点支持情况。已有可用镜像时直接复用。

```bash
(
set -e

RSI_ROOT=/net/home/plgrid/plgrunqilin/fat01
RSI_DATA=/net/scratch/hscra/plgrid/plgrunqilin/fat01

cd "$RSI_ROOT/code/RSIforTeaching"
git switch hpc/helios
git pull --ff-only origin hpc/helios
mkdir -p "$RSI_DATA/logs/helios"

sbatch \
    --chdir="$PWD" \
    --output="$RSI_DATA/logs/helios/build-slime-ext3-%j.out" \
    scripts/helios/build-slime-ext3.sbatch \
    "$RSI_DATA/containers/slime-arm.img" 128
)
```

把 BUILD_JOB 换成提交返回的作业号，查看构建进度和最终状态。

```bash
BUILD_JOB=实际作业号
LOGS=/net/scratch/hscra/plgrid/plgrunqilin/fat01/logs/helios

squeue -j "$BUILD_JOB" -o '%.18i %.18P %.10T %.10M %.10l %R'
tail -n 50 -F "$LOGS/build-slime-ext3-$BUILD_JOB.out"
```

```bash
sacct -X -j "$BUILD_JOB" --format=JobID,State,Elapsed,ExitCode
```

安装成功后发布成品，日志末行含 `TRAINING IMAGE READY`，Slurm 状态应为 `COMPLETED / 0:0`。失败或超时会保留本次 `.building-<JOBID>` 和日志。已有成品受到保护，再次构建可指定另一个 .img 文件名。安装版本和源码记录在镜像内的 /env/requirements-installed.txt 和 /env/rsi-build-metadata.json。

## 用只读训练镜像续跑当前两组实验

以下普通提交适用于共用原 checkout 的旧作业均已退出、且原 checkout 已快进到指定修复提交的情形。0.8B 作业 27373618 完成第 1 轮 SFT 的 114 次更新，导出 hf_113、写入 checkpoint.json 并进入 Dev，之后达到 6 小时时限。4B 作业 27373620 在本轮教学收尾时有三条 Rollout Reflection 超出上下文预算。先查看各自当前的 state 和同轮 checkpoint，再分别恢复，已 done 的实验无需提交。

```bash
squeue -u "$USER" -n rsi-helios -o '%.18i %.18P %.10T %.10M %.10l %R'
sacct -X -j 27373618,27373620 --format=JobID,State,Elapsed,Timelimit,ExitCode
```

```bash
(
set -e
size=0.8B  # 恢复 4B 时改为 4B，并重新执行整个块。
flags=(--resume)
# 仅在该模型有有效的同轮训练迭代和游标时，使用 flags+=(--resume-training)。

export RSI_ROOT=/net/home/plgrid/plgrunqilin/fat01
export RSI_DATA=/net/scratch/hscra/plgrid/plgrunqilin/fat01
export RSI_GROUP=/net/storage/pr3/plgrid/plggdvps/plgrunqilin/fat01/RSIforTeaching
export RSI_CPU_VENV="$RSI_DATA/env/rsiforteaching-x86"
export RSI_CREDENTIALS_FILE="$RSI_ROOT/credentials.env"
export RSI_ARM_ENV="$RSI_DATA/containers/slime-arm.img"
export RSI_MEGATRON="$RSI_DATA/runtimes/Megatron-LM"
export RSI_CPU_CORES=16 RSI_CPU_MEM=96G
export RSI_GPU_COUNT=1 RSI_GPU_CORES=8 RSI_GPU_MEM=128G
export RSI_WALLTIME=06:00:00

module load GCCcore/13.3.0 Python/3.12.3
cd "$RSI_ROOT/code/RSIforTeaching"
test -f "$RSI_ARM_ENV"

bash scripts/helios/submit.sh run \
    --config "configs/experiments/swebench-$size.yaml" \
    --local "configs/deployments/helios/formal-swebench-$size.yaml" \
    --method ours "${flags[@]}"
)
```

两个实验共用只读镜像，分别恢复自身已保存的进度。CPU 侧继续读取固定 slime checkout 的模型参数脚本，训练进程使用镜像内匹配的 train.py 和已安装的 Megatron。变更这些源码或补丁后需同步重建镜像。只有中断在同轮训练且已有匹配的 checkpoint 和数据游标时，才给该组续跑加上 `--resume-training`。镜像安装成功后的 SFT 验证由正式实验完成。

## 单卡 SFT 的 Ray 预算与恢复

提交脚本和 GPU Step 通过 Slurm 的显式导出名单传递 GPU 组件的 `RSI_GPU_CORES` 和 `RSI_GPU_MEM`。训练入口使用这两个值和本 Step 实际请求的 `RSI_STAGE_GPUS`，通过 Apptainer 将 `RAY_OVERRIDE_RESOURCES` 传给容器内的本地 Ray。推理沿用原配置。申请 8 核、1 GPU、128 GiB 主机内存时，Ray 登记 8 CPU、1 GPU，将主机内存的 3/4（96 GiB）用于逻辑调度、1/16（8 GiB）分给对象存储，留出 24 GiB。逻辑预算不代表实际占用，也不限制单个进程的峰值。新 attempt 的训练日志用 `Helios training Ray budget` 记录传入值，随后用实际 iteration 和 loss 判断训练是否前进。

资源变更通过启动环境生效。使用原 checkout、原 Run 和现有只读 `slime-arm.img`，无需迁移配置。若 4B 等作业仍使用该 checkout，可先 fetch 并用 Slurm 的 `afterany` 依赖排队，待所有占用者退出后再快进到指定提交。原 Run 的 wrapper 绝对路径须保持不变。

第 1 轮训练中断时，若 `checkpoints/round_001` 不存在、为空或只有空的 `megatron/`，使用 `run --resume` 从本轮原始 Student 权重启动 SFT，沿用已导出的数据。只有 tracker 指向实际保存的同轮训练迭代且存在对应的数据游标时，才加 `--resume-training`。若已有完整 `checkpoint.json` 和有效 HF 模型目录，普通恢复会复用训练结果。若只有零散文件，先辨认并保留残留，不修改阶段或删除 Run。

只有在原作业已退出、已确认该轮没有有效 checkpoint 且残留阻止恢复时，才将该轮目录改名保存，名称带旧作业号，不覆盖已有备份。4B 若仍在教学，用普通恢复。作业状态为 COMPLETING 时仍需等待。

在登录节点查看新作业的主日志。主日志出现 `Starting training:` 后，将其后的完整路径用于第二条 tail 命令。

```bash
read -rp '新作业 JobID: ' JOB
tail -n 50 -F "/net/scratch/hscra/plgrid/plgrunqilin/fat01/logs/helios/$JOB.out"
# Ctrl+C 后执行下两行
read -rp 'Starting training 打印的完整路径: ' TRAIN_LOG
tail -n 80 -F "$TRAIN_LOG"
```

## 单卡 SFT 的显存与梯度

Helios 的训练 wrapper 保留 65536 上下文、batch 32、microbatch 1、BF16 和全参数训练。每个 token 仍经过完整 Transformer。首个训练 step 在实际 GPTModel 上安装原生 output processor。它按 slime 已移位的 loss mask 选择预测位置，每块至多 256 个位置。原生 LM Head 继续使用原权重及其梯度累积实现，按模型原规则缩放 logits，再转换到 FP32、应用 rollout 温度，对完整词表算目标 token 的 log-probability。分块结果按原序列位置返回，mask 权重只由原 reducer 使用一次。各 microbatch 累计 token loss 的和，由原训练 schedule 按整个优化步的 token 数归一化。

head 到交叉熵的每块计算在 backward 中重算，decoder 使用 `full/uniform/1` 逐层重算。两者降低需保留的中间张量，代价是额外计算。训练容器从只读项目的 `src` 导入扩展，并设置 `PYTORCH_ALLOC_CONF=expandable_segments:True`。现有 Ext3、Ray、SCRATCH runtime 和保存的实验 YAML 均可复用。

验收时先查看训练日志中的 `Helios training runtime`、Ray 预算和 actor 打印的 `masked-head-v1 installed`。随后确认首个完整 optimizer step 结束并有有限的 loss 和 grad_norm，再观察后续样本、checkpoint、HF 导出和 Dev。单个 microbatch 的进度不能证明已经更新权重。4B 最长样本的显存占用仍需实机验证。

### 首步 NaN 的兼容性修正

作业 27352386 到达 32/32，随后 Megatron 在通信前发现本地 bucket 梯度范数为 NaN，首个 optimizer update 未完成。bucket 编号无法定位具体层。融合权重梯度累计是这次排除的兼容性变量，根因仍待验证。

wrapper 使用 `--no-gradient-accumulation-fusion` 在构造模型前关闭线性层权重梯度计算与累计的融合。DDP 继续向 FP32 主梯度累计 32 个 microbatch，原归一化和优化器保持不变。采用此开关的其他线性层也受影响，显式权重梯度可能增加峰值显存、计算开销，并改变舍入。首次安装日志中，args、模型 config 及 Head 的 fusion 应均为 False，`accumulate_allreduce_grads_in_fp32` 应为 True。训练应完成首个更新，记录有限 loss、grad_norm，并继续下一步。

所有 step 共用的基础诊断记录 microbatch loss 和所选 Head 输入梯度是否有限。仅当原生 finalizer 报告 bucket 的 NaN/Inf 检查失败时才打印摘要。索引从 0 开始，`not_observed` 表示缺少观测。先看 loss，再看 `selected_head_input_grad_finite` 确定异常是否到达 Head 反向边界。最多列出 8 个可见 `main_grad` 非有限的参数。共享权重可能收到多条梯度贡献，参数名只能帮助缩小范围。若可见切片均有限，保留原异常，结合 bucket 缓冲区及范数继续定位。诊断不会修改梯度或跳过失败。

### 标准全注意力后端与 Decoder 首步记录

0.8B 作业 27372820 已关闭融合。32 个微批的 loss 和所选 Head 输入梯度均有限，随后仍在更新前发现梯度桶 NaN。摘要中的 embedding 和早期 GDN 参数按遍历顺序列出，无法据此判定 NaN 起点。

训练 wrapper 采用固定版 Slime Qwen3.5 示例的 `--attention-backend flash`，用于标准全注意力。GDN 沿用 FLA 及其原有算子选择，SGLang 推理参数未改。[上游报告](https://github.com/NVIDIA/TransformerEngine/issues/3956)在 H800、packed THD、head dimension 256、TE 2.18 加载 cuDNN 9.14 时发现 FusedAttention 反向数值偏差，最小用例没有 NaN。Helios 使用 ARM GH200，现场加载的 cuDNN 版本尚未确认。

恢复后先看 actor 日志中的 `attention_backend=flash`、`config_attention_backend=flash` 及 GDN 实例的 `qwen_gdn_backend=fla`。再看 `Helios TE FlashAttention returned` 及 backend 版本，确认 TE 确实调用了该分支。安装记录或仅打印配置都不能确认实际调用。保留框架的加载或执行错误，不自动切回 auto。

新 actor 首个实际优化步额外检查每层、self_attention 和 MLP 的输入、输出及其梯度，包括未监督行和 padding。正常运行不逐层打印。重算沿用原微批编号。若原生 bucket 检查失败，保留原摘要，并按回调顺序报告首次观测到的异常边界和最多 8 条异常记录。原始 forward 与重算分别标记，未观测的字段保持 `not_observed`。输入梯度可能含残差贡献，观测顺序不能单独证明具体 kernel 的因果责任。若所有已观测边界均有限，应进一步检查参数权重梯度和累计缓冲区。

以完整 optimizer update、有限 loss 和 grad_norm、进入下一训练步为验收依据。下一步开始时会打印 `first-step decoder diagnostics disabled` 并移除层级观察。保留 masked Head 及原生检查。首步耗时包含诊断开销，不作为正常吞吐。后续照常观察 checkpoint、HF 导出和 Dev。

## 4B 教学收尾时的 Reflection 预算

作业 27373620 的三条错误显示的是完整渲染输入加预留输出。当前窗口 262144、输出预留 16384，输入最多 245760 token。代码逐请求从配置计算预算，并用同一个 Tinker renderer 计入 system、Skills、Memory、轨迹、JSON 包装和特殊 token。超限判定发生在采样前。仅凭这三条总数无法判断主要占用来自哪些字段。

仅 Rollout Reflection 使用 `rollout-evidence-v1`。能放下的原请求原样发送。超限时才创建副本，将同一步与 accepted 完全规范化等价的 proposal.response 或 Teacher 决策中的 task_response 替换为本请求内的引用。不同的提案保留。仍超限时，先截取长 reasoning，再按需截取 observation 的 stdout/stderr。各类共用一个保留字符数上限，两端取原文，中间显式标注本次省略。最低分别保留 1024 和 2048 个 Unicode 字符，短字段不变。每类从最低可用候选出发最多细搜 6 次，使用实测合格的候选。最终仍超限则记录 context_limit，不采样、不提交空经验。

对于超限请求，主日志打印 `Reflection input:` 及适配前后长度，reflection.json 的 call.input_budget 保存实际模式、是否有损和各字段的字符计数（不含新增标记）。被省略的内容对该次 Teacher 不可见，可能影响之后的经验和 Skills。原始文件、SFT 样本来源、受保护字段以及 Evolution 和 Student-learning Reflection 的输入规则保持原样。

若 4B 仍在 teaching，用普通 `--resume` 复用已持久化的有效任务结果、补齐失败或缺失的 Reflection；缺少有效结果的任务由原流程处理。旧错误保留在 previous_attempts。以当前轮有效 result、成功提交的 experience_ids 和阶段推进验收，不能用 reflections=253 推算已评分任务数。剩余 Evolution 可能不产生新版本。0.8B 独立按当前阶段恢复，只有在当前轮 train 中确有匹配迭代与数据游标时才加 `--resume-training`。
