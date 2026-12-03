# Helios 正式 SWE 实验

批次 `formal-swegym-scratch-20261203-03` 在两份 `configs/deployments/helios/formal-swebench-*.yaml` 中定义。0.8B 和 4B 各自从原始 HF 权重、seed Skills 和第 0 轮 Dev64 开始，使用 `ours` 完成教学、SFT、评估和最终 Test500。首次提交使用 `run`，后续使用同一配置和 `--resume`。旧 GROUP 实验作为历史数据保留。

## 数据和运行环境

代码和凭据位于 HOME。活跃输出位于 `$RSI_DATA/outputs/helios`。先在普通 CPU 作业中用 rsync 复制已部署的 SWE 任务、wheelhouse、实际使用的 ARM 环境和带补丁的 Megatron。已位于物理 SCRATCH 的资源直接复用。同步前查看当前配额和源、目的的真实路径。仓库的 `benchmark_data` 在使用旧入口的作业停止后切换；保留两套 SWE 目录名及已有 TB 数据入口。

提交脚本默认使用 `$RSI_DATA/env/rsiforteaching-x86`、`$RSI_DATA/env/slime-arm`、`$RSI_DATA/runtimes/Megatron-LM` 和 `$RSI_DATA/runtime-assets/harbor-wheelhouse`。实际 ARM 环境和 Megatron 可分别通过 `RSI_ARM_ENV` 和 `RSI_MEGATRON` 指定。训练容器内的 Python 前缀仍是 `/opt/sglang`。环境副本的解释器链接、pyvenv.cfg 和 .pth 中的路径须与实际部署一致。

## 作业与日志

正式作业申请 CPU normal 和 GH200 lip 两个组件。CPU 节点保留 Harbor sandbox 和 Apptainer 构建临时空间。GPU 节点为每个 Step 在宿主 /tmp 创建独立 HOME，挂载为容器内 /home/rsi，供 FlashInfer 等通过 HOME 选择目录的依赖写入。容器内的 /tmp 继续承载 Triton、Torch Extensions 和 Ray 临时文件。容器退出时 GPU shell 清理本 Step 的 HOME，硬终止时可能遗留节点本地临时文件。

Slurm 主日志在 `$RSI_DATA/logs/helios/<JobID>.out`。正式命令取得实验写锁后建立 `<RUN>/logs/attempts/<JobID.random>/`；恢复起点和运行日志路径见主日志。CPU 临时文件、推理和训练输出、Teacher 调用、SwanLab 本地记录及跨节点 Step 身份记录都在这一次的目录。standalone evaluate 在自己的 UUID 目录记录应用日志，launcher 协调目录单独保留。

每次正式启动建立新 SwanLab run，轮末只上报本次完成的结果。离线 summarize 可跨 attempt 汇总同一实验。实验根保留配置、state、评分、轨迹、Memory、Skills、训练数据及 checkpoint，恢复规则见[实验设置](experiments.md)。停止写入后，按批次、模型和方法将整个实验和相关 Slurm 主日志归档到 GROUP。正常续跑仍使用原 SCRATCH 根。
