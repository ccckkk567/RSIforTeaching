# Helios 正式 SWE 实验

批次 `formal-swegym-scratch-20261203-03` 在两份 `configs/deployments/helios/formal-swebench-*.yaml` 中定义。0.8B 和 4B 各自从原始 HF 权重、seed Skills 和第 0 轮 Dev64 开始，使用 `ours` 完成教学、SFT、评估和最终 Test500。首次提交使用 `run`，后续使用同一配置和 `--resume`。旧 GROUP 实验作为历史数据保留。

## 数据和运行环境

代码和凭据位于 HOME。活跃输出位于 `$RSI_DATA/outputs/helios`。先在普通 CPU 作业中用 rsync 复制已部署的 SWE 任务、wheelhouse 和带补丁的 Megatron。已位于物理 SCRATCH 的资源直接复用。同步前查看当前配额和源、目的的真实路径。仓库的 `benchmark_data` 在使用旧入口的作业停止后切换；保留两套 SWE 目录名及已有 TB 数据入口。

提交脚本默认使用 `$RSI_DATA/env/rsiforteaching-x86`、`$RSI_DATA/env/slime-arm`、`$RSI_DATA/runtimes/Megatron-LM` 和 `$RSI_DATA/runtime-assets/harbor-wheelhouse`。实际 ARM 环境和 Megatron 可分别通过 `RSI_ARM_ENV` 和 `RSI_MEGATRON` 指定。训练容器内的 Python 前缀仍是 `/opt/sglang`。环境副本的解释器链接、pyvenv.cfg 和 .pth 中的路径须与实际部署一致。

## 作业与日志

正式作业申请 CPU normal 和 GH200 lip 两个组件。CPU 节点保留 Harbor sandbox 和 Apptainer 构建临时空间。GPU 节点为每个 Step 在宿主 /tmp 创建独立 HOME，挂载为容器内 /home/rsi，供 FlashInfer 等通过 HOME 选择目录的依赖写入。容器内的 /tmp 继续承载 Triton、Torch Extensions 和 Ray 临时文件。容器退出时 GPU shell 清理本 Step 的 HOME，硬终止时可能遗留节点本地临时文件。

Slurm 主日志在 `$RSI_DATA/logs/helios/<JobID>.out`。正式命令取得实验写锁后建立 `<RUN>/logs/attempts/<JobID.random>/`；恢复起点和运行日志路径见主日志。CPU 临时文件、推理和训练输出、Teacher 调用、SwanLab 本地记录及跨节点 Step 身份记录都在这一次的目录。standalone evaluate 在自己的 UUID 目录记录应用日志，launcher 协调目录单独保留。

每次正式启动建立新 SwanLab run，轮末只上报本次完成的结果。离线 summarize 可跨 attempt 汇总同一实验。实验根保留配置、state、评分、轨迹、Memory、Skills、训练数据及 checkpoint，恢复规则见[实验设置](experiments.md)。停止写入后，按批次、模型和方法将整个实验和相关 Slurm 主日志归档到 GROUP。正常续跑仍使用原 SCRATCH 根。

## 在 SCRATCH 构建 ARM 训练镜像

单个普通 GH200 作业从现有 ARM SIF 复制基础环境，使用 SCRATCH 中固定的 slime 和已打补丁的 Megatron 源码完成安装。默认创建逻辑大小 128 GiB、含 1,048,576 个内部 inode 的 sparse ext3 文件。安装缓存、Rust 和编译临时文件位于镜像内。实际空间占用可用 `du -h` 查看。

在登录节点更新 Helios checkout 并提交。第一次 ext3 挂载会实际检验站点支持情况。运行中的教学作业可以继续。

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

先确认每个实验原作业已经结束，避免两个作业同时占用同一个 run。

```bash
squeue -u "$USER" -n rsi-helios -o '%.18i %.18P %.10T %.10M %.10l %R'
```

```bash
(
set -e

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

for size in 0.8B 4B; do
    bash scripts/helios/submit.sh run \
        --config "configs/experiments/swebench-$size.yaml" \
        --local "configs/deployments/helios/formal-swebench-$size.yaml" \
        --method ours --resume
done
)
```

两个实验共用只读镜像，分别恢复自身已保存的进度。CPU 侧继续读取固定 slime checkout 的模型参数脚本，训练进程使用镜像内匹配的 train.py 和已安装的 Megatron。变更这些源码或补丁后需同步重建镜像。只有中断在同轮训练且已有匹配的 checkpoint 和数据游标时，才给该组续跑加上 `--resume-training`。镜像安装成功后的 SFT 验证由正式实验完成。
