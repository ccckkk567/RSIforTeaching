# Helios 单节点 GH200 部署

适配基线为 `ab8227d`。CPU 组件运行现有工作流、Teacher、Harbor 和 verifier，GPU 组件轮流运行 SGLang 与全参数 SFT。正式清单、评分与 V1 科学参数沿用 main。以下命令用于 Helios 的 Bash。工作区的 CPU 测试不能验证集群资源、容器权限或模型效果。

## 1. 独立 checkout、数据和解释器

在登录节点的新 shell 中执行以下设置。另开 shell 时重新设置变量并激活同一个 CPU 环境。

```bash
export RSI_ROOT=/net/home/plgrid/plgrunqilin/fat01
export RSI_DATA=/net/scratch/hscra/plgrid/plgrunqilin/fat01
export RSI_GROUP=/net/storage/pr3/plgrid/plggdvps/plgrunqilin/fat01/RSIforTeaching
export RSI_REPO="$RSI_ROOT/code/RSIforTeaching-helios"
export RSI_CPU_VENV="$RSI_GROUP/env/rsiforteaching-helios-x86"
export RSI_ARM_SIF="$RSI_DATA/containers/sglang-v0.5.21-arm64.sif"
export RSI_ARM_ENV="$RSI_GROUP/env/slime-arm"
export RSI_MEGATRON="$RSI_GROUP/runtimes/Megatron-LM"
if [ ! -e "$RSI_REPO" ]; then
    git clone --branch hpc/helios https://github.com/ccckkk567/RSIforTeaching.git "$RSI_REPO" || exit 1
fi
cd "$RSI_REPO" || exit 1
test "$(git branch --show-current)" = hpc/helios || exit 1
git status --short --branch
data=$(realpath -e "$RSI_DATA/data/RSIforTeaching") || exit 1
test -d "$data/tasks" || exit 1
if [ -L benchmark_data ]; then
    test "$(realpath -e benchmark_data)" = "$data" || exit 1
elif [ -e benchmark_data ]; then
    echo "Inspect the existing benchmark_data directory before continuing" >&2; exit 1
else
    ln -s "$data" benchmark_data || exit 1
fi
module load GCCcore/13.3.0 Python/3.12.3
if [ ! -d "$RSI_CPU_VENV" ]; then python -m venv "$RSI_CPU_VENV" || exit 1; fi
source "$RSI_CPU_VENV/bin/activate"
python -m pip install -e '.[harbor,teacher,tokenizer,tracking]'
python -c 'import rsiforteaching.config as c; from pathlib import Path; print(c.__file__); assert Path(c.__file__).resolve() == Path("src/rsiforteaching/config.py").resolve()'
command -v apptainer
command -v singularity || export PATH="$RSI_REPO/scripts/helios/bin:$PATH"
df -h "$RSI_GROUP" "$RSI_DATA"
df -i "$RSI_GROUP" "$RSI_DATA"
```

在干净的 Helios checkout 中执行 `git pull --ff-only origin hpc/helios`。独立 CPU 环境需要访问固定的依赖或已有安装缓存。ARM 侧使用已有 SIF、训练 venv、固定 slime 和已打匹配补丁的 Megatron。先核对 `git -C "$RSI_DATA/runtimes/slime" rev-parse HEAD` 为 `e3b669fd1919b12e9c30749cbb11becfd6a271ce`，以及 `git -C "$RSI_MEGATRON" rev-parse HEAD` 和本地补丁与交接记录相符（基线 `ae76c60e6c35d913867d6dd7bad0f30b128b54e7`）。

### Terminal 数据与 SIF

沿用本节的 `benchmark_data` 软链接。已有 1,000 题放在 `$RSI_GROUP/data/RSIforTeaching/tasks/endless-terminals` 时，`prepare` 校验并复用固定 train/dev 清单中的 320 题。数据准备复用 x86 数据 venv 和发布缓存。使用以下变量后，执行[两站共用的准备、样本构建及 array 命令](experiments.md#orion-terminal-数据与镜像)。

```bash
export REPO="$RSI_REPO" DATA_ENV="$RSI_DATA/env/rsi-data-x86" REFS="$RSI_GROUP/references"
export SIF_ROOT="$RSI_DATA/containers/tasks" BASE="$RSI_DATA/containers/base/ubuntu_22.04.sif"
export LOGS="$RSI_GROUP/logs/endless-helios"
mkdir -p "$LOGS"
cpu=(--partition=plgrid --account=plggdvps01-cpu --qos=normal --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=8G)
```

在现有 Helios 基础镜像作业成功后复用 `$BASE`。作业仍在运行时，将实际作业 ID 填入 `BASE_JOB` 再执行共用命令。样本构建和下文 H4 的 Terminal 验收通过后再提交 `0-31%16` 的正式镜像 array。记录两站实际的 x86 基础 SIF 来源和哈希。旧 SWE-Gym SIF 和正在构建的 Verified 镜像继续使用原目录。

## 2. 生成正式与冒烟配置

下面的命令使用稳定的绝对路径并保留已手动配置的文件。Terminal 为每个模型尺寸生成独立 local YAML。每个尺寸的 TP 和 GPU 数须与分配匹配。正式配置采用模板中的 online tracking，冒烟使用独立目录并关闭 tracking。

```bash
python - <<'PY'
import os
from pathlib import Path
import yaml

repo, data, group = (Path(os.environ[k]) for k in ("RSI_REPO", "RSI_DATA", "RSI_GROUP"))
out = repo / "configs/local"
out.mkdir(exist_ok=True)
def save(path, content):
    if path.exists():
        if path.read_text() != content:
            print(f"Keeping existing local file: {path}")
    else:
        path.write_text(content)

for size, revision in {
    "0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
    "4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
}.items():
    template = (repo / "configs/helios.example.yaml").read_text()
    for name, value in (("HELIOS_REPO", repo), ("GROUP", group), ("DATA", data)):
        template = template.replace("/ABS/" + name, str(value))
    local = yaml.safe_load(template)
    local["student"]["model_path"] = str(data / f"models/hfhub/models--Qwen--Qwen3.5-{size}/snapshots" / revision)
    swe = out / f"helios-{size}.yaml"
    save(swe, yaml.safe_dump(local, sort_keys=False))
    terminal = yaml.safe_load(swe.read_text())
    terminal["name"] = "v1-endless-helios"
    save(out / f"helios-terminal-{size}.yaml", yaml.safe_dump(terminal, sort_keys=False))
    if size == "0.8B":
        local.update(name="helios-smoke", output_root=str(group / "outputs/helios-smoke"), rounds=1)
        local["tracking"]["mode"] = "disabled"
        local["student"].update(context_length=8192, generation={"max_tokens": 1024})
        local["training"].update(sequence_length=8192, batch=1, save_interval=1)
        local["teaching"] = {"concurrency": 1, "max_steps": 8}
        local["evaluation"] = {"concurrency": 1, "max_steps": 8}
        save(out / "helios-smoke.yaml", yaml.safe_dump(local, sort_keys=False))
        # H5 uses the first two train tasks and one dev/test; keep their original source paths.
        splitdir = out / "helios-smoke-swe"
        splitdir.mkdir(exist_ok=True)
        paths = {}
        for split, count in (("train", 2), ("dev", 1), ("test", 1)):
            manifest = repo / f"configs/splits/v1/swebench/{split}.txt"
            tasks = [(manifest.parent / line).resolve() for line in manifest.read_text().splitlines()[:count]]
            path = splitdir / f"{split}.txt"
            save(path, "".join(str(task) + "\n" for task in tasks))
            paths[split] = str(path)
        local["benchmark"]["splits"] = paths
        local["name"] = "helios-h5-swe"
        save(out / "helios-h5-swe.yaml", yaml.safe_dump(local, sort_keys=False))
PY

CFG=configs/experiments/swebench-0.8B.yaml
TERMINAL=configs/experiments/terminalbench-0.8B.yaml
LOCAL=configs/local/helios-0.8B.yaml
TERMINAL_LOCAL=configs/local/helios-terminal-0.8B.yaml
SMOKE=configs/local/helios-smoke.yaml
H5=configs/local/helios-h5-swe.yaml
export CFG TERMINAL LOCAL TERMINAL_LOCAL SMOKE H5
export RSI_GPU_COUNT=1 RSI_GPU_CORES=8 RSI_CPU_CORES=16
export RSI_CPU_MEM=96G RSI_GPU_MEM=64G RSI_WALLTIME=00:30:00
```

资源数字是短作业起点。根据预检、站点限制及实际用量设置正式值。共享 walltime 最长 48 小时；整个异构作业持有 GPU allocation，停止推理会给同一作业的训练释放显存。一个实际 run 根由一把 flock 锁保护。每次提交独立选择服务端口和随机 key；撞端口应查作业日志，使用新 allocation 重试。持久配置仅保存读取 endpoint/key 的变量名。

凭据通过集群已有的环境提供。如使用文件，先在 CPU 侧确认实际位置及权限，例如 `test -r "$RSI_ROOT/credentials.env" && export RSI_CREDENTIALS_FILE="$RSI_ROOT/credentials.env"`。Ours 需要 Tinker 凭据；online tracking 使用 SwanLab 凭据或有效登录状态。避免在作业中启用 shell tracing。

## 3. 本地检查、静态预检

在分支 CPU 工作流 venv 内可重复执行。安装固定 Harbor 依赖后运行它的真实 Python 构造检查，生产环境的镜像/权限另由 H4 验收。

```bash
python -m unittest discover -s tests -v
for f in scripts/helios/{*.sh,*.sbatch,inference-python,training-python,bin/singularity}; do
    bash -n "$f" || exit 1
done
python scripts/helios/preflight.py --config "$CFG" --local "$LOCAL" --method ours --split dev --gpus "$RSI_GPU_COUNT" --cpu-memory-mb 98304
python scripts/helios/preflight.py --config "$TERMINAL" --local "$TERMINAL_LOCAL" --method ours --split all --gpus "$RSI_GPU_COUNT" --cpu-memory-mb 98304
```

将 `--split` 换为当前阶段的 train、dev、test 或 all，并将内存换成实际申请的 MiB。镜像源路径为 `$RSI_DATA/containers/tasks`。SWE-Gym、Verified、Endless Terminals 用各自子目录中的 `task_id.sif`，Terminal-Bench 2.1 用根目录中的规范化 `docker_image.sif`。预检遇到缺镜像或不支持的任务契约时，记录题目、期望文件和错误。正式清单保持原样。

## 4. 实机验收

以下命令按阶段分开提交。CPU 使用 plgrid / plggdvps01-cpu / normal，ARM 使用 plgrid-gpu-gh200 / plggdvps01-gpu-gh200 / lip。每次提交都会打印实际 Job ID、squeue 与 tail 命令，等待前一个 GPU 阶段结束后再开始下一个。CPU 侧 H4 可独立运行。

**H1 异构资源**。先跑短作业，确认 CPU 与 ARM 架构、组件/Step、容器设备数及所需的共享路径。训练导入应来自固定 checkout 和指定训练环境。

```bash
bash scripts/helios/submit.sh check --config "$CFG" --local "$SMOKE" -- \
  scripts/helios/inference-python -c 'import platform,sys,torch; print(platform.machine(),sys.executable,torch.__version__,torch.version.cuda,torch.cuda.device_count(),torch.cuda.get_device_name(0))'
bash scripts/helios/submit.sh check --config "$CFG" --local "$SMOKE" -- \
  scripts/helios/training-python -c 'import sys,slime,megatron.core,torch; print(sys.executable,slime.__file__,megatron.core.__file__,torch.cuda.device_count())'
```

**H2 推理、H3 训练与重载**。H2 经过 StudentService，用新 key 检查 HTTP models、普通文本和工具响应，核对错误鉴权、脱敏日志、Step 退出和第二次启动。H3 使用单独生成的算术 SFT fixture，经原来的 messages/tools、slime、Megatron 和 HF 导出路径训练，再校验游标并对新权重发一次请求。fixture 只用于验证训练接口。

```bash
bash scripts/helios/submit.sh check --config "$CFG" --local "$SMOKE" -- \
  python scripts/helios/smoke-gpu.py inference --config "$CFG" --local "$SMOKE"
bash scripts/helios/submit.sh check --config "$CFG" --local "$SMOKE" -- \
  python scripts/helios/smoke-gpu.py training --config "$CFG" --local "$SMOKE"
```

**H4 Harbor**。在登录节点已设置上述变量的 shell 中申请一个独立的 x86 交互 Step。已有获批 CPU 计算 shell 时可以直接使用。

```bash
srun --partition=plgrid --account=plggdvps01-cpu --qos=normal \
  --nodes=1 --ntasks=1 --cpus-per-task="$RSI_CPU_CORES" --mem="$RSI_CPU_MEM" \
  --time="$RSI_WALLTIME" --pty bash -l
```

在分配到的 CPU shell 执行：

```bash
cd "$RSI_REPO"
module load GCCcore/13.3.0 Python/3.12.3
source "$RSI_CPU_VENV/bin/activate"
command -v singularity >/dev/null || export PATH="$RSI_REPO/scripts/helios/bin:$PATH"
for split in train test; do
    python scripts/helios/smoke-harbor.py --config "$CFG" --local "$SMOKE" \
      --split "$split" --output "$RSI_GROUP/outputs/helios-smoke/harbor" || exit 1
done
python scripts/helios/smoke-harbor.py --config "$CFG" --local "$SMOKE" \
  --split train --output "$RSI_GROUP/outputs/helios-smoke/harbor" --isolation
```

Terminal 验收沿用同一脚本。在[核对共享主机网络、挂载与站点策略](experiments.md#terminal-本地-sif-验收)后，先验证已建好的两题。每题 Oracle 必须返回 1，两个串行的隔离 Nop trial 必须都返回 0 且写入各自的 marker。Terminal-Bench 2.1 的既有镜像可在同一 CPU Step 验证 verifier。

```bash
OUT="$RSI_GROUP/outputs/helios-smoke/harbor"
head -n 2 configs/splits/v1/terminalbench/train.txt | while read -r rel; do
    python scripts/helios/smoke-harbor.py --config "$TERMINAL" --local "$TERMINAL_LOCAL" \
      --split train --task "${rel##*/}" --output "$OUT" --oracle --expect-reward 1 || exit 1
    python scripts/helios/smoke-harbor.py --config "$TERMINAL" --local "$TERMINAL_LOCAL" \
      --split train --task "${rel##*/}" --output "$OUT" --isolation --expect-reward 0 || exit 1
done
python scripts/helios/smoke-harbor.py --config "$TERMINAL" --local "$TERMINAL_LOCAL" \
  --split test --output "$OUT"
```

记录实际任务、SIF、verifier 和清理日志。若 fakeroot mode 4 失败，保留任务 ID、版本与实际错误，并暂停该任务的正式执行。[Apptainer fakeroot](https://apptainer.org/docs/user/1.5/fakeroot.html)

**H5 短闭环**。确认独立 smoke 清单中的四个任务都有可用镜像。运行后检查实际写出的 train 样本数、Megatron checkpoint、HF 导出、重载、dev、feedback 和 test。无成功示范时状态机允许跳过训练，应记录未覆盖的阶段，保留 H3 的独立证据。

```bash
bash scripts/helios/submit.sh run --config "$CFG" --local "$H5" --method ours
```

## 5. 正式提交、状态与恢复

正式提交前须在实际申请的资源上验证对应尺寸的 65536 上下文、并发 4、全参数 BF16、global/micro batch 32/1 和阶段所需镜像。可以在独立 smoke 输出根用正式预算和代表性长样本核对显存、训练和时长；短算术样本不足以证明长序列能力。TP/PP 等仅按实测显式调整。不要使用默认 30 分钟短作业时限启动长实验。

```bash
# 设置已验证的 RSI_WALLTIME、RSI_GPU_COUNT、CPU/GPU 内存与 local 中的并行度后
bash scripts/helios/submit.sh run --config "$CFG" --local "$LOCAL" --method ours
# Terminal 与同尺寸的独立 local 配对
bash scripts/helios/submit.sh run --config "$TERMINAL" --local "$TERMINAL_LOCAL" --method ours
squeue -u "$USER"
# 复制提交输出中的实际编号
read -rp 'Helios job ID: ' jid
sacct -j "$jid" --format=JobID,JobName,Partition,State,ExitCode,Elapsed
tail -f "$RSI_GROUP/logs/helios/$jid.out"
```

切换领域、尺寸时成对替换实验入口与模型 local YAML。每次 allocation 的 Step 记录和 CPU 临时目录位于 `$RSI_GROUP/logs/helios/attempts/`。对已完整落盘的阶段边界，保持同一配置后提交：

```bash
bash scripts/helios/submit.sh run --config "$CFG" --local "$LOCAL" --method ours --resume
```

同轮训练中断时，先确认该轮 `megatron/latest_checkpointed_iteration.txt`、对应 `iter_*` 和 `rollout/global_dataset_state_dict_<iteration>.pt` 一致，且 state 的 stage 为 train。以下示例用于第 1 轮：

```bash
RUN="$RSI_GROUP/outputs/helios/v1-helios/swebench-verified/qwen3.5-0.8B/ours"
bash scripts/helios/submit.sh train --run-dir "$RUN" --round 1 --resume-training
# 训练阶段成功后，再提交上面的 run --resume 继续 activate 与评估
```

教学抛错或协程取消时会等待已开始的反思和 batch，并保留原错误；只有教学正常返回才执行轮末 tail。Slurm 硬杀仍可能打断文件写入。恢复前核对 state、已完成 trial、reflection 的 experience_ids、Memory、Teacher 版本、计数和 checkpoint。已有结果继续按原 Harbor 规则处理。

**验收记录**：本分支包含部署代码、CPU 回归和实机入口。H1–H5、站点异构 QoS、CPU→ARM 通信、SIF 的 fakeroot/writable-tmpfs、训练与 HF 重载、正式长上下文资源和 walltime 均需要 Helios 的实际执行记录。
