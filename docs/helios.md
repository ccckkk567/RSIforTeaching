# Helios 单节点 GH200 部署

适配基线为 `ab8227d`。CPU 组件运行现有工作流、Teacher、Harbor 和 verifier，GPU 组件轮流运行 SGLang 与全参数 SFT。正式清单、评分与 V1 科学参数沿用 main。以下命令用于 Helios 的 Bash。工作区的 CPU 测试不能验证集群资源、容器权限或模型效果。

正式 SWE 作业复用集群现有 checkout、CPU 环境、模型和 SIF。每个 Harbor 环境在 CPU 节点的作业私有临时目录中解包一次 SIF；Agent 和共享 verifier 使用同一份可写状态。环境停止后释放 Sandbox。下文第 1–4 节为初次部署及按需排错的历史示例。

## 1. 独立 checkout、数据和解释器

先将分支推送到 origin。在登录节点的新 shell 中执行以下设置。另开 shell 时重新设置变量并激活同一个 CPU 环境。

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

若分支已有新的提交，请在干净的 Helios checkout 中执行 `git pull --ff-only origin hpc/helios`。独立 CPU 环境需要访问固定的依赖或已有安装缓存。ARM 侧使用已有 SIF、训练 venv、固定 slime 和已打匹配补丁的 Megatron；运行时无需安装软件。先核对 `git -C "$RSI_DATA/runtimes/slime" rev-parse HEAD` 为 `e3b669fd1919b12e9c30749cbb11becfd6a271ce`，以及 `git -C "$RSI_MEGATRON" rev-parse HEAD` 和本地补丁与交接记录相符（基线 `ae76c60e6c35d913867d6dd7bad0f30b128b54e7`）。

## 2. 生成正式与冒烟配置

下面的生成命令使用稳定的绝对路径。重新执行时会复用相同内容，遇到已手动调过的文件会报告路径。每个尺寸可分别调整 TP 和每节点 GPU 数；这些值须与分配匹配。正式配置采用模板中的 online tracking，冒烟使用独立目录并关闭 tracking。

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
            raise SystemExit(f"Review existing local file: {path}")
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
    save(out / f"helios-{size}.yaml", yaml.safe_dump(local, sort_keys=False))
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
SMOKE=configs/local/helios-smoke.yaml
H5=configs/local/helios-h5-swe.yaml
export CFG TERMINAL LOCAL SMOKE H5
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
```

将 `--split` 换为当前阶段的 train、test 或 all，并将内存值换成实际申请的 MiB。每个阶段逐题检查。镜像源路径为 `$RSI_DATA/containers/tasks`；SWE-Gym、Verified、Endless Terminals 用各自子目录中的 task_id.sif，Terminal-Bench 2.1 用根目录中的规范化 docker_image.sif。预检遇到缺镜像或任务要求当前后端不支持的能力，应记录题目、期望文件、能力和错误。正式清单保持原样。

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

**H4 Harbor**。作业 27231755 已在 Helios 验证 mode 4 可以从已有 SWE SIF 创建 Sandbox、执行命令并写入日志。正式作业使用 CPU 启动脚本设置的 Sandbox 根与参数转发器；Harbor bootstrap 和 verifier 的实机结果以正式 trial 日志为准。

**H5 短闭环**。确认独立 smoke 清单中的四个任务都有可用镜像。运行后检查实际写出的 train 样本数、Megatron checkpoint、HF 导出、重载、dev、feedback 和 test。无成功示范时状态机允许跳过训练，应记录未覆盖的阶段，保留 H3 的独立证据。

```bash
bash scripts/helios/submit.sh run --config "$CFG" --local "$H5" --method ours
```

## 5. 正式提交、状态与恢复

两个 SWE Ours 实验沿用 `v1-helios-sandbox` 和上次保存的本地配置。首次恢复前，按 `scripts/helios/harbor-runtime-requirements.txt` 一次性下载通用 wheels，并将该文件以 `requirements.txt` 放在同一目录 `$RSI_GROUP/runtime-assets/harbor-wheelhouse`。先恢复 0.8B，观察正式 Agent 请求和 verifier 评分，再恢复 4B。旧 `v1-helios` 运行保留作故障诊断。

每个 Sandbox 使用镜像内的 Python 离线安装控制服务，随后运行任务 setup hook 和 Harbor 原版服务。HOME 指向容器的 `/root`。允许公共网络的环境使用 CPU 节点的 resolver 配置，实际连通性取决于站点网络。

```bash
# 设置已验证的 RSI_WALLTIME、RSI_GPU_COUNT、CPU/GPU 内存与 local 中的并行度后
bash scripts/helios/submit.sh run --config "$CFG" --local "$LOCAL" --method ours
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

同轮训练中断时，先确认该轮 `megatron/latest_checkpointed_iteration.txt`、对应 `iter_*` 和 `rollout/global_dataset_state_dict_<iteration>.pt` 一致，且 state 的 stage 为 train。

教学抛错或协程取消时会等待已开始的反思和 batch，并保留原错误；只有教学正常返回才执行轮末 tail。Slurm 硬杀仍可能打断文件写入。恢复前核对 state、已完成 trial、reflection 的 experience_ids、Memory、Teacher 版本、计数和 checkpoint。已有结果继续按原 Harbor 规则处理。

0.8B 的 Triton 推理服务已在集群启动。4B 推理、端到端评分、长序列 SFT 及并发 Sandbox 的节点临时空间用量仍待正式作业验证。
