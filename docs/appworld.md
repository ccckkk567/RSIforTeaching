# AppWorld 单卡教学

[首轮配置](../configs/experiments/appworld-4B.yaml) 使用一张 H200、Qwen3.5-4B 原生 thinking 和 Azure `gpt-6.2-sol`。依次运行 6 题独立基线、12 题教学、成功轨迹导出、单卡 SFT、相同 6 题复评和慢反馈。每 6 道教学题固定一次教师快照。仅 `ours` 学习，`static_teaching` 使用固定教师，`expert_sft` 使用专家示范，`base` 只评估学生。

## 数据与评分

版本固定为 [AppWorld 0.1.3.post1](https://github.com/StonyBrookNLP/appworld/tree/v0.1.3.post1)。[prepare.py](../scripts/appworld/prepare.py) 用官方加载函数去除标签，按场景分组。对排序后的 train 场景用种子 42 打乱，每组按任务编号排序。前 6 个场景留作反馈，后 24 个用于教学。每次只生成缺少的清单，已有划分不一致会停止并保留原件。各方法共用同一划分。

| 入口 | `$APPWORLD_ROOT/splits/` 下的文件 | 题数 | 用途 |
| --- | --- | ---: | --- |
| train | pilot/train.txt，完整池 train.txt | 12 / 72 | 教学和监督 |
| dev | pilot/feedback.txt，完整池 feedback.txt | 6 / 18 | 来自 train 的留出场景，记录为 train_feedback，可用于慢反馈 |
| official_dev | official_dev.txt | 57 | 独立调参和人工分析 |
| test_normal 或 test | test_normal.txt | 168 | 定稿后单独评估 |
| test_challenge | test_challenge.txt | 417 | 定稿后单独评估 |

首轮 `run_test: false`。正式测试只读聚合成绩，逐题文件仅供评分和恢复。不要用测试集调整提示、选题或更新教师。提交动作决定是否停止，最终成功由 [TestTracker.success](https://github.com/StonyBrookNLP/appworld/blob/v0.1.3.post1/src/appworld/evaluator.py) 决定。`success_rate` 取 0–1，`tgc_percent` 是成功任务百分比，`sgc_percent` 是三题全部通过的场景百分比。缺题、重复或场景不完整时不报成绩。

## 在登录节点准备个人配置

仅在已有作业不再读取该目录、本地接入提交已推送、集群分支为 main 且工作区干净时快进。若有分叉或本地修改，先保留现场。以下示例使用现有模型软链接及两个 GPU 启动器。

```bash
export ACCOUNT=prjsnnn0000269
export WORK=/scratch/prjsnnn0000269/Students/shuming/cjk
export REPO="$WORK/code/RSIforTeaching"
cd "$REPO"
git status --short --branch
git log -1 --oneline
git fetch origin main
git log --oneline --left-right -6 HEAD...origin/main
# 满足上面的同步条件后执行
git pull --ff-only origin main
mkdir -p configs/local "$WORK/logs" "$WORK/tmp" "$WORK/outputs"
```

用编辑器在仓库内填下面两个忽略文件，已有的内容按需合并。不要在共享账号的 shell 配置中设置环境或密钥。

### configs/local/runtime.sh

```bash
export WORK=/scratch/prjsnnn0000269/Students/shuming/cjk
export REPO="$WORK/code/RSIforTeaching"
export APPWORLD_ROOT="$WORK/data/appworld"
export IMAGE="$WORK/containers/python.sif"
export CONTROL="$WORK/envs/teaching"
export PYTHON_MODULE=uv/0.11.14
export CONTROL_PYTHON="$WORK/runtimes/python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12"
GPU_MODULES=(gcc/13.1.0 cmake/3.30.5)
export HF_HUB_CACHE=/scratch/prjsnnn0000269/hf_cache/hub
export HF_DATASETS_CACHE=/scratch/prjsnnn0000269/hf_cache/datasets
```

这台机器的 ioqueue 曾在 python/3.12.5 建环境时报 Illegal instruction，以上示例复用已有的独立 CPython。若有 CPU、GPU 均可用的 Python 3.12 模块，可将 `PYTHON_MODULE` 设为该模块并取消 `CONTROL_PYTHON`，默认使用 `python3.12`。若只有目标 GPU 节点有合适构建，在该队列创建主控。不要复制 venv。GPU 启动器自行加载全部模块时可用 `GPU_MODULES=()`。

### configs/local/appworld.yaml

```yaml
output_root: /scratch/prjsnnn0000269/Students/shuming/cjk/outputs
tracking: {mode: disabled}
student:
  model_path: /scratch/prjsnnn0000269/Students/shuming/cjk/models/Qwen3.5-4B
  api_url_env: RSI_STUDENT_API_URL
  api_key_env: RSI_STUDENT_API_KEY
inference:
  python: /scratch/prjsnnn0000269/Students/shuming/cjk/scripts/inference-python
  tp: 1
  bind_host: 127.0.0.1
  readiness: log-and-http
  startup_timeout: 1800
  extra_args: [--attention-backend, triton, --mm-attention-backend, triton_attn]
training:
  slime_path: /scratch/prjsnnn0000269/Students/shuming/cjk/runtimes/rsiforteaching/slime
  python: /scratch/prjsnnn0000269/Students/shuming/cjk/scripts/training-python
  nodes: 1
  gpus_per_node: 1
```

完整运行前确认训练启动器对应的 `$WORK/containers/slime.sif` 已打包成功。此前重打包作业为 254656，可用 `sacct -X -j 254656 --format=JobID,State,ExitCode` 查看。训练容器须能读取模型软链接指向的共享缓存、仓库和 Slime，保留仓库 src 导入路径。训练依赖需支持 Qwen3.5 和 Megatron 的 output_processor，见[接口记录](references.md)。单 rank 的 masked SFT 不支持仅修改卡数扩容。

## 提交环境准备作业

在仓库根目录提交。world 使用 Python 3.11 slim-bookworm 镜像，venv 在容器内始终挂到 /opt/venv。主控用 Python 3.12 和 Pydantic 2，worker 用 Pydantic 1。已有适配当前仓库的主控和编码缓存时跳过 control。

```bash
source configs/local/runtime.sh
ACCOUNT=prjsnnn0000269
sbatch -A "$ACCOUNT" -p ioqueue --chdir="$REPO" -N 1 -n 1 -c 4 \
  -t 02:00:00 -J appworld -o "$WORK/logs/%x-%j.out" scripts/appworld/setup.sbatch world
sbatch -A "$ACCOUNT" -p ioqueue --chdir="$REPO" -N 1 -n 1 -c 4 \
  -t 01:00:00 -J teaching -o "$WORK/logs/%x-%j.out" scripts/appworld/setup.sbatch control
```

只在没有作业使用该 venv 时重新准备。world 每次都会执行 `appworld install` 解包应用，只在 data 不存在时下载。已有数据不完整时先处理报告中的路径，脚本不会清空它。不要把 APPWORLD_ROOT 指向 WORK。主控准备会缓存 o200k_base。用 `sacct -X -j <作业号> --format=JobID,State,Elapsed,ExitCode` 和作业日志确认结果。

每题单独启动一个无 GPU 的 [worker](../scripts/appworld/worker.sh)。三个只读挂载是 worker venv、数据和 worker.py，唯一显式可写挂载为本题 world/。环境变量按白名单传递。挂载限制不能保证断网或同 UID 秘密隔离。集群禁止这些选项时请使用管理员提供的隔离方式，禁止退回宿主机执行生成代码。

## 首次运行

从登录节点申请计算资源。无需另开 SGLang，StudentService 会管理推理、训练间的切换。

```bash
srun -A "$ACCOUNT" -p testqueue -N 1 -n 1 -c 8 --gres=gpu:1 \
  -t 08:00:00 --chdir="$REPO" --pty bash -l
```

在计算节点进入仓库根。优先使用集群批准的凭据注入方式。若项目允许在共享账号会话内短时输入，使用下方子 shell。不要将凭据放进文件、日志或提交参数，脚本不会读取 dep-prep-credentials.env。

```bash
source configs/local/runtime.sh
(
  set +x
  read -r -s -p 'Azure API key: ' AZURE_OPENAI_API_KEY
  printf '\n'
  export AZURE_OPENAI_API_KEY
  bash scripts/appworld/run.sh run --method ours
)
```

若已配置安全注入，直接执行括号中的最后一条命令。只需基线或独立评估时无需 Azure。训练环境还没就绪时，可先单独评估反馈池，结果在 base/standalone/ 下，与 ours 隔离。

```bash
bash scripts/appworld/run.sh evaluate --checkpoint "$WORK/models/Qwen3.5-4B" --split dev
```

独立评估中断时，在相同的 evaluate 命令后追加 `--resume-dir "$WORK/outputs/pilot/appworld/qwen3.5-4B/base/standalone/<原目录名>"`，目录名取原作业 Attempt 日志中 logs/attempts 前的那一级。保留相同的题集、配置和 checkpoint。调参时可用 `--split official_dev`。实验定稿后才按需要分别使用 `--split test_normal` 和 `--split test_challenge`，模型目录取 checkpoint.json 的 inference_model_path。

## 结果与恢复

```bash
RUN="$WORK/outputs/pilot/appworld/qwen3.5-4B/ours"
cat "$RUN/state.json"
ls "$RUN/logs/attempts"
```

比较 evaluations/dev/ 下 dev-round-000 与 dev-round-001 的 metrics.json。rollouts/ 下的 trajectory.jsonl 保存采纳动作和观察，teaching_log.jsonl 保存私有决策和草稿，worker.log 记录环境诊断。缺少有效评分的异常会写 failure.json 并中止。恢复会补齐缺失结果、演示索引和反思。datasets/round_001/dataset.json 记录监督步数，少于 8 步停在 export，查看失败分布后再决定是否开新实验。不要复制样本。训练结果在 checkpoints/round_001/checkpoint.json，慢反馈在 evaluations/dev/feedback_001.json 和 evolution/。

续跑时只启动一个进程，沿用原配置并按需重新注入 Azure 凭据。以下命令按阶段选择，在计算节点执行。

```bash
# 普通中断，包括反馈阶段
bash scripts/appworld/run.sh run --method ours --resume
# 仅用于 train 阶段且当前轮存在 Megatron 迭代记录和对应 rollout 数据游标
bash scripts/appworld/run.sh run --method ours --resume --resume-training
# 已完成的实验
bash scripts/appworld/run.sh summarize --run-dir "$RUN"
```

若按阶段执行，先用 `teach --method ours`，再按 state.json 的阶段使用 `export-sft --run-dir "$RUN" --round 1` 或 `train --run-dir "$RUN" --round 1`。这些参数都交给 `bash scripts/appworld/run.sh`。更改模型、清单、窗口或训练参数时另起实验名。
