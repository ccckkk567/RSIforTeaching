# ALFWorld 单节点 GH200 pilot

每个模型单独申请一台 GH200 节点的一张 GPU。batch shell 直接运行 ARM 主控，最多四个 ALFWorld episode 在本机 ARM CPU 子进程执行。Student 通过 localhost HTTP 使用 SGLang。训练前停止推理服务，Slime 在同一张 GPU 上训练，之后重新加载 HF checkpoint。Teacher 客户端、Reflection 和 Evolution 在主控中运行，Teacher 推理仍需访问远程 Tinker。此部署尚未在真实 GH200 验证。

## 1. 在登录节点更新原 checkout

等使用该 checkout 的旧作业结束后再更新。若实际 checkout 在其他位置，在其根目录执行同样的命令。

~~~bash
cd /net/home/plgrid/plgrunqilin/fat01/code/RSIforTeaching
git branch --show-current
git pull --ff-only origin hpc/helios
export RSI_REPO="$PWD"
export RSI_DATA=/net/scratch/hscra/plgrid/plgrunqilin/fat01
~~~

上例用于现有 hpc/helios 分支。若已在 main，将 pull 命令改为 `git pull --ff-only origin main`。作业链启动后保持 checkout、环境和任务清单不变。

## 2. 一次性准备 ARM 主控环境与数据

~~~bash
srun --partition=plgrid-gpu-gh200 --account=plggdvps01-gpu-gh200 --qos=lip \
  --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:1 --mem=32G \
  --time=02:00:00 --pty /bin/bash -l
~~~

在获得的 ARM shell 中运行下列命令。安装和正式作业都加载 ML-bundle/25.10。若默认解释器不是 ARM Python 3.12，在登录节点用 `hpc-modules gh200 -s python` 查实际模块名，把 `RSI_ARM_PYTHON_MODULE` 导出为该名称，在安装和提交时使用相同设置。构建需要 GCC/G++、make、CMake、patch、Python 开发头文件及 libffi。

~~~bash
cd "$RSI_REPO"
export RSI_CONTROLLER_VENV="$RSI_DATA/env/rsiforteaching-alfworld-arm64"
export ALFWORLD_DATA="$RSI_DATA/benchmark_data/alfworld"
bash scripts/setup/setup_alfworld_arm.sh
source scripts/helios/arm-modules.sh
source "$RSI_CONTROLLER_VENV/bin/activate"

# 数据未准备完整时运行。数据齐全时跳过。
# alfworld-download --data-dir "$ALFWORLD_DATA"
python scripts/setup/prepare_alfworld_pilot.py --data-root "$ALFWORLD_DATA/json_2.1.1"
exit
~~~

只需安装一次，两模型共用 controller venv。安装脚本从固定 PyPI 源码包构建 [TextWorld 1.6.2](https://pypi.org/project/textworld/1.6.2/) 和 [Fast Downward 20.6.4](https://pypi.org/project/fast-downward-textworld/20.6.4/)。前者的安装补丁跳过未用的 Inform7，保留 cheapglk、Glulx 和 CFFI。后者使用 venv 解释器，并给 make 传入本次分配的 CPU 数。两个本地 wheel 缓存在 SCRATCH 的 build/alfworld-controller-arm64 下。原 x86 venv、推理 SIF 和训练 img 保持不变。安装脚本会输出实际 Python、模块和关键包版本。

两份 deployment 配置均使用原始 HF snapshot、SCRATCH 上已有的 Slime 目录和数据。复用提交的 `configs/splits/alfworld-pilot/{train,dev}.txt`，两个模型共用 Train64 和 valid_seen Dev32。

## 3. 在登录节点提交正式实验

~~~bash
cd "$RSI_REPO"
bash scripts/helios/submit-alfworld-pilot.sh
~~~

登录节点只执行 Bash 提交。每模型各有四段 5 小时作业，默认每段 1 GPU、24 个 allocation CPU，模型 step 申请 16 CPU。112G 是主机内存预算。现有 Ray 预算公式对应约 84 GiB memory、7 GiB object store。这些数值是初始配置，尚无实测占用或加速数据。

沿用原 credentials 文件和 GPU 运行时。新的实验名 `alfworld-gh200-pilot-64-32-r1-b8-ctx1` 将输出与旧 ALF 实验分开，从 Dev0 开始。流程依次执行独立 Dev0、64 题教学、成功轨迹导出、一轮全参数 SFT、独立 Dev1 和 Teacher 学习反馈。每 8 题等 Reflection/Evolution 完成后开始下一批。每个模型单独保存 Memory、Skills、数据和 checkpoint。

## 4. 查看进展与续跑

~~~bash
tag=alfworld-gh200-pilot-64-32-r1-b8-ctx1
jobs="$RSI_DATA/logs/helios/$tag/jobs.tsv"
cat "$jobs"
sacct -X -j "$(cut -f3 "$jobs" | paste -sd,)" --format=JobID,State,Elapsed,Timelimit,ExitCode
run="$RSI_DATA/outputs/helios/$tag/alfworld/qwen3.5-0.8B/ours"
cat "$run/state.json"
~~~

将模型名换为 qwen3.5-4B 即可查看另一条链。Slurm 日志在 `$RSI_DATA/logs/helios/<jobid>.out`。各任务的实际动作与观察在 rollouts 内，训练 iteration 在 checkpoints/round_001/checkpoint.json，Dev 配对在 evaluations/dev/feedback_001.json。登录节点直接读文本与 JSON。需要 CLI 汇总时，在有该 ARM 环境的节点激活 venv 后运行 `python -m rsiforteaching.cli summarize --run-dir "$run"`。

链使用 afterany。前段 TIMEOUT 或 COMPLETED 后，后段读取原状态并加 --resume；若已 done 则直接退出。训练中断且有本轮 Megatron 迭代标记时加 --resume-training。FAILED、CANCELLED 等状态会阻止后继段继续实验。提交中途失败时保留 jobs.tsv，先查已经提交的段，不重复提交整条链。
