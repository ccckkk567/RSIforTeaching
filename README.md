# RSIforTeaching

[WebShop V5 主实验](docs/v5.md) 先让学生独立尝试，失败后由教师选择切入点。只监督成功的教师示范后缀。运行说明包括 4B 首批、共享 Expert、费用核算和 0.8B 复用。

[V4 主实验](docs/v4.md) 统一 AppWorld 与 WebShop 的教学、选样、B1 续训和独立评测。包含两种尺寸、四种方法、V3 结果复用及恢复命令。

[AppWorld v2 实验协议](docs/appworld-v2.md) 使用两种尺寸、八个 Run 和一套共享 Expert。入口为 `configs/experiments/appworld-v2.yaml`，默认输出在 `outputs/rsiforteaching`。九轮连续训练的组织、复用、恢复和汇总见专页。

[现行实验管理](docs/experiments.md#现行实验管理) 统一使用 `<output_root>/<name>/<benchmark>/<variant>/<method>/[<condition>/]seed-<seed>/`。新实验用 `path` 查询位置。旧 Run 留作历史资料，旧集群脚本重新启用前需复核路径和参数。

[AppWorld 单卡接入与运行](docs/appworld.md) 使用 Qwen3.5-4B 和 Azure GPT，首轮教学 12 题，反馈 6 题。反馈题来自官方 train 的独立场景，首轮关闭正式测试。

历史参考 [V2 Pilot 的配置、Helios 提交和查看进度](docs/helios-pilot-v2.md)。两个模型共享 SWE-Gym Train64 / Dev32，运行一轮，跳过 Test。

面向 SWE-bench Verified、Terminal-Bench 和原生 ALFWorld 的教学与全参数 SFT 实验。Teacher 通过反思经验和修改 Skills 学习。旧配置默认使用 Tinker Kimi K3.1-Pro，Azure GPT 使用独立配置。Student 使用 Qwen3.5-0.8B 或 4B，通过成功教学轨迹更新权重。

## ALFWorld 与 Azure GPT

在工作流环境中安装 `python -m pip install -e '.[azure,alfworld,tokenizer]'`。通过密钥管理服务向工作流注入 `AZURE_OPENAI_API_KEY`，无需 Tinker 凭证。设置 `ALFWORLD_DATA`，其下应有 `json_2.1.1`。在机器本地 YAML 中填写模型、推理、训练和输出路径。若启用 SwanLab，还需安装 `.[tracking]`。入口默认 `pilot`。本地文件设置 `output_root: $WORK/outputs`，按尺寸配置 `model_paths`。

```bash
args=(--config configs/experiments/alfworld.yaml --local configs/local/alfworld.yaml
      --student qwen3.5-4B --method ours --seed 42)
RUN=$(rsiforteaching path "${args[@]}")
# 在计算节点首次启动，续跑时追加 --resume
rsiforteaching run "${args[@]}"
```

该实验沿用 64 个训练任务、32 个 dev 任务和一轮教学。改用 `--method expert_sft` 可运行同一教师的专家基线。[教师配置](configs/teachers/azure-gpt.yaml) 使用 Azure Responses 部署 `gpt-6.2-sol`。Expert 用前导 `<think>…</think>` 标明可见的任务说明，主动示范和纠错使用 `task_response.reasoning`。三者都训练当前步说明和动作。API 内部推理、教学决定及被拒绝的提案不作为训练目标。

上下文预算为应用侧设置，使用 `o200k_base` 估算并预留 4096 tokens。首次使用时需要可访问编码表或已有缓存，实际用量见 `teacher_calls.jsonl`。4B 明确启用 `student.enable_thinking`，旧配置缺省为 true。设为 false 仅支持独立 `evaluate` 或 `base` 推理，教学和 SFT 会拒绝该配置。0.8B 未自动切换。

## 历史 SWE 与 Terminal 部署示例

在分配到的资源中运行工作流。工作流、训练和 SGLang 可以使用不同的 Python。模型、任务、slime 和 run 输出在参与进程间使用一致的绝对路径。

```bash
git clone --branch main https://github.com/ccckkk567/RSIforTeaching.git
cd RSIforTeaching
# 已有 checkout 时使用 git pull --ff-only origin main
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data,harbor,teacher,tokenizer,tracking]'
mkdir -p configs/local
cp configs/hpc.example.yaml configs/local/hpc.yaml
```

在推理环境安装与 CUDA 匹配的 SGLang。在训练环境按记录的 slime 版本安装其 Megatron、Ray、模型插件和训练依赖，使用集群自己的资源分配与 Ray 启动方式。多节点训练需要已加入同一 Ray 集群的节点，共享数据和 checkpoint。设置训练环境所需的 `RAY_ADDRESS`、`PYTHONPATH` 等；启动工作流前载入集群环境。版本与阅读位置见 [上游记录](docs/references.md)。

填写 `configs/local/hpc.yaml`：

| 配置 | 填写内容 |
|---|---|
| `student.model_path` | 当前变体的本地 HF 权重目录，含 tokenizer 和官方 chat template |
| `inference.python`、`inference.tp` | 安装 SGLang 的解释器与推理张量并行度；按分配调整 `student.api_url` 的本机端口 |
| `benchmark.environment` | 当前分配可用的 Harbor 后端类型和 kwargs。V1 版本与清单由实验入口提供 |
| `training.slime_path/python/nodes/gpus_per_node` | 外部 slime checkout、训练解释器和实际资源数 |
| `training.extra_args` | 对应分配的 Megatron 并行与精度参数。覆盖列表会替换整个列表 |
| `name`、`output_root` | 实验名和可持续写入的共享输出目录。新实验使用新名称 |

使用 Tinker 时将 Teacher 凭据通过集群密钥机制导出为 `TINKER_API_KEY`。Base 启用上报时可安装 `.[harbor,tokenizer,tracking]`，仅独立评估可安装 `.[harbor,tokenizer]`。两者都需要实际 Student 推理环境。HPC 的 Python 依赖和集群容器后端须由该分配实际支持。

HPC 示例使用 SwanLab online 模式。启动前配置 `SWANLAB_API_KEY` 或使用已有登录状态。按轮指标、本地汇总和显式上报见[实验设置](docs/experiments.md#按轮汇总与-swanlab)。

首次部署使用固定清单准备任务文件，然后运行实验。SWE 的 train/dev/test 为 256/64/500，Terminal 使用 Endless Terminals train/dev（256/64）与 Terminal-Bench 2.1 工程 test（73）。数据准备环境需安装 `.[data]`。分组与训练预算见[实验配置](docs/experiments.md)。

```bash
python scripts/setup/prepare_v1_data.py prepare --benchmark all
bash scripts/hpc/run.sh configs/experiments/swebench-0.8B.yaml configs/local/hpc.yaml --method ours
```

另有 `swebench-4B.yaml`、`terminalbench-0.8B.yaml` 和 `terminalbench-4B.yaml`。工作流自行启动 Student 服务，教学结束后停止所持进程，训练后用新 HF 目录重启。每种方法、benchmark 和模型有独立输出目录。请为同一个 run 保持单一工作流进程。

## 阶段命令

```bash
CFG=configs/experiments/alfworld.yaml
LOCAL=configs/local/alfworld.yaml
rsiforteaching teach --config "$CFG" --local "$LOCAL" --method ours
RUN=$(rsiforteaching path --config "$CFG" --local "$LOCAL" --method ours)
rsiforteaching export-sft --run-dir "$RUN" --round 1
rsiforteaching train --run-dir "$RUN" --round 1
rsiforteaching run --config "$CFG" --local "$LOCAL" --method ours --resume
rsiforteaching evaluate --source-run "$RUN" --source-round 1 --split dev
rsiforteaching summarize --run-dir "$RUN"
rsiforteaching collect --root "$WORK/outputs" --out "$WORK/results"
```

`teach` 在新 run 先取得 round 0 dev 基线，并等待本轮反思和尾批。完整运行与分阶段运行二选一。同轮训练在已保存 Megatron checkpoint 和数据游标后中断时，用 `train ... --resume-training` 或 `run ... --resume --resume-training`。新轮次从上轮 HF 目录和新数据开始。独立 `evaluate` 将结果写入单独的 standalone 目录。多个 run 可一次传给 `summarize --run-dir`。

## 检查与实验状态

核心包在 CPU 环境完成 editable 安装、编译和 CLI 导入。五个合同测试覆盖最终响应提交、Skill 修正、训练目标与后台学习截点。两份 Qwen 模板以同一条含工具历史的样本检查了文本渲染。测试使用小型替身，不产生实验结果。运行测试可用 `python -m unittest discover -s tests -v`。

本地未启动 Harbor 容器、Tinker、SGLang、Ray 或 slime 训练，未测得 benchmark 分数。实际 tokenizer 的 token 级 mask 核对命令见 [实验设置](docs/experiments.md)。随附 Prompt/Skills 是首版可运行 seed，正式研究前仍需打磨。

Kimi 的 CTX1 运行使用 `-ctx1` 名称。SWE 与原生 ALFWorld 都支持完整 Teacher 示范。Skills 按用途输入，Teaching/Reflection 仅读取预算内未消费经验。见[教学协议](docs/algorithm.md)、[SWE 提交](docs/helios-pilot-v2.md)和[ALFWorld 提交](docs/alfworld-pilot.md)。
