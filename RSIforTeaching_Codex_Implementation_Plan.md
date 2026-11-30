# RSIforTeaching：交给本地 Codex 的代码实现执行方案

**日期：2026-11-30**  
**项目仓库：https://github.com/ccckkk567/RSIforTeaching.git**  
**实施位置：用户在本地创建的 `RSIforTeaching/` 项目目录**  
**已知开发条件：本地没有 GPU；本地 Codex 无法连接 HPC。**  
**目标：完成首版真实可运行的研究代码，并提交、推送到远程 `main`；实际 HPC 实验由用户在 HPC 上运行。**

---

## 0. 给执行这份文档的 Codex

请先完整阅读本文，再开始实施。本文已经包含项目背景、算法约定、代码职责、上游源码入口、实施顺序和交付要求。不要重新发起一轮架构讨论，也不要仅生成目录和空函数就结束。

用户已经授权：

1. 在当前 `RSIforTeaching/` 目录初始化或接续 Git，并连接上面的远程仓库。
2. 全程在 `main` 上开发，不额外建立开发分支、worktree 或 PR 流程。
3. 把参考项目克隆到当前项目的 `references/` 中，该目录不进入本项目的 Git 追踪。
4. 根据本文完成项目代码、最小可用的协议 Prompt、配置、脚本和必要文档。
5. 完成必要验证后提交并推送 `main`。不需要为已经授权的正常提交和推送再次询问。

**本地没有 GPU，且本地 Codex 无法连接 HPC，这是已经确定的开发前提。** 本地 Codex 要完成全部功能代码、配置、脚本和文档，做少量可在 CPU 上完成的代码/数据合同检查，然后提交并推送 `main`。不能因为无法在本地运行 GPU 部分，就把相应功能留成空函数或只写“待实现”。

**实际运行阶段由用户在 HPC 上完成：**从 GitHub 同步代码，配置运行环境与凭据，启动模型服务，执行真实 rollout、SFT 和 benchmark 实验。本地 Codex 负责把这些运行入口和调用实现写好，不需要连接 HPC，也不以真实 GPU 实验通过作为本地交付条件。无需探测本地 GPU 或尝试连接 HPC；不为完成本地代码交付而要求用户提供 Teacher API 凭据。

实现中遇到普通文件拆分、函数命名等问题，自行作出简单合理的决定。只有缺少用户身份、访问权限，或必须改变已确定算法的实质问题，才需要询问。尚未确定的研究参数通过配置表达，不应阻塞其余代码。

### 工作方式

- 先阅读真实源码，再调用或局部复用。函数签名以实际安装版本为准。
- 将任务逐项完成；完成一项就在本文的执行清单中更新状态，并简要记录尚未验证的环境条件。
- 优先普通函数、小型数据对象、JSON/JSONL 文件和 `asyncio`。
- 不建设插件注册平台、通用分布式工作流、数据库、向量检索服务、模型裁判、性能门禁、自动回滚平台。
- 不增加哈希指纹、SHA-256 校验体系、探针、smoke-test 框架或大量重复测试。Git 本身的正常版本管理照常使用。
- 不照搬上游的复杂机制。上游源码中的项目说明约束其自身；阅读参考源码不等于把它们的分支、验证或工作流要求引入本项目。
- 允许合并过薄的文件。目录是职责划分，不是必须凑齐的空文件数量。

---

## 1. 研究目标与已经确定的算法

RSIforTeaching 研究的是：**一次教学过程同时帮助 Student 学习任务能力，也帮助 Teacher 改进教学能力。**

- Teacher 模型权重固定，通过 Experience 和可演化的 Skills 改进。
- Student 通过成功教学轨迹进行 SFT，更新模型权重。
- Teacher：Kimi K3.1 Pro，通过 Tinker 适配调用。
- Student：Qwen3.5-0.8B、Qwen3.5-4B，实际推理服务在后续 HPC 运行阶段启动。
- 目标任务：SWE-bench Verified、Terminal-Bench。准确版本与任务划分由实验配置确定。
- Harbor 负责任务环境、验证、Trial 和并发调度；项目自身负责教学、学习和数据构造。

### 1.1 一条教学轨迹

每一步先构造 Student 此刻应当看到的任务上下文，再由 Controller 选择最终响应：

| 路径 | 含义 | Student 正式历史中写入什么 |
|---|---|---|
| Student Act | Student 生成，Teacher 接受 | Student 的完整响应 |
| Teacher Act | 生成前由 Teacher 直接给出任务响应 | Teacher 明确提供的完整任务响应 |
| Revise | Student 已生成，Teacher 在执行前替换 | Teacher 提供的完整替代响应 |

Teacher Act 和 Revise 都不是“给一句提示后要求 Student 再生成”。它们返回与 Student 兼容的完整 assistant 响应，包括任务 reasoning、正文和工具调用。

生成候选、接受响应、执行工具是三件分开的事。**只有 accepted response 进入正式任务历史并执行；被拒绝的 proposal 单独保留。**

Pre-generation Decision 与 Post-generation Review 两个介入接口都完整保留。暂不加入基于置信度、成功率、步数周期或探针的自动跳过规则。

### 1.2 Teacher 学习的两个触发时机

**教学过程中：**

1. 一条真实教学 Rollout 结束，并获得最终 Verifier 结果。
2. 对该条过程做 Reflection，产生零条或多条 Experiences。
3. Experience 完成后立即追加到统一 Memory。
4. 积累若干条已完成 Reflection 的 Rollout 后，调用 Evolution。
5. Evolution 根据 Experiences 综合反思，更新 Skills；后续新任务采用新版。

**Student 完成一轮 SFT 后：**

1. 实际加载新 Student 权重。
2. 使用独立 dev 任务评估 Student，评估时不使用 Teacher。
3. 把前后评估、训练数据来源和训练信息组织成学习反馈。
4. 对学习反馈做 Reflection，写入同一个 Memory。
5. 再调用同一个 Evolution。

第二种时机没有另一套 Skill 优化器。Evolution 默认读取整理好的 Experiences，不重新把所有 demonstration 原始轨迹灌入模型。必要的证据可以通过来源引用查阅，但首版不建设自动回溯 Agent。

### 1.3 Skills 更新

- 正常一次结构化模型调用返回 `writes`、`edits`、`deletes` 和修改说明。
- `write` 用于新建或整份替换；`edit` 使用唯一精确文本替换；`delete` 删除不再需要的文件。
- Teacher 自主决定新增、修改、删除、拆分、合并、重组或不改变。
- Skill 数量不固定；Teaching、Reflection、Evolution 是三种能力用途，不意味着永远只有三个文件。
- Teaching、Reflection、Evolution 的相关 Skills 都可以演化，包括改进 Evolution 自身。
- 修改在新版本目录中整体应用，文件操作全部成功后直接采用：**Direct Adoption**。
- 没有 benchmark 性能验证 gate、候选竞争、强制压缩或固定周期整理。
- 允许有限的格式/文件操作修正，不引入多轮文件编辑 Agent。

### 1.4 Student 学习

确定采用：**成功轨迹筛选 + 完整已接受轨迹监督 + Step-wise SFT。**

每个样本是“该步实际 Student 输入 + 该步最终 accepted response”。历史 assistant 的 loss 为 0，当前目标 assistant 的 loss 为 1。

- 最终成功轨迹中实际执行过的错误尝试也保留。
- 正常最终回答也作为训练目标。
- 被拒绝 proposal、Teacher 私有判断、Memory 和 Skills 不进入训练目标。
- 一个 assistant 响应含多个工具调用，仍是一个目标。
- 完整轨迹监督不等于把整条长轨迹合成一个训练样本。
- 历史任务 CoT 是否保留由同一个配置控制，教学、独立评估和数据导出保持一致。

### 1.5 四组方法

| 方法 | 教学阶段响应来源 | Student SFT | Teacher 跨任务学习 |
|---|---|---|---|
| `base` | 直接独立评估初始 Student | 无 | 无 |
| `expert_sft` | Teacher 独立完成任务 | 有 | 无 |
| `static_teaching` | Pre/Post 交互式教学 | 有 | 无 |
| `ours` | 同一个交互式教学 Controller | 有 | 有 |

四组共享相同任务执行循环和 Student 评估 Harness。Expert 的任务求解不使用教学诊断 JSON 协议；Static 可以拥有单任务会话，但不使用跨任务积累的 Memory 或 Skill 演化。

不同方法、模型大小和 benchmark 使用各自的 run 目录与状态，避免相互继承实验学习结果。

---

## 2. 本方案采用的实现约定，与仍待确定的实验设置

下面这些是为了让 Codex 能写出具体代码而采用的首版实现约定。它们来自上一轮提出的写法，**不应被写成已经通过实验验证的最优策略。**

| 项目 | 首版实现约定 |
|---|---|
| 主流程 | 单个 Python 工作流进程组织一个 run；Harbor 在其中调度任务 |
| 任务内 Teacher | 在 `Agent.run()` 开始时读取当前 Skills 和 Memory 视图；本条 Rollout 内固定 |
| Reflection 版本 | Reflection 真正开始时读取最新 Skills，同时记录产生轨迹的 Teacher 版本 |
| 完成回调 | Harbor END hook 提交并登记后台 Reflection，快速返回 |
| Evolution 并发 | 同一 run 同时最多一次；新经验可以继续追加 |
| 演化批次 | 按已完成 Reflection 的 Rollout 数计，不按 Experience 条目数计 |
| 输入截点 | Evolution 固定 Memory 截止序号及已纳入的 Reflection 完成序号 |
| 一轮末尾 | 收齐 Reflection、等待 Evolution，并处理剩余不足一批的已完成 Reflection |
| Pre/Post 默认路径 | Pre 决定 Teacher Act 或 Student 生成；发生 Student 生成时进入 Post。调度入口集中，后续可调整；首版不增加跳过启发式 |
| 当前 thinking | Qwen 两个模型显式开启 `enable_thinking=true`；历史 CoT 另行配置 |
| 任务结束 | 完整、正常的 assistant final 结束 Agent；不提供 `finish` 工具 |
| 多工具调用 | 同一响应中的工具调用按顺序执行，逐个返回对应 ID 的观察 |
| Skill 修改 | 同一路径一次更新只采用 write/edit/delete 之一；多条 edit 按顺序作用于更新后的文本 |
| 数据存储 | 普通 JSON/JSONL、连续版本目录；不引入数据库或内容哈希 |
| 依赖 | Harbor 为 Python 依赖；slime 通过外部路径和训练命令调用；其余按需依赖或局部参考 |

### 2.1 为尽快实现而选用的基础路径

以下是**可更换的工程起点**，与正式实验选择分开记录：

1. **首版工具：**使用一项原生 `execute` 工具，底层调用 Harbor `Environment.exec`。参数包括命令、可选工作目录和超时；观察包含 stdout、stderr 和可用的退出状态。先完成这条共享路径，不同时建设普通 shell、持续终端和自动切换框架。若正式 Terminal-Bench 任务确实需要持续终端，再针对具体需求补充；当前实现不宣称已经验证所有交互式终端场景。
2. **历史 CoT：**代码完整支持保留/移除两种投影；示例配置明确标记所取值，不把示例升级为主实验结论。
3. **训练：**先落实 slime 原生 Full SFT 路径。LoRA、跨轮优化器延续等后续研究选择不在首版并行展开。
4. **训练数据选择：**先完成显式 demonstration 索引输入，以及本轮新增和累计成功轨迹两种简单索引选择；不增加滑动窗口、加权采样或自动课程系统。示例采用本轮新增，正式实验另行确定。
5. **Memory：**新经验按创建顺序读取；历史经验先用普通过滤和最近记录选择，统一受输入预算约束。不增加向量库或专门检索模型。
6. **Skill 加载：**从当前快照发现文本 Skills，而不是硬编码三个文件名。首版可将当前文本集合按路径组织供各能力调用使用；内容增多后再决定更精细的选择策略。

### 2.2 保留为配置的事项

这些内容不阻碍代码完成，但正式运行时必须有明确值：

- benchmark 版本、任务来源与 train/dev/test 任务清单。
- 正式实验的 Pre/Post 调度方案、Seed Skills 内容和数量。
- Memory 历史选择策略与上下文预算。
- `preserve_history_cot` 的主实验值。
- 演化批次大小、并发数、任务步数与时间预算。
- 数据池选择、学习率、batch、训练轮数、序列长度与 GPU 并行配置。
- Student 推理服务启动命令与实际模型路径。
- HPC 的资源、环境启动方式、容器运行条件和 slime 路径。

**做法：**先完成有意义的配置字段、调用代码和标注清楚的示例。不要把不存在的集群路径、账号、分区或硬件写成默认事实，也不要遇到这些未定参数就停止实现其它模块。

---

## 3. Git 初始化、参考源码与依赖准备

### 3.1 接上用户的远程仓库

在用户指定的本地 `RSIforTeaching/` 目录工作，先看当前目录和 Git 状态。本文编写时远程元数据显示默认分支为 `main`、仓库尚无项目内容；执行时以实际远程状态为准。

对于尚未初始化的目录：

```bash
git init -b main
git remote add origin https://github.com/ccckkk567/RSIforTeaching.git
git ls-remote --heads origin main
```

根据实际情况继续：

- 远程没有 `main`：在当前 `main` 建立首个提交。
- 远程已有 `main`，本地尚无提交：先 `git fetch origin main`，再从 `origin/main` 建立本地 `main`，保留用户放入目录的计划文档。若同名未追踪文件挡住 checkout，先比较并保留用户内容，不使用强制覆盖。
- 本地已是该项目 Git 仓库：沿用现有状态，核实 `origin` 和当前分支，不重新初始化或重写已有历史。
- Git 用户身份、远程认证缺失：完成可做的代码工作，届时说明确切缺项；不要替用户猜姓名、邮箱或凭据。

不创建 worktree 或 PR，不 force push，不用 `reset --hard` 解决普通同步问题。

### 3.2 先写 `.gitignore`

至少覆盖：

```gitignore
/references/
/runs/
/models/
/benchmark_data/
/checkpoints/
/datasets/
/configs/local/
.venv/
__pycache__/
*.py[cod]
*.egg-info/
.pytest_cache/
.ruff_cache/
build/
dist/
.env
.env.*
!.env.example
.DS_Store
```

不要全局忽略所有 JSON/JSONL，因为小型测试样例和配置可能需要追踪。模型权重、运行轨迹、私有 Memory、凭据和参考仓库不推送；代码、示例配置、最小 Seed 内容和文档要推送。

### 3.3 克隆参考项目

先建 `references/`。以下仓库用于阅读，已有正确 checkout 时直接复用，不重复克隆：

```bash
git clone --depth 1 https://github.com/harbor-framework/harbor.git references/harbor
git clone --depth 1 https://github.com/SWE-agent/mini-swe-agent.git references/mini-swe-agent
git clone --depth 1 https://github.com/metaevo-ai/harness-zero.git references/harness-zero
git clone --depth 1 https://github.com/THUDM/slime.git references/slime
git clone --depth 1 https://github.com/microsoft/SkillOpt.git references/SkillOpt
git clone --depth 1 --branch v2.0.0 https://github.com/sentient-agi/EvoSkill.git references/EvoSkill
git clone --depth 1 https://github.com/thinking-machines-lab/tinker-cookbook.git references/tinker-cookbook
```

EvoSkill 这里明确使用 **v2.0.0**。本轮要参考的是该版本的 Skill 继承与文件组织，不要拿其它版本的优化流程替代我们的算法。[EvoSkill v2 说明](https://github.com/sentient-agi/EvoSkill/blob/v2.0.0/src/orchestrator/prompts/EVOLVER_SYSTEM.md)

Qwen 模板只需下载小文件，不克隆模型权重仓库：

```bash
mkdir -p references/qwen_templates
curl -L https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/main/chat_template.jinja -o references/qwen_templates/qwen3.5-0.8b.jinja
curl -L https://huggingface.co/Qwen/Qwen3.5-4B/resolve/main/chat_template.jinja -o references/qwen_templates/qwen3.5-4b.jinja
```

不使用 submodule，不复制上游整仓库进入 `src/`，不通过临时修改 `sys.path` 把参考目录当运行时依赖。HPC 上 slime 可以位于用户指定的独立路径；本地参考路径不应写死进训练代码。

### 3.4 阅读顺序与具体复用点

| 项目 | 优先阅读的路径，均相对于该参考仓库 | 本项目落点与注意事项 |
|---|---|---|
| Harbor | `src/harbor/job.py`；`agents/base.py`；`trial/hooks.py`、`trial/trial.py`、`trial/queue.py`；`models/job/config.py`、`models/trial/config.py`；`environments/base.py` | Job、自定义 Agent、环境与完成回调放在 `integrations/harbor.py`。这些缩写路径除 `job.py` 外均位于 `src/harbor/` 下 |
| mini-swe-agent | `src/minisweagent/agents/default.py`；`src/minisweagent/models/utils/actions_toolcall.py`；`src/minisweagent/config/benchmarks/swebench.yaml` | 借简洁循环和工具处理；必须拆开 generation 与 history commit，改掉无工具响应必报错的语义 |
| Harness-Zero | `src/harness_zero/student.py`；`review.py`；`chatfmt.py`；`sft.py`，后三项也在 `src/harness_zero/` | 借实际输入、proposal、Review、完整 replacement 的数据关系；不继承其单工具限制或自动 PASS 规则 |
| slime | `slime/rollout/sft_rollout.py`；`slime/utils/data.py`、`mask_utils.py`；`scripts/models/qwen3.5-0.8B.sh`、`qwen3.5-4B.sh`；`scripts/run-qwen3.5-35B-A3B-sft.sh`；`slime/backends/megatron_utils/checkpoint.py`、`actor.py`、`hf_checkpoint_saver.py` | 数据、mask、模型参数、训练与导出。35B 示例只用于找参数语义，不复制其模型结构和硬件设置 |
| SkillOpt | `skillopt/gradient/reflect.py`；`skillopt/optimizer/meta_skill.py`；Prompt 加载位置 | 借轨迹格式化、外置优化文本和历史改进经验输入组织；不搬 minibatch 反思调度和整个优化器 |
| EvoSkill v2 | `src/orchestrator/prompts/EVOLVER_SYSTEM.md` 及对应版本目录组织 | 借下一轮继承本轮 Skill 集合的关系；不搬常驻多轮文件编辑 Agent |
| Tinker cookbook | `tinker_cookbook/renderers/kimi_k31_pro.py`、`tml_renderers_adapter.py`；`model_info.py`；`chat_app/tinker_chat_cli.py`，后三者按其真实包位置查找 | 使用官方 renderer/tokenizer、采样、解析和终止状态；不要自造 SDK 方法名 |

先用 `rg` 定位函数，再阅读周边实现及被调用的必要函数。本文链接是导航；若上游路径或接口发生变化，修改薄适配层并在 `docs/references.md` 记录差异。

### 3.5 Python 依赖原则

- 当前核查的 Harbor `pyproject.toml` 要求 Python 3.12 及以上；首版项目以兼容当前 Harbor 的 Python 版本组织。[Harbor 依赖声明](https://github.com/harbor-framework/harbor/blob/main/pyproject.toml)
- 核心包保持小：标准库、Pydantic、YAML 读取，以及实际采用的 HTTP/模型客户端。
- Harbor、Teacher 调用、tokenizer/数据导出等可以使用少量 optional extras；不把 slime/Megatron/CUDA 栈塞进核心依赖。
- Tinker 及其 renderer 的运行依赖按 cookbook 当前要求声明和说明；实际模型调用在后续 HPC 阶段配置。本地只安装完成代码开发与 CPU 检查需要的依赖，不为本地交付强行安装完整推理/训练栈。
- Harbor 的参考源码版本与实际依赖必须对应；选用已经阅读且具有所需接口的发布版本，必要时用明确的官方 tag 依赖。不要阅读最新 main 后无依据地安装旧版。
- 记录实际使用的版本和来源即可，不建设版本指纹或哈希认证系统。
- slime 用配置中的外部路径和启动命令。一个或多个环境由实际部署决定；命令可以显式指向解释器，代码不要求用户在工作流中手动来回 `activate`。

---

## 4. 项目目录与模块职责

下面是目标组织。普通 `__init__.py` 在实际需要处补齐；很薄的相邻模块可以合并。

```text
RSIforTeaching/
  README.md
  AGENTS.md
  pyproject.toml
  .gitignore
  .env.example
  RSIforTeaching_Codex_Implementation_Plan.md
  src/
    rsiforteaching/
      workflows/
        experiment.py
        teaching.py
        learning.py
      teacher/
        harness.py
        teaching.py
        reflection.py
        evolution.py
        memory.py
        skills.py
      student/
        harness.py
        agent.py
        context.py
        tools.py
      interaction/
        controller.py
        actions.py
        rollout.py
      data/
        records.py
        trajectory.py
        demonstration.py
        dataset.py
      training/
        sft.py
        checkpoint.py
      evaluation/
        evaluate.py
        feedback.py
        metrics.py
      integrations/
        harbor.py
        slime.py
        tinker.py
        inference.py
      config.py
      state.py
      cli.py
  harnesses/
    teacher/
      seed/
        prompts/
        skills/
    student/
      prompts/
  configs/
    models/
    benchmarks/
    methods/
    training/
    experiments/
    local/                 # 用户机器配置，不追踪
  scripts/
    setup/
    inference/
    training/
    hpc/
  tests/
  docs/
    algorithm.md
    architecture.md
    implementation.md
    experiments.md
    references.md
    decisions.md
  references/              # 上游阅读材料，不追踪
  runs/                    # 默认运行输出，不追踪；可配置到外部位置
```

### 4.1 文件职责与主要入口

所有函数名都是本项目计划提供的接口，不是在声称上游已经存在同名 API。

| 文件 | 要实现的职责与主要入口 |
|---|---|
| `workflows/experiment.py` | `run_experiment`、`run_round`；选择方法，组织教学、训练和评估阶段 |
| `workflows/teaching.py` | `run_teaching`；创建 Harbor Job，连接完成事件 |
| `workflows/learning.py` | 少量 `TeacherLearning` 状态；`submit_reflection`、`finish_teaching_round`、`learn_from_student` |
| `teacher/harness.py` | 组合模型客户端、Prompt、当前 Skills 和所选 Memory，建立独立调用输入 |
| `teacher/teaching.py` | `pre_generation`、`post_generation`；解析教学决定，明确 task response |
| `teacher/reflection.py` | `reflect_rollout`、`reflect_learning`；组织输入并产生 Experience 草稿 |
| `teacher/evolution.py` | `evolve`；经验综合、结构化修改及有限修正 |
| `teacher/memory.py` | Experience 追加、新经验区间读取、简单历史选择 |
| `teacher/skills.py` | 发现/加载 Skills、精确替换、应用整组更新、发布连续版本 |
| `student/harness.py` | 组合单任务 Agent、Context、Tools，持有 accepted history |
| `student/agent.py` | `generate(request)`；只生成，不提交或执行 |
| `student/context.py` | `build_student_request`；任务消息、历史 CoT 投影、上下文预算 |
| `student/tools.py` | 原生工具定义和 `execute(call)`；先实现 Harbor 命令执行 |
| `interaction/controller.py` | 为各方法选出 accepted response；Pre/Post 调度集中在此 |
| `interaction/actions.py` | 小型决定/来源定义；若很薄，可合并进 records/controller |
| `interaction/rollout.py` | 唯一 `run_rollout`：选定响应、提交历史、执行工具、记录停止 |
| `data/records.py` | 项目自有数据对象，不导入 Harbor/slime/Tinker 类型 |
| `data/trajectory.py` | 增量写步骤、私有教学记录和最终结果 |
| `data/demonstration.py` | 根据实际 Verifier 结果维护成功轨迹索引 |
| `data/dataset.py` | 唯一 Step-wise SFT JSONL 导出器 |
| `training/sft.py` | 表达训练意图、连接数据和外部 trainer，不实现梯度训练 |
| `training/checkpoint.py` | 记录来源权重、训练状态和可供推理加载的模型位置 |
| `evaluation/evaluate.py` | 相同 Student Harness 的独立 dev/test 评估 |
| `evaluation/feedback.py` | 组织评估变化与训练数据来源，供 Teacher 学习反思 |
| `evaluation/metrics.py` | 汇总成功率、用量、动作来源、训练成本等实际记录 |
| `integrations/harbor.py` | `RSIHarborAgent`、Job/配置/结果转换、环境执行适配 |
| `integrations/slime.py` | 构造真实训练命令、启动外部程序、读取真实产物路径 |
| `integrations/tinker.py` | Teacher 的官方 renderer、采样、解析适配 |
| `integrations/inference.py` | Student HTTP 调用，以及选定服务的启动/停止/权重切换 |
| `config.py` | YAML 读取、简单组合、必要配置类型 |
| `state.py` | 保存当前阶段、轮次、模型、Teacher 版本及消费位置 |
| `cli.py` | 将 CLI 参数交给上述同一套函数；不复制业务逻辑 |

依赖方向应尽量清楚：工作流调用领域模块，`integrations/` 转换外部类型，`data/records.py` 保持独立。不要为了解决循环 import 引入全局服务定位器。

### 4.2 一个 run 的文件

```text
runs/<run_name>/
  config.yaml
  state.json
  rollouts/<rollout_id>/
    trajectory.jsonl
    teaching_log.jsonl
    result.json
    reflection.json
  memory/
    experiences.jsonl
  harness_versions/
    v000/skills/
    v001/skills/
  evolution/
    evolution_000001.json
  demonstrations/
    index.jsonl
  datasets/
    round_001/train.jsonl
    round_001/dataset.json
  checkpoints/
    round_001/checkpoint.json
  evaluations/
    development/round_000/
    development/round_001/
    test/
  harbor/
  logs/
```

步骤与教学记录使用 JSONL 方便逐步追加；最终结果使用 JSON。具体存储扩展名不改变数据语义。模型权重可以保存在 HPC 的其它目录，`checkpoint.json` 保存引用，无需重复复制大文件。

`harnesses/teacher/seed/` 是代码随附的初始资产；`runs/.../harness_versions/` 是某次实验实际采用的演化版本。Teacher 私有目录必须位于任务环境之外，不能作为 Harbor agent skills 或可见日志挂入 Student 容器。

---

## 5. 数据合同：先写清楚，再连接模块

用少量 Pydantic 模型或 dataclass 即可。复杂字段可以用普通列表/字典，避免每个字段都变成一个抽象类。

### 5.1 模型输入、输出与选择结果

```python
class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict

class AssistantResponse(BaseModel):
    reasoning: str = ""
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)

class ModelRequest(BaseModel):
    messages: list[dict]
    tools: list[dict]
    generation: dict

class ModelReply(BaseModel):
    response: AssistantResponse | None
    finish_reason: str | None
    usage: dict = Field(default_factory=dict)
    issue: str | None = None
    raw_response: dict | str | None = None

class SelectedResponse(BaseModel):
    accepted: AssistantResponse | None
    source: Literal["student", "teacher_act", "revise", "expert"]
    proposal: ModelReply | None = None
    is_normal_final: bool = False
    issue: str | None = None
    teacher_record: dict = Field(default_factory=dict)
```

以上是核心字段示意。实际实现补充请求 ID、阶段、调用用量等确实使用的字段，不建设通用事件模型。

关键要求：

- 内部工具参数始终是 `dict`。API wire 格式和训练格式分别转换。
- `is_normal_final` 根据**最终选定响应**及其完整性判定，不能沿用被替换 proposal 的停止状态。
- `ModelReply` 同时表示响应内容与调用状态，保留截断、解析失败等问题。
- 原始可获得 reasoning 保存在轨迹/私有日志中；历史投影只修改送入模型的副本。
- Tinker、Harbor、HTTP SDK 对象在 `integrations/` 边界转换，不渗入核心记录。

### 5.2 一步、一次 Rollout 和训练数据引用

| 记录 | 必要信息 |
|---|---|
| `StepRecord` | `step_index`；本步实际 `ModelRequest`；proposal；最终选择；实际工具观察；调用用量 |
| `RolloutResult` | task/rollout/trial 标识；步骤文件；Agent 停止原因；原始 verifier 结果；明确解释后的 task_success；Student/Teacher 版本 |
| `Experience` | 程序生成的递增序号与 ID；正文；来源类型/ID；相关轮次、Teacher 版本；证据引用 |
| `TeacherSnapshot` | 版本号、当前 Skills 目录 |
| `TeacherView` | 本次调用采用的 snapshot、Memory 截止位置和实际选择的 Experience IDs |
| `DatasetRef` | JSONL 位置；样本数；来源 rollout/step 索引；模型与上下文配置；数据池选择 |
| `TrainResult` | 来源 Student；dataset 引用；训练 checkpoint；HF 推理权重目录；实际训练配置 |

不用给每条记录计算哈希。普通连续 ID 或已有 Trial ID 足以把步骤、经验、数据集和训练结果连起来。

`task_success` 由 benchmark 的真实 verifier 解释产生，可以是 `true`、`false` 或尚未获得有效判断的 `null`，同时保留 verifier 状态。不要把 Agent 正常结束当作成功，也不要对所有 benchmark 一概写 `reward > 0`；保留原始结果并在薄适配处解释已选 benchmark 的成功语义。Verifier 自身失败和任务确实未通过应分开记录。

### 5.3 状态归属

**整个 run：**轮次、阶段、当前 Student、当前 Teacher 版本、已消费 Memory 位置、已消费 Reflection 完成位置。

**单条 Rollout：**accepted history、固定的 Student checkpoint、固定 TeacherView、任务私有教学记录、工具会话、用量和终止信息。

**单次 Reflection/Evolution：**开始时固定的输入、使用的 Skills 和实际消费范围。

同一个工作流是 run 状态的写入者；必要时用一把短时锁保护 Memory 追加/状态发布。写 `state.json` 可以采用临时文件替换，避免读者读到半份 JSON。不要围绕它设计事务数据库或跨机器锁。

---

## 6. Student、Controller 与唯一 Rollout Loop

### 6.1 `student/context.py`

实现：

```python
build_student_request(task, accepted_history, tools, config) -> ModelRequest
```

只接受已经提交的历史。保留工具 call ID 与 tool result 的配对，不把观察伪装成任意新 user 指令。

处理历史 CoT 时，先把后端返回的 `reasoning_content` 或正文中的模型思考表示规范化为内部字段，再在请求副本上保留/清空。不能只清空字段，却在正文里残留同一份 `<think>` 内容。

保存的是最终送入客户端的实际消息内容和生成设置；客户端若再做有语义影响的重写，应把最终请求也回交记录器。不要只保存更早的中间 Prompt，然后声称它就是 Student 所见输入。

当前主路径是一个任务 user 消息后的 assistant/tool 交互链。原始历史始终保留；上下文预算不足时使用明确的任务停止原因，首版不偷偷引入摘要 Agent 或重写历史。

### 6.2 `student/agent.py`

```python
async def generate(request: ModelRequest) -> ModelReply:
    ...
```

只调用模型并解析结果。不得在这里向正式历史 append、执行工具、判断任务成功或调用 benchmark verifier。

mini-swe-agent 的原始 `query()` 会立即加入历史，因此不能原样复制；需要的是它的简洁组织方式。[参考源码](https://github.com/SWE-agent/mini-swe-agent/blob/main/src/minisweagent/agents/default.py)

### 6.3 `interaction/controller.py`

以一个小型响应选择函数连接四组方法，方法分派集中在入口。

```python
async def choose_interactive(request, student, teacher, task_session):
    pre = await teacher.pre_generation(request, task_session)
    if pre.decision == "teacher_act":
        return select_teacher_task_response(pre)

    proposal = await student.generate(request)
    post = await teacher.post_generation(request, proposal, task_session)

    if post.decision == "revise":
        return select_replacement(proposal, post)
    return select_student_response(proposal, post)
```

这是首版完整路径，不是要求所有动作无条件调用 Teacher 两次：Teacher Act 分支本来就不生成 Student proposal。后续调度修改应留在 Controller；不让 Pre/Post 的调用规则散落在 Agent、Tools 或数据导出器中。

教学 JSON 至少区分：

```json
{"decision": "student_act", "reason": "私有教学判断"}
```

```json
{
  "decision": "teacher_act",
  "reason": "私有教学判断",
  "task_response": {"reasoning": "任务 reasoning", "content": "", "tool_calls": []}
}
```

Post 对应 `accept` 或 `revise`，Revise 同样提供完整 `task_response`。例子的空工具列表只表示结构，不是工具动作样例。

Teacher 的外层模型 reasoning 属于私有教学判断；**不能把它自动塞进 task_response.reasoning**。只有结构化 task_response 中明确给出的任务内容可以成为 Student 目标。

Harness-Zero 可参考实际请求、原 proposal、解析问题和完整替代响应的关系；不要复制其 replacement budget 用尽后自动 PASS 的策略。[review.py](https://github.com/metaevo-ai/harness-zero/blob/main/src/harness_zero/review.py)、[student.py](https://github.com/metaevo-ai/harness-zero/blob/main/src/harness_zero/student.py)

### 6.4 `interaction/rollout.py`

```python
async def run_rollout(harness, choose_response, recorder):
    while harness.can_continue():
        request = harness.build_request()
        selected = await choose_response(request)
        recorder.record_decision(request, selected)

        if selected.issue or selected.accepted is None:
            return recorder.finish("output_issue")

        harness.append_assistant(selected.accepted)

        if selected.is_normal_final:
            return recorder.finish("normal_final")

        for call in selected.accepted.tool_calls:
            observation = await harness.tools.execute(call)
            harness.append_tool_result(call.id, observation)
            recorder.record_observation(call.id, observation)

    return recorder.finish(harness.limit_reason())
```

最终代码需要让记录器同时区分“已选择响应”和“实际执行到了哪一个工具”。普通命令失败以真实观察继续交给模型；环境连接断裂等运行失败则明确记录，不伪造剩余工具输出。

正常 final 必须是完整、可解析、非空的最终回答。截断、空响应或解析失败不能当作正常结束。Student 给出 final 候选也先经过 Post；Teacher 可以把它替换成继续检查的工具调用。

若 proposal 无法解析，尽量将原始输出与 `issue` 交给 Review，让 Teacher 有机会 Revise；最终仍不可用则终止并记录。首版不增加另一个自动重新生成策略。

mini-swe-agent 的工具解析会拒绝没有 tool call 的响应，与我们的完成协议不同，这部分必须自行适配。[工具解析源码](https://github.com/SWE-agent/mini-swe-agent/blob/main/src/minisweagent/models/utils/actions_toolcall.py)

### 6.5 `student/tools.py`

先提供普通命令工具：

```python
await environment.exec(command=command, cwd=cwd, timeout_sec=timeout_sec)
```

参数以实际 Harbor 签名为准。一个命令调用结束后，不假定下个命令继承 shell 的 `cd` 或临时变量；用显式 `cwd` 或同一命令中的 shell 语义表达。

工具集合对 Student、Teacher Act、Revise 和 Expert 一致。Teacher 私有文件不作为任务工具可访问资源。不要把某个模型专有的特殊终止字符串带进公共协议。

---

## 7. Harbor：任务环境与完成事件

### 7.1 薄 Agent 适配

在 `integrations/harbor.py` 中实现 Harbor 的自定义 Agent。构造函数保留当前 BaseAgent 必需参数并调用 `super()`，不要凭记忆虚构签名。

核心公共接口：

```python
class RSIHarborAgent(BaseAgent):
    @staticmethod
    def name() -> str: ...
    def version(self) -> str | None: ...
    async def setup(self, environment) -> None: ...
    async def run(self, instruction, environment, context) -> None: ...
```

在 `run()` 真正开始时加载本条任务的 Student 与 TeacherView，然后调用统一 Rollout Loop，逐步填写 Harbor context 所需的结果与用量。`setup()` 不做实验调度，也不把 Teacher 私有资产传入环境。

通过公共 `import_path` 连接，示意：

```python
AgentConfig(
    import_path="rsiforteaching.integrations.harbor:RSIHarborAgent",
    kwargs={"run_state_path": str(run_state_path)},
)
```

创建与运行 Job：

```python
job = await Job.create(job_config)
job.on_trial_ended(on_trial_ended)
job_result = await job.run()
```

当前上游提供这些接口；不需要访问私有队列或修改 Harbor。[BaseAgent](https://github.com/harbor-framework/harbor/blob/main/src/harbor/agents/base.py)、[Job](https://github.com/harbor-framework/harbor/blob/main/src/harbor/job.py)

### 7.2 END hook

用完整 Trial END，而不是 AGENT_END 触发教学 Reflection。前者才具有最终结果。[Trial hooks](https://github.com/harbor-framework/harbor/blob/main/src/harbor/trial/hooks.py)

```python
async def on_trial_ended(event):
    report = convert_completed_trial(event)
    save_final_result(report)
    if report.phase == "teaching":
        register_success_if_applicable(report)
    if report.phase == "teaching" and method == "ours" and report.has_teaching_trajectory:
        teacher_learning.submit_reflection(report)
```

`submit_reflection` 登记一个后台 Task 后返回。Harbor 会 await hook，且 Trial 并发许可覆盖整个 Trial；直接在 hook 里等待模型反思会延迟释放任务位置。[Trial 生命周期](https://github.com/harbor-framework/harbor/blob/main/src/harbor/trial/trial.py)、[TrialQueue](https://github.com/harbor-framework/harbor/blob/main/src/harbor/trial/queue.py)

有真实教学过程但任务失败：反思并积累经验。环境启动失败、没有教学轨迹：记录运行失败，不虚构 demonstration reflection，不计入这类批次。

首版不主动增加 Harbor Trial 自动重试策略。我们自己的轨迹与私有记录存放在独立 run 目录，避免依赖可能随上游重试被清理的临时目录。

---

## 8. Teacher、统一 Memory 与 Skill 更新

### 8.1 Teacher Harness

复用模型客户端，分开每条任务会话及每次 Reflection/Evolution 输入。接口包括：

```python
pre_generation(request, task_session)
post_generation(request, proposal, task_session)
reflect_rollout(report, teacher_view)
reflect_learning(feedback, teacher_view)
evolve(current_skills, new_experiences, historical_experiences, modification_history)
```

这些不是五个独立的常驻 Agent。普通函数共享 Prompt/Skill 加载和模型客户端就够了。

`TeacherHarness` 必须按本次快照读取资产。不要在启动时永久缓存 seed，导致后续 Evolution 修改了自身 Skill 却不生效。

### 8.2 Reflection

Rollout Reflection 输入按时间顺序组织一次任务过程：任务、accepted 行动、实际观察、proposal/教学选择、最终结果和相关版本。不要把每一步的完整历史前缀重复展开。

返回 `list[ExperienceDraft]`；程序补齐 ID、来源、版本和创建顺序。零条经验是合法结果，不等于代码没有实现。

Reflection 开始时固定最新 Skills，记录至少两个版本：

- `source_teacher_version`：产生教学轨迹时使用的版本。
- `reflection_teacher_version`：本次反思使用的版本。

学习反馈 Reflection 读取同一轮实际训练记录与前后 dev 表现，避免把来自多个 Teacher 版本的数据全部归功于最后一个版本。

SkillOpt 的格式化和外置 Prompt 可以参考，其批量分析调度不复制。[reflect.py](https://github.com/microsoft/SkillOpt/blob/main/skillopt/gradient/reflect.py)、[meta_skill.py](https://github.com/microsoft/SkillOpt/blob/main/skillopt/optimizer/meta_skill.py)

### 8.3 Memory

一份 `memory/experiences.jsonl` 存储：

- 每条教学 Rollout 的反思经验。
- Student 学习反馈的反思经验。
- Evolution 过程中形成的改进经验。

提供三个主要能力：

```python
append(drafts, source, versions) -> list[Experience]
read_new(after, through) -> list[Experience]
select_history(context, budget) -> list[Experience]
```

只维护普通递增序号。初版历史选择保持透明、简单；实际选入的 Experience IDs 放入调用记录。

新的待处理经验和历史参考经验分开传入 Evolution。不得为了省上下文悄悄丢掉新经验，再把对应消费位置全部前移。首先通过合理批次和输入预算控制长度；若仍过长，明确报告并调整配置，而不是虚报已处理。

### 8.4 Evolution 输出与文件操作

```json
{
  "summary": "本次修改的目的与依据",
  "writes": [
    {"path": "teaching/SKILL.md", "content": "完整文件内容"}
  ],
  "edits": [
    {"path": "reflection/SKILL.md", "old_text": "精确原片段", "new_text": "替换后片段"}
  ],
  "deletes": ["obsolete/SKILL.md"],
  "experiences": [
    {"text": "本次改进中形成、值得后续继续使用的认识"}
  ]
}
```

所有 path 相对于可演化的 `skills/` 根目录。只允许修改这一集合内的文本资产；不把项目 Python 代码、任意宿主文件或静态协议模板交给模型修改。基本路径范围和操作格式检查是文件接口要求，不是性能门禁。

同一路径在一次 update 中只属于 write、edit、delete 中的一类。一个文件可以有多条 edit，按列表顺序执行，后续匹配面对前面修改后的文本。

精确唯一替换：

```python
def replace_unique(text, old_text, new_text):
    if not old_text:
        raise ValueError("old_text must not be empty")
    start = text.find(old_text)
    if start < 0:
        raise ValueError("old_text was not found")
    if text.find(old_text, start + 1) >= 0:
        raise ValueError("old_text matched more than once")
    return text[:start] + new_text + text[start + len(old_text):]
```

使用两次 `find` 也能识别重叠重复匹配。不要替换成模糊匹配、只改第一个匹配，或匹配失败时擅自追加到文件末尾。

### 8.5 发布与修正

1. 固定当前 snapshot，复制到一个普通候选目录。
2. 应用完整的 writes/edits/deletes。
3. 全部成功后形成下一个连续版本目录，并更新当前版本引用。
4. 文件操作或结构解析失败时，将准确错误和必要原文返回给模型，最多进行配置允许的少量修正，初版默认 1 次。
5. 修正版必须是完整 update；每次从同一个旧 snapshot 重新应用。
6. 修正后仍失败，记录错误、保留旧版本；让工作流明确报告失败，不标为已成功演化，不无休止重试。

有效的空修改集合表示 no-op：保留版本，记录本次 Evolution，正常推进该次已处理输入的位置。

Evolution 输出的新经验也写入统一 Memory。`evolution/evolution_*.json` 记录输入范围、使用版本、更新内容、修正和采用结果，是事实记录，不是另一套经验库。

新版采用后，后续开始的调用从新目录读取；正在执行的 Rollout 和 Reflection 不被中途改写。EvoSkill v2 可参考这种继承关系，但我们的更新仍是一次结构化调用。[版本参考](https://github.com/sentient-agi/EvoSkill/blob/v2.0.0/src/orchestrator/prompts/EVOLVER_SYSTEM.md)

---

## 9. 并行教学与 Teacher Learning 的具体组织

这部分只需要普通异步任务管理，不需要新调度框架。

### 9.1 `TeacherLearning` 的少量状态

建议持有：

```python
pending_reflections: set[asyncio.Task]
evolution_task: asyncio.Task | None
completed_reflection_count: int
last_evolved_reflection_count: int
last_evolution_memory_position: int
```

再使用已有 Memory/Skills/RunState。Memory 追加和对应 Reflection 完成计数的更新，以及 Evolution 读取两个截点，应各自在很短的同步操作中完成，避免计数与内容错开。必要的短时文件写锁即可；等待模型时不持有 Memory 写锁。

Reflection 任务完成后必须读取其结果或异常。不要在 done callback 中直接丢弃 Task，造成异常无人处理。成功或失败都要有明确记录；正常阶段交接时报告未完成的学习工作。

### 9.2 触发流程

```text
真实教学 Trial END
  提交并登记 Reflection Task
  Reflection 完成
  追加 Experience（可为零条）
  完成 Reflection 的计数加一
  若累计达到批次且没有 Evolution 运行，开始 Evolution
```

一次 Evolution 开始时，同时固定：

- `memory_through`：本次新经验读取截止位置。
- `reflection_through`：本次涵盖到第几条已完成 Reflection。
- 本次 Skills 快照和历史修改记录范围。

成功发布或有效 no-op 后，把“已消费”位置推进到这两个截点。**不能把当前计数整体清零**，否则模型调用期间新完成的 Reflection 会被吞掉。

Evolution 运行期间，新 Reflection 和 Experience 正常进入 Memory。只有成功发布或有效 no-op 后，才检查是否又积累到一批，并继续下一次串行 Evolution。有限修正后仍失败时，停止本次 TeacherLearning 的自动续发，让在途工作收尾，在阶段边界报告失败；保留旧截点供后续显式恢复。不能因截点未推进而立即重复发起同一次 Evolution。Evolution 自己追加的经验不会增加 Rollout Reflection 计数，因此不会反复触发自身。

### 9.3 阶段末尾与 SFT 后

`finish_teaching_round()` 完成：

1. 等待本轮已经提交的全部 Reflection。
2. 等待当前 Evolution，以及这些 Reflection 正常触发的后续 Evolution。
3. 若仍有未纳入 Evolution 的 Rollout Reflection，调用一次尾批 Evolution。
4. 该阶段成功完成后才固定 SFT 数据、进入训练。

不能因为尾批 Evolution 自己又产生 Experience，就不停“清空到 Memory 为空”。尾批的完成条件针对待处理教学 Reflection；改进经验可留待下一次正常触发。

SFT 后执行：

```python
experiences = await reflect_learning(feedback, latest_teacher_view)
memory.append(experiences, source=feedback.reference, versions=...)
await run_evolution(trigger="student_learning")
```

这是显式事件，不受演化批次是否凑满影响；仍复用同一个 Evolution 实现。

### 9.4 时序示意

```mermaid
sequenceDiagram
    participant H as Harbor Rollouts
    participant L as TeacherLearning
    participant T as Teacher
    participant M as Memory与Skills
    participant W as Experiment
    H->>L: Trial END与最终结果
    L-->>H: 登记后台任务后返回
    L->>T: 单条Rollout Reflection
    H->>H: 调度后续Rollout
    T-->>L: Experiences
    L->>M: 立即追加Memory
    opt 已完成Reflection达到批次
        L->>M: 固定输入范围与当前Skills
        L->>T: Evolution
        T-->>L: Structured Update
        L->>M: 整组应用并直接采用
    end
    W->>L: 教学阶段收尾
    L-->>W: Reflection与尾批Evolution完成
    W->>W: SFT、加载新权重、独立dev评估
    W->>L: 学习反馈
    L->>T: Learning Reflection
    T-->>L: Experiences
    L->>M: 追加同一个Memory
    L->>T: 同一个Evolution
```

---

## 10. Step-wise SFT 数据导出

### 10.1 唯一数据来源

`data/demonstration.py` 只登记**教学/Expert 数据生成阶段**中被真实 verifier 确认为成功的轨迹。dev/test 评估轨迹不加入 demonstration 索引。

`data/dataset.py` 实现：

```python
export_sft_dataset(demonstrations, output_path, tokenizer_config) -> DatasetRef
```

每一步从已存 `StepRecord.request` 取实际输入副本，再追加该步完整 accepted response。Teacher Act 没有发起 Student 调用时，也必须先存下该步按相同规则构造的 Student 请求。

导出时不能从完整原始历史重建出比当时更丰富的输入，也不能因当时 proposal 被拒绝而把 proposal 写进训练上下文。

### 10.2 一条合法样本示例

```json
{
  "messages": [
    {"role": "system", "content": "You solve the task using the available tools."},
    {"role": "user", "content": "Inspect the repository and complete the requested fix."},
    {
      "role": "assistant",
      "reasoning_content": "",
      "content": "",
      "tool_calls": [
        {
          "id": "call_001",
          "type": "function",
          "function": {
            "name": "execute",
            "arguments": {"command": "git status --short", "cwd": "/workspace"}
          }
        }
      ],
      "step_loss_mask": 0
    },
    {"role": "tool", "tool_call_id": "call_001", "content": " M example.py"},
    {
      "role": "assistant",
      "reasoning_content": "The requested change has been made and the task checks have completed.",
      "content": "The requested fix is complete.",
      "tool_calls": [],
      "step_loss_mask": 1
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "execute",
        "description": "Execute a command in the task environment.",
        "parameters": {
          "type": "object",
          "properties": {
            "command": {"type": "string"},
            "cwd": {"type": "string"}
          },
          "required": ["command"]
        }
      }
    }
  ],
  "metadata": {
    "rollout_id": "rollout_000001",
    "step_index": 1,
    "student_checkpoint": "student_0",
    "teacher_version": "v003",
    "response_source": "revise"
  }
}
```

这只是消息配对与 loss 位置的样例，不作为 benchmark 结果、训练 fixture 的事实证据或教学策略模板。

注意：

- 历史 assistant 全部显式 `step_loss_mask=0`，当前唯一目标为 1。
- 工具观察和 system/user 都是条件输入，不作为 assistant 目标。
- `function.arguments` 在训练 JSON 中保持对象；只在需要字符串参数的 API 序列化处转换。
- accepted 的 task reasoning 与工具调用属于同一个目标，不拆开丢弃。
- 每个目标带来源索引，方便回到原轨迹；不为此创建额外数据版本管理系统。

### 10.3 Qwen 模板与历史 CoT

两个具体模型的官方模板对当前 thinking 的默认值不同，因此请求时显式传 `enable_thinking=true`。`preserve_history_cot` 是我们自己的历史投影配置，并非模板自带参数。[0.8B 模板](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/chat_template.jinja)、[4B 模板](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/chat_template.jinja)

实现顺序：

1. 从 accepted 原始历史生成本步实际输入。
2. 根据配置保留或移除历史 reasoning。
3. 保存本步实际输入。
4. 导出训练样本时在其后追加当前 accepted target，保留当前任务 reasoning。

不要对加上当前 target 的整个样本统一“清空 reasoning”，那会错误删掉本次应监督的内容。

当前单任务 user + assistant/tool 主路径可使用 slime 的原生 `qwen3_5` mask。它按 `step_loss_mask` 选择目标、处理 assistant/thinking 前缀，并保留目标结束标记，不需要另造 token mask 框架。[slime mask](https://github.com/THUDM/slime/blob/main/slime/utils/mask_utils.py)

后续若正式选择关闭当前 thinking，或增加会改变模板历史处理的真实 user 消息，再对确切需求做窄适配；本轮不为这些未选路径建设新渲染器。

### 10.4 长度与完整性

slime 的消息列表路径不会替我们执行普通字符串的长度过滤。[Dataset 实现](https://github.com/THUDM/slime/blob/main/slime/utils/data.py)

导出时使用当前实际 tokenizer/template 计算一次完整样本长度，使生成预算与训练长度可对应。若超长，指出 rollout/step 和长度问题；首版不静默截掉 target，也不默认丢一部分步骤后继续宣称完整轨迹监督。长度策略变化应明确成为配置/研究决定。

空成功数据集明确返回“无可训练数据”，不能调用空训练或复制旧权重冒充新 checkpoint。其它纯数据工作可以正常完成。

---

## 11. 模型调用：Tinker 与 Student 推理服务

### 11.1 `integrations/tinker.py`

使用官方 Kimi tokenizer、renderer、sampling client 和解析器。模型标识和 renderer 名从 cookbook 的当前模型信息读取，并允许配置覆盖。[Kimi renderer](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/renderers/kimi_k31_pro.py)、[model_info](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/model_info.py)

适配路径是：

1. 获取 Kimi K3.1 Pro 对应 tokenizer/renderer。
2. 将本项目消息转换为官方 Message/工具表示。
3. `build_generation_prompt` 构造输入。
4. 用 renderer 的 stop sequences 采样。
5. `parse_response` 得到消息和终止状态。
6. 转换为项目的 `ModelReply`，保留 reasoning、content、tool calls、用量与问题。

SDK 的方法名、await 方式以本地版本和官方示例为准；不要凭记忆编造 `sample_async` 或 `create_sampling_client_async`。[官方聊天示例](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/chat_app/tinker_chat_cli.py)

`ParseTermination` 按其真实属性判断正常结束，不能简单 `bool(termination)`。Kimi parser 会特别区分真正 sampled stop 和截断后的解析情况。[renderer adapter](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/renderers/tml_renderers_adapter.py)

区分两类请求：

- **Expert 任务求解：**使用正常任务消息与原生工具声明，生成任务 assistant 响应。
- **教学、反思、演化：**外层输出是本项目的结构化决定/经验/update。任务工具 schema 可以作为教学输入描述约束内层 task_response；不要让外层 Teacher 工具调用越过 Controller 直接执行任务动作。

结构化协议使用清晰 Prompt 和正常 JSON 解析即可。只有确实受当前 Tinker 支持时才使用其额外结构化输出功能，不假定它具有其它提供商的 `response_format` 参数。

凭据从环境读取，不写入配置文件或日志。Base、导出数据等不使用 Teacher 的入口不得要求 Tinker 凭据或提前导入全部 Teacher 后端。

### 11.2 `integrations/inference.py`

实现 OpenAI-compatible Chat Completions 的异步客户端，保留 messages、tools、reasoning、call ID、finish reason 和实际 usage。可用一个现成 HTTP/SDK 客户端，不建设通用多提供商框架。

模型调用的正常输出和 provider transport error 分开记录。请求设置中显式携带：

```json
{
  "chat_template_kwargs": {
    "enable_thinking": true
  }
}
```

具体放在 SDK `extra_body` 还是 HTTP body，由实际接口决定。记录实际采用的服务模型标识和 checkpoint。

### 11.3 首版服务示例与权重切换

为了让 `activate_student` 有一条具体实现，本方案采用 **SGLang 作为服务脚本的首版工程示例**。这是可替换的部署起点，HPC 的最终环境尚未锁定；本轮不同时实现 SGLang/vLLM 等多套生命周期管理。

示例启动命令：

```bash
python -m sglang.launch_server \
  --model-path "$RSI_STUDENT_MODEL_PATH" \
  --host 127.0.0.1 \
  --port 8000 \
  --tp-size 1 \
  --context-length "$RSI_STUDENT_CONTEXT_LENGTH" \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder
```

这条示例结合了具体 Qwen 模板、官方服务说明与 parser 语义。0.8B 开启 thinking 是本方案显式设置，不是声称它的默认行为如此。[4B 官方说明](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/README.md)、[0.8B 官方说明](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/README.md)

实施时只需补读正在使用的 SGLang 版本中与这条命令有关的文档/源码；如需本地参考也放 `references/sglang/`。不要为此展开新的后端比较项目。[请求模板参数](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/openai/serving_chat.py)、[reasoning parser](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/parser/reasoning_parser.py)

实际实现：

- `start_student(checkpoint, config)` 启动当前项目管理的服务进程，并保存其句柄。
- `stop_student(handle)` 只停止本项目启动的进程，不全局 `pkill python/ray`。
- `activate_student(new_checkpoint, config)` 在阶段边界使用新模型目录启动服务；沿用后端原有启动完成机制/日志，不另建探针或健康检查服务。
- 仅在服务已经实际以该目录启动后更新 active Student 引用；不要启动失败却先把状态标成新模型。
- 首版若训练和推理共用设备，教学阶段收尾后停止本项目的推理进程，SFT 后再启动新权重。资源分配由配置控制，不推测 GPU 型号或数量。
- 已有外部服务可供独立评估使用；完整多轮训练工作流必须有真实切换方式。若由用户管理服务，不能自动假定它已经加载新权重。

`tp-size=1`、端口和模型路径是示例参数。脚本应接收实际配置，不把单卡或某种 HPC 拓扑写成固定要求。

---

## 12. slime SFT、checkpoint 与模型更新

### 12.1 项目与 slime 的边界

`training/sft.py` 组织训练意图：

```python
await train_student(
    initial_student=current_student,
    dataset=dataset_ref,
    output_dir=round_output_dir,
    config=sft_config,
) -> TrainResult
```

`integrations/slime.py` 把它转换为外部训练命令，传递数据、当前权重、模型配置、输出路径和用户填写的资源参数。

核心代码不导入 slime 的 `Sample`、Megatron 或 Ray 类型。本地可写数据和 Teacher 代码，无需完整 GPU 训练环境。

训练先完成当前文本/工具任务的全参数语言模型 SFT 路径；不同时实现 LoRA、QLoRA、adapter merge 或视觉训练流程。

### 12.2 要使用的原生 SFT 入口

已核查的关键参数：

```text
--rollout-function-path slime.rollout.sft_rollout.generate_rollout
--prompt-data <train.jsonl>
--input-key messages
--tool-key tools
--n-samples-per-prompt 1
--loss-type sft_loss
--loss-mask-type qwen3_5
--calculate-per-token-loss
--disable-compute-advantages-and-returns
--debug-train-only
```

`--debug-train-only` 是 slime 原生的纯训练运行模式，不是在要求建立 smoke-test。[SFT 入口](https://github.com/THUDM/slime/blob/main/slime/rollout/sft_rollout.py)、[官方 SFT 启动示例](https://github.com/THUDM/slime/blob/main/scripts/run-qwen3.5-35B-A3B-sft.sh)

不要在 Dataset 层启用 `--apply-chat-template`，因为这个 SFT 入口需要 messages 列表。不要自己把 `response_length` 改成 mask 中 1 的总数；沿用现成逻辑。

0.8B 与 4B 使用各自上游模型参数文件，不能复制 35B MoE 配置：

- [qwen3.5-0.8B.sh](https://github.com/THUDM/slime/blob/main/scripts/models/qwen3.5-0.8B.sh)
- [qwen3.5-4B.sh](https://github.com/THUDM/slime/blob/main/scripts/models/qwen3.5-4B.sh)

可以用一个小型 Bash launcher source 这些参数，再调用实际版本的 `train.py`。程序传参尽量用参数列表或明确引用的变量；不要拼接含用户文本的任意 shell 字符串。

只提取需要的训练配置，不复制上游示例的全局进程清理、固定机器名、SSH 列表、显存比例或硬件数量。

### 12.3 新一轮训练与中断恢复

这两者必须分开：

| 情况 | 权重与状态 |
|---|---|
| 新一轮 SFT | 从当前 Student 权重初始化，使用本轮选定数据；首版不隐式延续上一轮 optimizer/cursor |
| 同一轮训练中断恢复 | 使用这轮真实训练 checkpoint，按 slime 已有机制恢复其训练状态 |

当前 slime checkpoint loader 能识别 HF 与 Megatron 输入，并有 HF 到训练模型的内部加载路径，不需要预设每轮都运行独立权重转换脚本。[checkpoint.py](https://github.com/THUDM/slime/blob/main/slime/backends/megatron_utils/checkpoint.py)

本地 Codex 应根据实际版本确认 `--load`、`--hf-checkpoint`、保存参数及恢复参数的确切组合，在 launcher 中写清，不凭参数名字猜语义。

### 12.4 训练产物

`TrainResult` 区分：

```python
training_checkpoint_path  # 训练状态，供同一轮恢复
inference_model_path      # 实际可被推理服务加载的 HF 权重目录
source_student_checkpoint
dataset_ref
training_config
```

利用 slime 原生 `--save-hf` 及其输出模板。输入模型目录和新输出目录分开；只引用实际产出的模型，不捏造路径。[模型保存调用](https://github.com/THUDM/slime/blob/main/slime/backends/megatron_utils/actor.py)、[HF saver](https://github.com/THUDM/slime/blob/main/slime/backends/megatron_utils/hf_checkpoint_saver.py)

训练 subprocess 结束后检查其返回状态与声明的实际产物位置即可，不建设模型文件哈希或另一套转换平台。

slime 的纯训练模式不会替我们更新独立 Student 服务。完整交接是：

```text
SFT 结束
得到实际 HF 推理目录
activate_student(新目录)
独立 dev 评估
Teacher 学习反馈 Reflection → Memory → Evolution
下一轮教学
```

---

## 13. 评估与外层 Workflow

### 13.1 评估

`evaluation/evaluate.py` 使用同一 Student Harness 和 Harbor 适配，响应选择器为 Student-only。评估入口不装载 Teacher Skills/Memory，不执行教学 Reflection 或 Evolution。

- round 0 先有独立 dev 基线，之后每次 SFT 后能得到可比较的 dev 结果。
- dev 用于学习反馈；最终 test 只用于报告，不进入 Memory 和 Evolution。
- 评估轨迹保留在评估目录，不进入成功 demonstration 训练索引。
- 任务成功、任务未通过、基础设施错误和 verifier 错误分别保存。报告实际任务数和异常数，不用随意改变分母隐藏失败。
- 同一个正式对比中，各方法的任务、评估 Harness、模型输入设置和预算保持明确可比较。

`evaluation/feedback.py` 汇总：本轮训练用了哪些轨迹/Teacher 版本、训练前后哪个 Student、同一 dev 任务集的表现变化、训练配置和相关示例。它提供事实，Teacher 再据此反思；不凭相关性自动把效果归因于最后一次 Skill 修改。

### 13.2 Metrics

从已经记录的数据汇总即可：

- benchmark 的实际成功/完成情况。
- teaching 成功轨迹数与 SFT 样本数。
- Student Act、Teacher Act、Revise 的数量。
- Student 和 Teacher 实际模型用量、调用次数与运行时间。
- Reflection/Evolution 次数与版本变化。
- 每轮训练数据、训练时间和 checkpoint 来源。

被拒绝的 Student proposal 仍消耗 token，必须计入实际成本。若模型后端未返回某种费用信息，保留缺失，不推算成有保证的真实账单。

不额外调用模型评分，不增加专门监测平台。

### 13.3 一轮 Ours

```python
async def run_round(runtime, round_spec):
    await run_teaching(runtime, round_spec.tasks)
    await runtime.teacher_learning.finish_teaching_round()

    dataset = export_sft_dataset(
        select_demonstrations(runtime, round_spec),
        round_spec.dataset_path,
        runtime.tokenizer_config,
    )

    await runtime.inference.stop_if_managed()
    trained = await train_student(
        initial_student=runtime.student,
        dataset=dataset,
        output_dir=round_spec.training_dir,
        config=round_spec.sft,
    )
    runtime.student = await activate_student(trained.inference_model_path)

    evaluated = await evaluate_student(runtime.student, runtime.dev_tasks)
    feedback = build_learning_feedback(
        runtime.previous_evaluation, evaluated, trained, dataset
    )
    await runtime.teacher_learning.learn_from_student(feedback)
    runtime.previous_evaluation = evaluated
```

这是业务顺序示意，生命周期/配置参数按实际实现补齐。若导出得到空训练数据，按第 10.4 节明确结束本轮的训练路径并保留当前模型，在停止服务或调用 trainer 之前处理；不要继续伪造新 Student 和学习增益。不要让主流程掌握每个第三方 SDK 的内部细节。

### 13.4 简单恢复能力

支持明确阶段边界的接续即可，例如教学资料已经产出后，继续导出/SFT；SFT 已完成后，继续加载模型和评估。

- `state.json` 保存已完成阶段、实际产物和当前引用。
- 使用现有结果文件区分已完成与未完成工作。
- Teacher 学习状态保存消费位置与相关计数，不靠“Memory 已有内容”就猜所有反思已被演化。
- 首版不实现进程在任意工具指令中途崩溃后的透明 exactly-once 重放，不强行复活失效容器或猜 optimizer 位置。
- 明确恢复失败阶段时使用已有 artifact，而不是自动重复整次实验。

恢复设计只服务实际长实验，不额外创建任务平台、复杂日志重放或后台修复服务。

---

## 14. Prompt、Seed Skills 与资产加载

用户希望先完成代码，再详细打磨 Prompt/Skills。执行时应完成**最小真实可用的协议内容**，而不是用空文件、固定空经验或永远 no-op 的 Evolution 代替功能。

### 14.1 固定协议 Prompt

可先组织为：

```text
harnesses/teacher/seed/prompts/
  base.md
  teaching.md
  reflection.md
  evolution.md
harnesses/student/prompts/
  system.md
  swebench.md
  terminalbench.md
```

Prompt 首版写清：角色、实际输入、输出 schema、可用工具/文件修改范围，以及任务 reasoning 与私有教学判断的区别。不在 Python 中到处嵌入长 Prompt。

Teacher teaching 最少能够输出真实 Pre/Post 决定与完整 task_response；Reflection 根据真实过程产生经验；Evolution 根据当前技能与经验作出真实 writes/edits/deletes 或合理 no-op。

不把尚未讨论的复杂教学启发式塞进首版 Prompt，也不硬编码频繁干预、固定长度总结或固定周期压缩。

### 14.2 Seed Skills

可以先创建少量短的工程起始内容，例如分别说明教学、反思、演化用途。若使用 `teaching/SKILL.md`、`reflection/SKILL.md`、`evolution/SKILL.md`，它们只是初始示例组织，**loader 和算法不能假定永远是这三个文件**。

- loader 从当前快照发现 Skills，不从 seed 绝对路径永久读取。
- 当前阶段的固定协议优先保证输出格式；Skill 内容提供可演化的能力知识。
- 可创建新的 Skill 目录并删除旧的，普通文本附属内容按明确路径一并加载。
- 首版不把任意可执行脚本当 Skill 自动运行，不增加文件编辑工具循环。
- 内容很少时整体加载即可；不要提前设计 skill router、向量索引或复杂分层检索。

在 README 中把这些内容标成“首版可运行 seed，尚待研究打磨”，不要声称它们已经验证有效。

### 14.3 资源定位

本地与 HPC 主要使用项目 checkout 的 editable install。配置中清楚给出 `harnesses/` 根目录，并相对项目/配置位置解析；不要假设所有命令都从仓库根目录执行。

如果选择支持 wheel 分发，应在打包配置中真实包含所需资产；首版不必为此另建资源管理器。安装方式、资源路径和 README 命令要一致。

---

## 15. 配置、CLI 和脚本

### 15.1 配置组织

保留已约定的 `configs/models/`、`benchmarks/`、`methods/`、`training/`、`experiments/`。采用少量 YAML 读取和显式组合：

1. 实验文件引用 model、benchmark、training 配置。
2. 方法使用 `--method` 或 method 配置选择。
3. 用户机器路径在 `configs/local/` 或环境变量中覆盖。
4. 启动时把解析后的非秘密配置保存到 run 的 `config.yaml`。

不必引入复杂配置框架、任意递归继承或命令行表达式语言。

需要表达的配置组：

| 组 | 主要字段 |
|---|---|
| experiment | 名称、method、轮数、输出目录、随机种子（如使用） |
| benchmark | 名称/版本、Harbor 格式任务路径或已支持的数据来源、train/dev/test 清单 |
| student | 模型路径/服务标识、API 地址、生成预算、显式 thinking、历史 CoT、任务上下文预算 |
| teacher | Tinker 模型、renderer、调用参数、seed 位置；密钥只引用环境变量名称 |
| interaction | 两个介入接口的配置入口；默认完整路径，不增加跳过启发式 |
| teaching | 任务并发、步数/超时、工具参数 |
| teacher_learning | 演化批次、Reflection 并发、输入预算、结构化修正次数 |
| training | 数据池选择、slime 路径/解释器/launcher、模型结构文件、训练超参数、输出目录 |
| inference | 服务启动参数、解释器、模型路径占位、端口、并行度 |
| evaluation | dev/test 任务引用、独立预算与输出设置 |

示例中用清楚的占位值表示真正需要用户环境填写的内容，并在运行对应阶段时指出具体缺项。纯导出命令不验证 Teacher 密钥，Base 不要求 slime 已安装。

### 15.2 Benchmark 任务准备

- 首版把 Harbor 可运行的任务目录/任务集作为边界，不重新实现 SWE-bench 或 Terminal-Bench verifier。
- 阅读当前 Harbor 的相关 adapter/任务准备入口；若已有官方格式转换，写一个薄准备脚本调用它，不复制整个转换工程。
- 用 `rg --files references/harbor` 定位当前版本的 SWE-bench/Terminal-Bench 相关路径，按真实源码与文档写命令，不编造下载/转换参数。
- 训练、dev、test 清单显式配置。不要默认把整个官方评测集合都用来教学，再用同一集合汇报泛化结果。
- 任务所需容器运行方式由 HPC 条件决定；不假定可以在受限集群直接启动 Docker，也不自行建设环境后端。

本轮在本地完成脚本和接入代码。真实任务环境、模型 rollout 与 benchmark 验证由用户之后在 HPC 上运行，不属于本地交付检查；文档应写明对应的 HPC 运行入口，不把空任务列表当作成功评估。

### 15.3 CLI

首版提供下面这些实际有用的命令即可，名称可以微调但 README 必须与代码一致：

```text
rsiforteaching run --config <experiment.yaml> --method ours
rsiforteaching teach --config <experiment.yaml> --method static_teaching
rsiforteaching export-sft --run-dir <run_dir> --round 1
rsiforteaching train --run-dir <run_dir> --round 1
rsiforteaching evaluate --config <experiment.yaml> --checkpoint <hf_dir> --split dev
rsiforteaching summarize --run-dir <run_dir>
```

阶段接续可以作为 `run` 的一个明确参数实现，不必再做复杂 CLI。`summarize` 根据已有结果生成表格/JSON，不引入仪表盘。

这里不要求 `doctor`、`probe`、`smoke` 或通用预检命令。

### 15.4 脚本

按实际需要创建，避免空目录和模板泛滥：

- `scripts/setup/`：项目安装说明/小脚本，及调用已有任务转换的薄入口。
- `scripts/inference/`：一条选定 Student 服务的启动脚本。
- `scripts/training/`：slime SFT launcher，不改上游训练代码。
- `scripts/hpc/`：用户已有调度方式的参数化入口示例。资源字段由用户填写；不猜分区、节点、GPU 或账户。

本地 Codex 不连接 HPC。用户在 HPC 通过 `git pull` 同步，再使用这些入口运行。slime 的训练解释器可以直接写在配置命令中，因此无需在算法工作流里手动切换 shell 环境。

---

## 16. 按这个顺序实施

本轮交付记录：阶段 1–10 已实现。CPU 完成 editable 安装、六个 CLI 帮助、配置加载、五个合同测试、两份 Qwen 模板文本渲染和产物抽查。未连接 HPC，未运行实际 tokenizer/slime token mask、真实模型服务、训练或 benchmark。阶段 0 的本地代理无法执行 Git clone，已按提交读取七个项目的真实源码并保存阅读副本。当前工作区初始化为 main；.git 的写权限阻止配置 origin。阶段 11 的根目录 git add 因 index.lock 只读而失败，GitHub 接口写入返回 403；交付改用独立 main 提交及可离线读取的 Git bundle。

以下是执行清单，按依赖顺序完成。每阶段的“完成标志”说明应具备的功能，不要求每阶段都跑一套测试或向用户申请确认。先把功能写通，再集中验证关键合同。

### 阶段 0：建立仓库与源码参考

- [x] 确认当前工作目录是用户指定的 `RSIforTeaching/`。
- [ ] 按第 3 节初始化/接续 Git、设置远程，保持 `main`。
- [x] 写 `.gitignore`，把 `references/` 与运行数据排除。
- [ ] 克隆或复用七个主要参考仓库，下载两个 Qwen 小型模板文件。
- [x] 阅读当前实施阶段需要的源码，先核对 Harbor、mini、Harness-Zero 的运行路径，再核对训练与 Teacher 相关部分。
- [x] 在 `docs/references.md` 简要记录读取路径、采用版本、借鉴/复制部分和必要许可说明。

**完成标志：**有正确的项目远程、被忽略的参考源码和一份简短来源记录。不是生成长篇调研报告后停下。

### 阶段 1：项目基础、数据合同与配置

涉及：`pyproject.toml`、`config.py`、`state.py`、`data/records.py`、`data/trajectory.py`、基本 `cli.py`。

- [x] 建立 `src/rsiforteaching` 包和 CLI entry point。
- [x] 选定与 Harbor 兼容的 Python/依赖声明；保持训练依赖在项目外。
- [x] 实现第 5 节的必要数据结构、API/训练消息转换和普通 JSON/JSONL 写入。
- [x] 实现 run 目录、解析后的配置保存、状态读写和相对路径解析。
- [x] 定义 phase/method/stop reason 等实际用到的少量枚举或 Literal。
- [x] 建立配置读取与简单显式组合，不先引入大型配置框架。
- [x] 按本文要求写一个简短 `AGENTS.md`。

**完成标志：**其它模块能使用同一套明确的数据对象与配置，导出/读取记录不需要导入 GPU 栈；CLI 不是业务逻辑的另一份复制。

### 阶段 2：Student、工具和基础 Rollout

涉及：`student/`、`interaction/rollout.py`、`integrations/inference.py` 的客户端部分、`data/trajectory.py`。

- [x] 实现实际消息构造、历史 CoT 投影和输入保存。
- [x] 实现纯生成 Student Agent，正确保留 finish reason、原始输出和解析问题。
- [x] 实现 native `execute` 工具 schema、参数转换和真实观察格式。
- [x] 实现只接收 accepted response 的唯一执行循环。
- [x] 区分正常 final、输出问题、步数/时间/上下文限制与环境异常。
- [x] 支持多个工具调用顺序执行及其正确 ID 配对。
- [x] 实现 Student-only chooser，供 Base/独立评估使用。

**完成标志：**核心循环是实际执行代码，生成与提交已经分开；正常 final 不需要专门工具或魔法字符串。

### 阶段 3：Harbor 接入与任务结果

涉及：`integrations/harbor.py`、`workflows/teaching.py`、`evaluation/evaluate.py` 的基础路径。

- [x] 根据本地真实 BaseAgent/Job 签名实现 `RSIHarborAgent`。
- [x] 将 Harbor environment 接到相同 Tools/Loop。
- [x] 通过公共 Agent `import_path` 创建 Job。
- [x] 在 `run()` 真正开始时读取当前任务的模型/Teacher 引用。
- [x] 转换 Trial 最终结果，分清正常任务成败、未知结果和运行错误。
- [x] 在 END hook 中保存结果；学习回调先留一个明确的函数参数，后续接到真实 TeacherLearning。
- [x] 实现 Harbor 格式任务目录输入，以及已选 benchmark 的成功结果解释。
- [x] Teacher 私有记录放在独立 run 目录，不挂入任务环境。

**完成标志：**Harbor 调用路径的代码完整，任务环境、过程和 verifier 结果的交接实现齐全。真实任务运行由用户之后在 HPC 完成，本地不需要启动 benchmark 环境来证明这一阶段完成，也不制作假 benchmark 结果。

### 阶段 4：Teacher 调用与交互教学

涉及：`integrations/tinker.py`、`teacher/harness.py`、`teacher/teaching.py`、`interaction/controller.py`、最小协议 Prompt。

- [x] 按官方 Kimi tokenizer/renderer/sample/parse 接口实现 Tinker adapter。
- [x] 保留正确消息字段与停止状态，不发明 SDK 方法名。
- [x] 实现最小可用的 Pre/Post Prompt 和结构化结果解析。
- [x] 实现 Student Act、Teacher Act、Revise 三条路径。
- [x] Teacher Act/Revise 返回完整 task response，Teacher 外层 reasoning 留在私有记录。
- [x] malformed proposal 可以送入 Review；最终无法使用时明确记录失败。
- [x] 实现 Expert 独立任务响应 chooser，复用相同任务 loop/tools。
- [x] Static 与 Ours 使用同一个交互 Controller；暂不增加自动跳过规则。

**完成标志：**完整替换语义在真实代码中存在，所有选择都先于执行；没有固定返回 accept 的假 Teacher。

### 阶段 5：Reflection、Memory 与 Skill 文件演化

涉及：`teacher/reflection.py`、`memory.py`、`evolution.py`、`skills.py`、最小 Reflection/Evolution Prompt 与 Seed。

- [x] 实现逐 Rollout 的真实 Reflection 输入与 Experience 输出。
- [x] 实现学习反馈 Reflection 的同类接口。
- [x] 实现统一 Memory 追加、区间读取、简单历史选择和来源补充。
- [x] 实现当前 Skill 快照加载，支持任意数量文本 Skills。
- [x] 实现一次 Structured Evolution：当前技能、新/历史经验、修改记录 → update。
- [x] 实现 write/edit/delete、唯一精确匹配、整组应用和连续版本发布。
- [x] 实现有限修正，从同一旧版本重新应用完整 update。
- [x] 实现 no-op、失败记录、Direct Adoption，确保下一次 Evolution 读取自身新版 Skill。
- [x] Evolution 的改进经验写回同一个 Memory，不增加额外反思调用。

**完成标志：**不是一个永远返回空列表/no-op 的接口壳；在给定真实模型回复时，Skills 能被实际创建、编辑、删除并供下一次调用使用。

### 阶段 6：即时反思、批次演化和阶段交接

涉及：`workflows/learning.py`、`workflows/teaching.py`、`state.py`。

- [x] END hook 快速提交并登记 Reflection Task，释放 Harbor 任务位置。
- [x] Reflection 完成后立即写 Experience，按 Rollout Reflection 完成数计批次。
- [x] 固定 Memory 和 Reflection 双截点；模型调用期间允许新经验继续进入。
- [x] 同一 run 串行 Evolution，成功/no-op 后才续发下一批。
- [x] 有限修正失败停止自动续发，阶段收尾报告，不形成同批重试循环。
- [x] `finish_teaching_round` 收齐后台工作并处理尾批。
- [x] `learn_from_student` 明确执行学习反馈 Reflection → Memory → 同一个 Evolution。

**完成标志：**小批次演化和 SFT 后演化均真正接通；并发期间新增经验不会因计数清零而丢失，阶段结束不会留下无人持有的后台任务。

### 阶段 7：demonstration 索引与 SFT 导出

涉及：`data/demonstration.py`、`data/dataset.py`。

- [x] 只登记教学阶段、真实成功的轨迹；保留失败轨迹供反思但不加入 SFT。
- [x] 用每步实际输入与 accepted response 导出 JSONL。
- [x] 实现历史 mask=0、当前 target mask=1，包括最终回答和多工具调用响应。
- [x] API 参数字符串与训练参数对象正确分开。
- [x] 历史 CoT 投影不影响当前目标 reasoning。
- [x] 用实际 tokenizer/template 处理长度并明确报告超长步骤。
- [x] 写 DatasetRef，记录本轮/累计选择和来源轨迹/Teacher 版本。

**完成标志：**产物可以直接交给已核查的 slime SFT 入口；不是把原始 HTTP 日志改名成 `train.jsonl`。

### 阶段 8：真实训练 launcher 与 Student 权重切换

涉及：`integrations/slime.py`、`training/`、`scripts/training/`、`integrations/inference.py` 的服务部分、`scripts/inference/`。

- [x] 用上游真实模型参数和 SFT flags 生成命令，不复制 35B 模型设置。
- [x] 实现外部解释器/launcher、工作目录、数据、输入模型和输出目录传递。
- [x] 明确新轮次训练与同轮恢复的不同参数。
- [x] 使用原生 HF 导出，TrainResult 引用实际产物。
- [x] 完成一条 SGLang 服务启动/停止/新目录加载路径。
- [x] 模型切换发生在阶段边界，之后评估和下一轮教学都使用新权重。
- [x] 本地完成全部训练调用与服务切换代码，写清用户后续在 HPC 上运行和验证这些路径的命令；不在本地启动 GPU 服务或训练。

**完成标志：**完整实现 subprocess/客户端调用、训练产物读取和服务切换，不能只生成命令字符串或修改 state 就算完成。这些代码的 GPU 实际运行验证留在后续 HPC 阶段，不是本地交付条件。

### 阶段 9：完整实验、四组方法、CLI 与配置

涉及：`workflows/experiment.py`、`evaluation/`、`cli.py`、`configs/`。

- [x] 实现 round 0 dev 基线以及教学 → Teacher 收尾 → 导出 → SFT → 激活 → dev → Teacher 学习反馈的顺序。
- [x] Base、Expert SFT、Static、Ours 都通过相同业务函数组合，没有四份 loop。
- [x] dev/test 阶段不会意外触发训练数据登记或 Teacher 跨任务学习。
- [x] 实现两个模型与两个 benchmark 的示例配置，真实部署字段明确留给用户填写。
- [x] 配好直接阶段命令和简单阶段接续。
- [x] 实现从已有记录输出结果汇总，足以将多个 run 整理为方法对比表。
- [x] 补充任务准备与 HPC 启动入口，不连接或假装控制用户 HPC。

**完成标志：**核心功能从 CLI 到第三方调用已有连续路径；缺少的是具体环境或正式研究参数，而不是未写完的算法函数。

### 阶段 10：集中验证与文档交付

- [x] 完成第 17 节列出的少量关键验证，修正明确问题。
- [x] 对已有正常功能做一次代码走读，删除重复逻辑、无用抽象和占位返回。
- [x] README 给出安装、配置、主要命令、GitHub/HPC 同步方式以及实际未运行项。
- [x] `docs/algorithm.md` 与实现一致；`architecture.md` 描述模块边界；`implementation.md` 记录实际入口。
- [x] `docs/experiments.md` 区分工程示例与正式研究设置；`decisions.md` 只记录本轮确实作出的选择。
- [x] 检查复制代码的必要来源和许可说明，保留原作者所需声明。
- [x] 删除无必要的空文件/空目录；没有内容的文档可合并，避免为了目录图制造空壳。

**完成标志：**用户能阅读 README 后在 HPC 填入实际配置运行；本地验证和 HPC 未验证部分分别说清。

### 阶段 11：提交并推送 `main`

- [x] 按第 18 节核对文件范围和忽略规则。根目录暂存受权限限制，使用同一文件清单生成交付提交。
- [x] 将完成的项目代码和文档打包为独立的 `main` 提交，并保留 Git bundle。
- [ ] 推送到 `https://github.com/ccckkk567/RSIforTeaching.git`。
- [ ] 汇报实际 commit/推送结果、完成的功能、验证情况和 HPC 下一步。

---

## 17. 必要验证：集中检查会改变算法含义的地方

不要求 TDD、覆盖率目标、全仓库回归矩阵、上游测试套件或 smoke-test 阶段。代码写好后，仅对几个关键合同做小而明确的验证。

### 17.1 少量自动化测试

可以集中在下面四个文件，也可按实际代码合并。测试只用小型样例/很薄的替身，不创建模拟 benchmark 平台。

| 建议位置 | 需要证明的行为 |
|---|---|
| `tests/test_controller.py` | Student proposal 被替换后不提交、不执行；Teacher Act 跳过 Student 生成；Student final 可在 Review 后变成继续工具操作 |
| `tests/test_skills.py` | 唯一精确 edit、整组失败不发布、修正从旧版重做；新版 Evolution Skill 会被后续读取 |
| `tests/test_dataset.py` | 实际输入 + accepted target；历史 loss=0、当前=1；私有判断和拒绝 proposal 排除；历史 CoT 处理不误删当前目标 |
| `tests/test_learning.py` | Evolution 期间新到经验留下；计数按完成 Reflection；尾批和 SFT 后都调用同一 Evolution，失败不会自动无限续发 |

这些是语义验证，不是性能 gate。不要为了每个字段写 getter/setter 测试，也不要把源码实现逐行复制进测试当期望答案。

tokenizer/template 的小样例检查可在 CPU 上进行，不需要加载模型权重。相关轻量依赖可用时，用一条包含历史 assistant、tool result 和当前 target 的样例核对模板与原生 slime mask 的位置关系；无法轻量完成的部分列入 HPC 运行说明即可。不要为此在本地安装完整训练栈、调用模型或扩大检查范围。

### 17.2 普通工程检查

- 使用本地 CPU 开发依赖安装/导入当前项目，并检查主要 CLI 帮助能显示；GPU 后端保持按需导入。
- 运行前述已有关键测试，不在发现问题前扩大范围。
- 阅读一份导出的 JSONL 和一次 Skill 修改产物，确认结构与本文一致。
- 代码、配置、脚本和 README 的字段/路径能相互对应。

本地交付固定到完整代码、上述少量 CPU 检查和 GitHub 推送为止。真实模型服务、rollout、SFT、benchmark 和 Major Results 由用户之后在 HPC 上运行；文档列出运行命令和需填写的 HPC 参数即可。本地 Codex 不尝试连接 HPC，也不把缺少 GPU 或模型凭据当作代码任务未完成的理由。

### 17.3 发现问题后的处理

修复具体问题，再运行受影响的必要检查。已经充分证明的简单部分不反复检查。不要为了“更稳”增加新的探针、长时间轮询、哈希认证、自动恢复体系或性能门禁。

---

## 18. 最终 Git 提交与推送

这部分已经获得用户授权，正常情况下直接完成。

### 18.1 提交范围

提交代码、配置示例、最小协议 Prompt/Seed、脚本、测试与文档。`references/`、运行数据、模型权重、真实私有配置和凭据不提交。

在暂存前看一次：

```bash
git status --short
git diff --stat
```

确认 `.gitignore` 生效后，暂存本次完成的项目文件。对于用户原有且与本任务无关的改动，不擅自纳入。

```bash
git diff --cached --stat
git commit -m "Implement initial RSIforTeaching research pipeline"
git push -u origin main
```

上面提交命令之前需要执行实际的 `git add`。按照本次工作文件范围选择路径即可；不要无视暂存内容直接提交。

开发中可以按自然功能边界做少量提交，仍只在 `main`。不要求每写一个文件就提交，也不需要建立额外分支。

### 18.2 若远程已有新提交

普通 `fetch` 后把本地工作接到最新 `origin/main`，处理真实冲突，再正常推送。不要 force push，不用删除远程历史解决同步。

认证或权限阻止推送时，保留已完成的本地代码/提交，准确汇报阻塞项与用户需要完成的动作；不要把推送失败写成已上传。

### 18.3 最终汇报

汇报包含：

1. 已实现的主要路径与入口。
2. 和本文相比实际采用了哪些合理的小调整。
3. 实际运行的验证及结果。
4. 哪些路径已完成代码和 CPU 检查，以及后续由用户在 HPC 运行的对应命令。
5. Git 分支、提交与推送是否成功。
6. 用户在 HPC 需要填写哪些具体路径/资源参数，以及应运行哪个入口。

不输出虚构训练曲线或 benchmark 分数。不要把“代码接通”“本地验证通过”“HPC 真实训练完成”写成同一件事。

---

## 19. 完成标准

这份执行任务完成时，应具备：

- 一个可安装的 `rsiforteaching` 包及实际可用的 CLI。
- 一个服务两类 benchmark 的共享 Student Harness 与唯一任务循环。
- 实际的 Pre/Post 交互接口和 Student Act / Teacher Act / Revise。
- 每条真实教学轨迹的 Reflection、统一 Memory、批次 Evolution。
- SFT 后的学习反馈 Reflection 与同一个 Evolution。
- 真实可应用的 write/edit/delete Skill 更新、连续版本和 Direct Adoption。
- 成功轨迹的 Step-wise SFT 导出，历史/当前 loss 语义正确。
- 外部 slime SFT 调用、实际 HF 产物引用与 Student 服务切换路径。
- Student-only 独立评估、四组方法配置和普通结果汇总。
- 最小可运行的 Prompt/Seed、源码参考记录、使用说明和 HPC 运行入口。
- 少量关键语义验证，以及如实记录的环境待验证项。
- 代码提交并推送到用户指定仓库的 `main`，或明确报告实际认证阻塞。

**完成标准是这些路径有真实实现且彼此接通。** 不是目录里文件很多，也不是每个函数都有一个永远成功的替身。

---

## 附录 A：建议写入项目 `AGENTS.md` 的简明约束

可据本文整理成以下内容，保持短小，不重复整份方案：

```markdown
# RSIforTeaching 开发约定

- 先阅读 RSIforTeaching_Codex_Implementation_Plan.md，再进行实现。
- 本项目只在 main 开发；不主动创建分支、worktree 或 PR。
- 用户已授权完成实现后提交并推送指定 origin/main。
- 上游阅读材料放 references/，不进入本项目 Git 追踪。
- 调用第三方接口前阅读实际版本源码；保留必要来源和许可说明。
- 保持唯一 Rollout Loop，generate 不提交历史也不执行工具。
- Pre/Post 接口完整保留；不增加未经讨论的跳过启发式。
- Teacher 私有判断与 Student 任务响应分开；只执行最终 accepted response。
- 两个学习时机使用同一 Memory 和同一 Evolution。
- Skill 使用 write/edit/delete、精确唯一 edit、普通连续版本、Direct Adoption。
- 不引入性能 gate、探针、smoke-test 框架、哈希指纹或过量测试。
- Prompt/Seed 先完成最小协议，研究内容后续打磨。
- 保持核心依赖轻量，slime 通过外部训练入口调用。
- 本地确定没有 GPU，Codex 确定不能连接 HPC；本地完成全部代码和少量 CPU 检查，GitHub 同步后由用户在 HPC 运行。
- 如实区分代码实现、本地验证和真实 GPU/benchmark 运行。
```

## 附录 B：用户可以直接发给本地 Codex 的启动指令

> 请先完整阅读当前目录中的 `RSIforTeaching_Codex_Implementation_Plan.md`，然后按第 16 节的顺序完成实现。当前目录就是 RSIforTeaching 项目根目录。本地没有 GPU，而且你无法连接 HPC，这是既定前提。请在本地完成全部功能代码、最小可用 Prompt/Seed、配置、脚本和文档，做少量 CPU 上的代码与数据合同检查；实际模型服务、rollout、SFT 和 benchmark 由我之后在 HPC 上运行。按文档初始化或接续 Git，连接 `https://github.com/ccckkk567/RSIforTeaching.git`，全程只用 main；参考仓库放在不追踪的 references/。先读相关上游源码，再实现调用，完成后直接提交并推送 main。不要因本地没有 GPU 而留下占位实现，不要尝试连接 HPC，不要引入额外分支、worktree、过度测试、smoke-test、探针或哈希体系。



