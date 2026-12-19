# AppWorld v2 · Batch 1

在 Gadi 上复用外部 Expert 示范前，按 [Gadi 操作与排错](gadi.md) 校验迁移数据。下文默认流程使用共享 R0，Gadi 上明确跳过 R0 的 Expert 作业另见该文。

入口为 [appworld-v2.yaml](../configs/experiments/appworld-v2.yaml)。本批使用 AppWorld 0.1.3.post1、seed 42、Qwen3.5-0.8B 和 Qwen3.5-4B。每个尺寸一个 Base 和三条独立训练线。主比较为 Ours − Static，另外报告 Static − Expert、Ours − Expert。单个种子不能支持跨种子稳定性或各组件的因果结论。

## 新批次与数据

默认输出根相对入口 YAML 解析为仓库的 `outputs/rsiforteaching`，已忽略。部署时通过 `--local` 指定独立绝对输出根、两尺寸的 `model_paths`、推理解释器与 TP、训练解释器、Slime 路径及单卡资源。所有命令使用同一个输出根。禁止与历史批次混用，共享 Expert 的目录不带 name。沿用 AppWorld 容器所需的 WORK、IMAGE、APPWORLD_ROOT 及教师凭据环境变量，密钥不写进 YAML。

以下是已部署环境中的项目命令示例。实际计算按集群规定在作业中执行。查询身份无需挂载数据。

```bash
cfg=configs/experiments/appworld-v2.yaml
root=outputs/rsiforteaching
rsiforteaching path --config "$cfg" --student qwen3.5-0.8B --method ours --seed 42
rsiforteaching path --config "$cfg" --student qwen3.5-4B --method base --seed 42
rsiforteaching expert-path --config "$cfg" --method expert_sft --student qwen3.5-4B --expert-format json_schema --seed 42
```

在 AppWorld worker 的 Python 环境运行 `python scripts/appworld/prepare.py --v2`。只从官方 train 的 required_apps 和 difficulty 做场景分层，生成 splits/v2/{train.txt,feedback.txt,schedule.json}。已有不同内容保留并报错。教学 24 个场景，反馈 6 个场景。三组各含每个教学场景的一个变体，按计划顺序重复三个周期。每条线各轮的 24 个正式位置包含成功和失败。官方 Dev 和 Test Normal 保持原顺序。

## 依赖与恢复

每个尺寸分别做 Base R0，独立共享源用 4B 参考模板重新采集九轮。S 和 R 只需要本尺寸 Base 的 F、Dev。E 还需当前轮的 Expert。每轮示范物理来源只有一份，两个 E 分开导出。不同线的进度和成绩互不设门槛。

```bash
local_cfg=configs/local/appworld-v2.yaml
args=(--config "$cfg" --local "$local_cfg" --seed 42)
student=qwen3.5-4B
base=$(rsiforteaching path "${args[@]}" --student "$student" --method base)
expert=$(rsiforteaching expert-path "${args[@]}" --student qwen3.5-4B --method expert_sft --expert-format json_schema)
rsiforteaching run "${args[@]}" --student "$student" --method base --resume-if-exists
# 共享采集只做一套，k 取 1 到 9
k=1
rsiforteaching collect-expert "${args[@]}" --student qwen3.5-4B --expert-format json_schema --round "$k"
# 各线独立作业示例。去掉 through-round 可连续运行到终轮
rsiforteaching run "${args[@]}" --student "$student" --method expert_sft --shared-r0 "$base" --expert-root "$expert" --resume-if-exists --through-round "$k"
rsiforteaching run "${args[@]}" --student "$student" --method static_teaching --shared-r0 "$base" --resume-if-exists --through-round "$k"
rsiforteaching run "${args[@]}" --student "$student" --method ours --shared-r0 "$base" --resume-if-exists --through-round "$k"
```

另一尺寸替换 student 后重新查询 Base。前三条路径命令如果有本地覆盖也需要同一 `--local`。首份 config.yaml 固定实验，logs/attempts 下按尝试保存实际配置和调用。教学、评测、反思三项并发可变，采样不保证逐 token 相同。续跑需原目录与来源参数，保留已完成任务、卡片、反思和决定。

## 一轮发生什么

- Expert 独立示范。Static 和 Ours 在学生生成后只做一次 Post，接受或完整替换。教师的私有判断、被拒草稿和 Skill 不进入学生历史与监督。Static 始终使用 v000，Ours 以 v008 教 R9，轮末发布 v009。
- B1 只用该轮成功轨迹中的已执行步。每批 16 步，尾部丢弃，洗牌一次。前三次有效更新 warmup，然后恒定 5e-6。监督当前说明与动作，历史 assistant 不计损失。没有完整批就沿用原学生。全批跳过更新也推进消费游标。两者均沿用原始 F，无新增学习信号。
- F 每轮 18 题，独立 Dev 只在 R0/3/6/9 各 57 题，Test 只取 Base R0 和训练线 R9 各 168 题。只有 R 使用 F。随教学和独立配对分别建卡与反思，统一演化读取两路摘要与证据。跳训只做教学侧和演化。Teaching、Reflection、Evolution 正文上限分别为 4000、2000、2000 字符。no_op 也发布完整快照。
- checkpoints/stream 保存 HF、Megatron 和消费日志。追踪文件与数据游标均用 end−1。先确认新的训练状态、HF 和轮级摘要，再按已发布的旧边界回收旧迭代和相应 cursor。跳训不清理。全部历史 HF 可复评或作为新起点。已清理的历史 Adam 状态无法精确恢复。终点冲突或 HF 不完整时保留现场，先核查导出，再恢复。不能用 HF 代替完整续训状态。

## 校验、恢复与清理

逐题诊断、两路群体反思和统一演化各自最多做一次输出修正。修正请求带校验提示，不带被拒的原文。校验覆盖可识别信息、步骤锚点、引用和槽位关系。允许提及通用文档与主管接口名称，具体调用代码仍受限。服务故障、拒答、上下文或生成触顶不会触发这类修正。额外调用和失败计入当前 Attempt 的 teacher_calls.jsonl 和 costs.csv。

同一项两次校验失败会留下 `reflections/round_NNN/invalid_*.json`，其他有效卡片可继续落盘。用原命令加 `--resume-if-exists` 恢复，已完成的卡片和群体反思直接复用。历史校验记录保留，判断是否已补齐时以正式产物为准。

两路反思只能引用自身的 allowed_refs。嵌套指标可用完整点分路径。卡片以 T01、F01 等引用，附带步号时须与卡内锚点匹配。演化按 open_change_ids 逐项复盘，inconclusive 和 continue_monitoring 保持开放，supported 或 refuted 关闭。

检查作业输出中的 `B1 retention` 行。skip、keep 和 stop 会给出原因，retired 列出回收的迭代和游标。未确认保存完整时保留旧状态，留意存储余量。

## 查询和追溯

```bash
# root 取实际输出根。显式指定 --out
run="$root/main/appworld/qwen3.5-4B/ours/seed-42"
rsiforteaching summarize --run-dir "$run"
rsiforteaching collect --root "$root" --out "$root/results"
```

| ROOT/results 下的产物 | 口径 |
|---|---|
| runs.csv | 每个已存在 Run 的进度、来源、实际与计划评测点 |
| rounds.csv | Base R0 或训练线 R0–9，含未启动计划、训练量、教学行为与版本 |
| evaluations.csv | 每个正式逻辑点，独立分析以 standalone 与 eval_id 单列。behavior、paired 等嵌套指标用 JSON |
| costs.csv | 按实际调用位置、轮、阶段、模型配置统计，Expert 物理来源去重。缺失用量留空，缓存属于输入 |
| summary.json | 完整 Run 的最终 Test、按尺寸配对的任务与场景四格数和百分点差、逻辑与实际题次及更新量 |

查询 4B Ours R6 时用相对根的 run_id、kind=workflow、source_round=6、split=official_dev。沿 metrics_path 查逻辑分数，沿 origin_metrics_path 和 tasks[].result 查真实轨迹。Test 仅展示聚合。dev 的复用点没有新差值。独立 Dev 用 from_round 标明上个实际里程碑。

从 checkpoints/round_006/checkpoint.json 查 HF、attempt_id 和 [start,end)，再查 checkpoints/stream/consumption.jsonl、datasets/round_006/selection.json 和 train.jsonl。按 rollout_id、step_index 回连轨迹与独立私有日志。exposure.json 的逐题 token 为模板计数，批级实际 token 取训练钩子。教师快照为 v005 → v006，诊断、反思与历史分别在 reflections/round_006、evolution/evolution_006.json、memory/evolution_history.jsonl。共享 Expert 的原件在 ROOT/_expert/appworld/json_schema/seed-42/round_006。

轻量检查可使用 `python -m unittest tests.test_appworld_v2`，覆盖合成排班、共享与复用、教师权限、假回复、B1 边界和汇总。真实分层、Azure Schema、GPU 训练、保存与恢复需在正式环境另行确认。
