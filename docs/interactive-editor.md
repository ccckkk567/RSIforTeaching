# V11 独立段交互式改写

入口为 `python -m rsiforteaching.workflows.subgoal_rewrite --interactive-editor`。省略开关时沿用 V09。该开关与 `--baseline`、`--plan-cache` 互斥。

每段独立重置环境，重放该段之前的原教师动作。每步由同一个 Editor 读取当前段完整参考、已缓存的三路 Replay、真实前缀、已有新动作与简短编辑记录，再给出一个决策。学生预测不执行。流程不读取 V09 的计划或新动作，也不启动学生服务。

V11 对照 Blind、Forward 与 Backward，判断学生独立完成任务时的能力和困难。Editor 可以复用原步骤，也可以调整理由、动作或更早的信息获取方式。复现 V10 请使用 [提交 58bc37b 的代码与说明](https://github.com/ccckkk567/RSIforTeaching/blob/58bc37b35b1014fb2573315fb52d39dc18e1f9f5/docs/interactive-editor.md)。

## 下轮运行（仅 AppWorld）

本轮仅离线核对，未运行 AppWorld 或 ALFWorld。下轮计划使用 AppWorld 33 条轨迹的 75 段，复用 Qwen3.5-4B 的三路 Replay。首次运行不传 `--completed`。

在已配置的 HPC 计算作业中从项目根目录运行。沿用 V10 的 Python 环境、Tinker 凭据注入与各环境启动设置。显式指定 defaults.yaml，仅替换 teacher 配置，使用 Tinker 的 `moonshotai/Kimi-K3.1-Pro:peft:262144`。如需站点覆盖，给对应命令加 `--local` 并确认教师与采样参数未变。

- `REPLAY_ROOT` 指向原始 Student Replay 导出根目录。每个环境下应有同名配对的 `trajectories/`、`annotations/`、`replay/` 文件。请使用原始输入，避免使用脱敏后的分析包。
- `V11_OUT` 指向输入之外的新目录。每个环境单独写出结果，禁止覆盖非空输出目录。
- AppWorld 沿用 `APPWORLD_ROOT`、`IMAGE` 和 `WORK/envs/appworld`。ALFWorld 沿用 `ALFWORLD_DATA` 和 `WORK/data/rsiforteaching/v1.2/alfworld/train.txt`，按原游戏完整路径定位。

```bash
python -m rsiforteaching.workflows.subgoal_rewrite \
  --interactive-editor \
  --config configs/experiments/appworld-formal.yaml \
  --teacher-config configs/experiments/defaults.yaml \
  --input-dir "${REPLAY_ROOT:?}/appworld" \
  --out-dir "${V11_OUT:?}/appworld" \
  --expected 75
```

## ALFWorld 跨环境用法（仅供参考）

```bash
python -m rsiforteaching.workflows.subgoal_rewrite \
  --interactive-editor \
  --config configs/experiments/alfworld-formal.yaml \
  --teacher-config configs/experiments/defaults.yaml \
  --input-dir "${REPLAY_ROOT:?}/alfworld" \
  --out-dir "${V11_OUT:?}/alfworld" --expected 16
```

## 查看与续跑

每段结束后写入 `<out-dir>/<stem>/segment_NNN.json`。单段选择可用 `--stem NAME --segment-id 2 --expected 1`。段号和原 Turn 均从 1 起，边界含两端。

续跑时保留原配置、输入和筛选条件。把 `--out-dir` 换成新目录，追加 `--completed "$PREVIOUS_V11_OUT/appworld"` 或对应的 ALFWorld 目录。可重复指定多个同版目录。`--expected` 始终核对筛选后、扣除前的清单。仅接受 `protocol_version="11"` 且环境、任务、rollout、段号和原边界匹配的结果，V10 记录不会跳过 V11 样本。已报告局部完成、已评测终局（含失败）、步数耗尽或前缀已终止的记录均跳过。缺件、损坏、`error` 和 `prefix_error` 只在显式续跑时补做。无待跑项时不打开教师会话。

- `source` 给出身份、闭区间、目标和原 outcome。`live_prefix` 保存重置与原动作的本次返回。`rewritten.turns` 只计真实返回的新动作，含执行错误。前缀消耗步数预算。
- `private.history` 仅保存已接纳决策的编辑说明和种类。待执行提案、规范化前的动作和 `run.calls` 中的失败正文均为私有材料，不应进入公开示范。每个逻辑决策最多一次执行前纠正。按 `decision_index` 和 `format_retry` 关联两次请求。
- 每段首步和末段全程只允许 `act`。非末段在本段至少执行一个动作后才可用 `finish`，并须给出完成依据、留空动作。即使无需修改，也要逐步输出完整的原理由和动作，等待环境真实返回后再决策。旧版直接保留原段的零步记录会在显式 `--completed` 续跑时补做。
- `summary.json` 按环境记录筛选总数、待跑数、跳过数和本次新增数。状态、步数、调用、纠正和已有用量只统计本次新增记录。调用时间按请求累加，并发时可能重叠。长度变化只比较 `segment_finished` 和 `task_terminal`，末段成功率只以有布尔评测的末段为分母。
- `segment_finished` 是 Editor 自报局部完成，不能排除执行动作时已越界。`early_terminal` 单列非末段触发的全局终止，不计入正式末段。完整参考和 outcome 可能泄露未来信息，需按本次实际观察人工复核。独立段结果不能证明串联成功或训练后学习收益。
