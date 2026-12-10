# Helios V2 Pilot

两个模型均从原始 HF 权重、新版 seed Skills 和空 Memory 开始。Dev0 和 Dev1 使用同一组 SWE-Gym 32 题。教学使用 SWE-Gym 64 题。仅运行 Ours，成功轨迹导出后进行一轮全参数 BF16 SFT，随后执行 Dev1、反馈和演化，进入 done。本轮不运行 Test。输出路径中的 swebench-verified 是继承的目录名。

## 通过 GitHub 同步代码

本地在 main 开发，适用的改动同步到 GitHub 上的 hpc/helios，并保留该分支的部署配置和运行脚本。Helios 的现有 checkout 从 origin/hpc/helios 快进更新。模型、环境和实验输出沿用 SCRATCH。后续更新代码时继续使用同样的 GitHub 流程。

## 在 Helios 登录节点拉取并提交

由操作者执行。第一条检查可防止在错误的分支上拉取。拉取要求可以快进，遇到分叉会停止并保留本地提交。请在同一 checkout 没有正在使用其代码的作业时更新。

~~~bash
(
  set -euo pipefail
  cd /net/home/plgrid/plgrunqilin/fat01/code/RSIforTeaching
  test "$(git branch --show-current)" = "hpc/helios" || {
    echo "当前分支不是 hpc/helios，已停止" >&2
    exit 1
  }
  git pull --ff-only origin hpc/helios
  git log -1 --oneline
  bash scripts/helios/submit-pilot-v2.sh
)
~~~

每个模型有 4 个五小时分配，模型间没有依赖。每段沿用异构作业，CPU 为 normal、16 核、96 GiB，GPU 为 lip、1 张 GH200、8 核、128 GiB。后段对本模型的前段使用 afterany。前段 TIMEOUT 时从已落盘状态继续，未完成的 trial 可能重做。遇到真正的失败或取消，后段会报告原因并退出。到达 done 后，剩余段获得分配即退出。每模型至多 20 个分配小时，不能保证 4 段足以完成。若训练中断，同轮 tracker 和数据游标决定能否恢复。遇到损坏或不完整的产物，保留现场检查。

## 查看此次作业

每次成功提交后记录模型、段号、leader JobID 和前驱。如果只提交了一部分，以 jobs.tsv 为准，不要整批重复提交。

~~~bash
data=/net/scratch/hscra/plgrid/plgrunqilin/fat01
tag=pilot-v2-swegym-64-32-r1-ctx1
jobs="$data/logs/helios/$tag/jobs.tsv"
cat "$jobs"
sacct -X -j "$(cut -f3 "$jobs" | paste -sd,)" --format=JobID,State,Elapsed,Timelimit
for model in 0.8B 4B; do
  run="$data/outputs/helios/$tag/swebench-verified/qwen3.5-$model/ours"
  if [[ -f "$run/state.json" ]]; then echo "$model"; cat "$run/state.json"; fi
done
~~~

## 实验条件和结果口径

每个新 trial 在 Agent 接手前清理可写 /testbed 中的其他 Git 引用、reflog 和不可达对象，保留 base 和祖先。准备失败记为基础设施错误。Harbor 后端与宿主共享网络。操作者接受仅清理 Git、任务容器外网未验证的条件，不能宣称已隔绝外部答案。

Teacher 介入时提供完整 reasoning、content 和适用的工具调用，只执行最终接受的响应。成功轨迹监督当前完整响应；私有判断、被拒草稿和历史 assistant 不作监督目标。

每 16 条教学反思和尾批可触发演化，影响其后的教学。所有活跃 Skills 合计上限 20,000 字符。超额只纠正一次，仍超额则保留旧版并记录 no-op。Dev1 后的反思仅能影响后续实验。

完成后看 evaluations/dev/feedback_001.json 的 Dev0/Dev1 通过数、保留、新增、丢失和持续失败题数，以及生成超限、重复和真实工具反馈。结合成功教学题数、师生调用成本、SFT 样本和实际更新数、最终 checkpoint、Skills 字符数及采用/no-op 记录判断。基础设施失败单列。Test 未运行。每题对应 3.125 个百分点，单轮只能描述这组修改的联合结果。

## Batch 8 新实验

执行 `bash scripts/helios/submit-pilot-v2.sh --batch8` 使用 batch8 配置，输出和作业登记位于 `pilot-v2-swegym-64-32-r1-b8-ctx1`。第一段从新的 Dev0 开始，后续三段按前驱状态续跑。历史工具 prepare-batch8.py 曾用于导入旧 batch16 进度，新入口不会调用它。
