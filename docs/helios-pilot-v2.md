# Helios V2 Pilot

两个模型均从原始 HF 权重、新版 seed Skills 和空 Memory 开始。Dev0 和 Dev1 使用同一组 SWE-Gym 32 题。教学使用 SWE-Gym 64 题。仅运行 Ours，成功轨迹导出后进行一轮全参数 BF16 SFT，随后执行 Dev1、反馈和演化，进入 done。本轮不运行 Test。输出路径中的 swebench-verified 是继承的目录名。

## 本地打包和上传

从项目 main 上已审阅的提交打包，只包含跟踪的代码、配置和 harness。以下命令由操作者在 PowerShell 执行。

~~~powershell
Set-Location C:\Users\19096\Desktop\RSIforTraining
git show --stat HEAD
$pkg = "$HOME\Downloads\rsi-pilot-v2-20261205.tar.gz"
git archive --format=tar.gz -o $pkg HEAD -- .archive-revision src scripts configs harnesses
if ($LASTEXITCODE -ne 0) { throw "git archive failed" }
scp $pkg helios-login02:/net/scratch/hscra/plgrid/plgrunqilin/fat01/
~~~

## 登录 Helios 后部署和提交

以下代码只执行一次。它在 SCRATCH 上解包到新目录，通过符号链接复用已部署的任务，不切换原 checkout 或修改 CPU 环境。作业通过 PYTHONPATH 导入本次发布的代码。

~~~bash
(
  set -euo pipefail
  data=/net/scratch/hscra/plgrid/plgrunqilin/fat01
  old=/net/home/plgrid/plgrunqilin/fat01/code/RSIforTeaching
  release="$data/code/rsi-pilot-v2-20261205"
  test -d "$old/benchmark_data/tasks/swegym"
  mkdir -p "$data/code"
  mkdir "$release"
  tar -xzf "$data/rsi-pilot-v2-20261205.tar.gz" -C "$release"
  ln -s "$(realpath -e "$old/benchmark_data")" "$release/benchmark_data"
  cd "$release"
  bash scripts/helios/submit-pilot-v2.sh
)
~~~

每个模型有 4 个五小时分配，模型间没有依赖。每段沿用异构作业，CPU 为 normal、16 核、96 GiB，GPU 为 lip、1 张 GH200、8 核、128 GiB。后段对本模型的前段使用 afterany。前段 TIMEOUT 时从已落盘状态继续，未完成的 trial 可能重做。遇到真正的失败或取消，后段会报告原因并退出。到达 done 后，剩余段获得分配即退出。每模型至多 20 个分配小时，不能保证 4 段足以完成。若训练中断，同轮 tracker 和数据游标决定能否恢复。遇到损坏或不完整的产物，保留现场检查。

## 查看此次作业

每次成功提交后记录模型、段号、leader JobID 和前驱。如果只提交了一部分，以 jobs.tsv 为准，不要整批重复提交。

~~~bash
data=/net/scratch/hscra/plgrid/plgrunqilin/fat01
tag=pilot-v2-swegym-64-32-r1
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

Teacher 在 Pre/Post 介入时只提供思路和可选正文前缀。Student 使用当前权重对应的模板，在同一条 assistant 消息中续写正文和工具调用。成功教学轨迹中每个 accepted step 产生一个 SFT 样本，整条当前响应含工具都受监督，历史 assistant 不计算 loss。被拒提案、Teacher 私有判断和 Dev 轨迹不进训练。teacher_act/revise 表示思路干预；续写调用和 token 单独可查，总成本中只计一次。

每 16 条教学反思和尾批可触发演化，影响其后的教学。所有活跃 Skills 合计上限 20,000 字符。超额只纠正一次，仍超额则保留旧版并记录 no-op。Dev1 后的反思仅能影响后续实验。

完成后看 evaluations/dev/feedback_001.json 的 Dev0/Dev1 通过数、保留、新增、丢失和持续失败题数，以及生成超限、重复和真实工具反馈。结合成功教学题数、干预和续写成本、SFT 样本和实际更新数、最终 checkpoint、Skills 字符数及采用/no-op 记录判断。基础设施失败单列。Test 未运行。每题对应 3.125 个百分点，单轮只能描述这组修改的联合结果。
