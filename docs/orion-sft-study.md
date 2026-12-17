# AppWorld 4B 离线 SFT 选型

只读 v1.2 的 json_schema Expert 和旧 Official Dev。所有新点只评同一份 Official Dev 的 57 题。入口不采集示范、不加载教师密钥，不运行 Feedback 或 Test。旧 E1 若已清理就留空。旧 E2 已有完整成绩时即使权重不存在也可复算。

## Orion

沿用 [站点环境](orion-v1.2.md) 的 runtime.sh、AppWorld local、控制环境和训练启动器。先看项目剩余配额。每份 4B HF 加 Megatron 按约 63 GB 估算。A2 每点最多两份，B1 切段时最多两份。全并行的保守峰值约为 R6 的 630 GB 或 R9 的 882 GB，另留临时文件和失败重试空间。A_PARALLEL=3 时最多约 504 GB，实际取决于调度及残留文件。

```bash
export WORK=/scratch/prjsnnn0000269/Students/shuming/cjk
export REPO="$WORK/code/RSIforTeaching"
cd "$REPO"
git pull --ff-only origin main
df -h "$WORK"
quota -s
bash scripts/orion/sft_study.sh run
squeue -u "$USER"
cat "$WORK/logs/rsi-sft-study/jobs.tsv"
```

run 只提交一次。按连续 collection.json 选择候选点，准备作业再核验 72 题、索引、来源和训练行。若 D3 不完整，只运行至 R6。旧补评与准备并行。A 数组和 B1 仅依赖准备成功。每三个数组下标依次为同一点的 A1、A2、A3。可用 `LAST_ROUND=6 A_PARALLEL=3 bash scripts/orion/sft_study.sh run` 替代默认提交。默认 CPU ioqueue，GPU 单卡 testqueue,h200p。CPU_TIME、GPU_TIME 可覆盖时限，GPU 还可分别指定 LEGACY_TIME、A_TIME、B_TIME，默认 3h、2h、5h。CPU 准备和汇总默认 30min、15min。

```bash
# 仅在需要时单独补评或重投
bash scripts/orion/sft_study.sh legacy
bash scripts/orion/sft_study.sh retry A2 6
bash scripts/orion/sft_study.sh retry B1

# 汇总也是 Slurm 作业，可在有部分结果时执行
bash scripts/orion/sft_study.sh collect
STUDY="$WORK/outputs/rsi-sft-study/appworld/qwen3.5-4B/seed-42"
# 等汇总完成
cat "$STUDY/results/report.md"
```

## 训练和重试

- A1、A2、A3 从相同 R0 重训最新成功池。分别为 batch 16 一轮、16 两轮、8 一轮。LR 5e-6，10% warmup 后 cosine 到 1e-6。A2 的 E1 保留至 E2 评完。
- B1 每小轮按 42+k−1 打乱 fresh 并截到 16 的倍数。整条流关闭全局洗牌，前三次更新 warmup 后恒定 5e-6。每段先训练再评测。续段从 Megatron 恢复 Adam、调度和游标。日志的 first_lr 和 last_lr 记录更新前学习率。核对第二段起点与上一段末点，不应重新 warmup。
- 只要评测未完整通过校验就保留该点的模型文件。中断后同一命令复用已完成的阶段和逐题结果。若存在未写完整的 HF 或 Megatron 边界，先检查对应日志和部分文件，脚本拒绝覆盖。日志目录在各 train、eval 根的 logs/attempts。
- 校验 57 题原始记录、权重和分数后自动删除该点 A 的 HF 与 Megatron，含 A2 两个 epoch。B1 在 R3/R6 仅保留最新一套用于续段，R9 评完删除全部新权重。D3 后到时再次 run，原输入前缀、既有成绩和 B1 进度保持不变。续训状态不匹配时停止，不回退到 HF 重训。保留数据、配置、日志、消费、checkpoint 描述、清理记录及评测。历史路径永不作为删除目标。
- 结果在 results/summary.csv、tasks.csv、report.md。summary 中 actual_updates 是 A 当前模型或 B 当前段更新数，cumulative_updates 是该模型累计更新数，compute_updates_through_point 是该组至今总成本。legacy 的 planned 和 cumulative_updates 按旧累计曲线，actual_updates 按该历史轮截至相应 epoch。NLL 按监督 token 加权，缺失值留空。共同末点优先看 TGC，同题得失、SGC、报错等辅助解释。一两题差异证据弱。A 数据池有重合，A3 与旧 E1 存在调度差异。本次只选训练协议。

## 本地归档核对

在已安装项目的 Python 3.12 环境中，OLD 指向解出的 v1.2 根，包含 _expert/appworld/json_schema/seed-42 与 main/appworld/qwen3.5-4B/expert_sft/seed-42。只核对计数，不需要 tokenizer。此输出独立于 Orion，不能直接用于训练。

```bash
python scripts/orion/sft_study.py prepare --archive --offline-counts --old "$OLD" --study runs/appworld-check
python scripts/orion/sft_study.py collect --archive --offline-counts --old "$OLD" --study runs/appworld-check
```
