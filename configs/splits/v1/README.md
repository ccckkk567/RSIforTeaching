# V1 固定清单

| 领域 | train | dev | test |
|---|---:|---:|---:|
| SWE | 256 | 64 | 500 |
| Terminal 普通工程任务 | 256 | 64 | 73 |

每行是相对于该清单的 Harbor 任务目录，按名称排序。两个 Student 尺寸和四种方法共享同一领域的文件。准备任务时读取已提交的清单。复现抽样时运行 `python scripts/setup/prepare_v1_data.py select --benchmark all`。

SWE 使用固定 SWE-Gym Full 的 2,438 条记录。排除上游标明缺镜像的 38 个 ID 后，按 repo 的候选数分摊 320 个名额，再从各 repo 的名额分摊 64 个 dev 名额。配额取比例下界，剩余名额优先分给余数较大的 repo，平局按 repo 名排序。使用独立的 Python RNG（seed 42）打乱排序后的各组，先分 dev，再分 train。test 使用 Verified 快照的全部目录。

Terminal 使用固定 TermiGen 快照。仅删去目录名末尾的 `_easy`、`_medium`、`_hard` 得到 family，以第一个下划线前的主题匹配配置中的工程主题。357 个候选 family 排序后用独立的 seed 42 打乱，取前 320 个，再从各 family 排序后的 variants 中抽一题。前 256 个用于 train，后 64 个用于 dev。测试集取 Terminal-Bench 2.1 的 73 个普通工程任务。报告中使用 `rsi-v1-engineering` 标识该子集，分母为 73。

固定 revision、排除项和工程主题在 [SWE 配置](../../benchmarks/swebench.yaml) 与 [Terminal 配置](../../benchmarks/terminalbench.yaml) 中。
