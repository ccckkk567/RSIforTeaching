# V1 固定清单

| 领域 | train | dev | test |
|---|---:|---:|---:|
| SWE | 256 | 64 | 500 |
| Terminal 普通工程任务 | 256 | 64 | 73 |

每行是相对于该清单的 Harbor 任务目录，按名称排序。两个 Student 尺寸和四种方法共享同一领域的文件。准备任务时读取已提交的清单。复现抽样时运行 `python scripts/setup/prepare_v1_data.py select --benchmark all`。

SWE 使用固定 SWE-Gym Full 的 2,438 条记录。排除上游标明缺镜像的 38 个 ID 后，按 repo 的候选数分摊 320 个名额，再从各 repo 的名额分摊 64 个 dev 名额。配额取比例下界，剩余名额优先分给余数较大的 repo，平局按 repo 名排序。使用独立的 Python RNG（seed 42）打乱排序后的各组，先分 dev，再分 train。test 使用 Verified 快照的全部目录。

HF 元数据用于复现上述选题。现有 train/dev 清单的执行和校验文件来自 harbor-datasets 固定发布版的 `datasets/swegym`，提交为 `f06d53469810913be9689c35580101fe8f4ae57d`。

Terminal train/dev 使用固定 Endless Terminals 1K 发布版。仅取 975 个 `strict_isolated` 候选，按 task ID 排序，并按发布的 `instruction.md` 哈希保留每组完全相同指令中排在最前的任务。用 Python seed 42 打乱一次，按顺序审阅公开题面和必要的环境元数据，跳过 [排除清单](terminalbench/endless-excluded.txt) 记录的任务。审阅到第 340 个候选获得 320 个任务，前 256 个用于 train，后 64 个用于 dev。筛选仅覆盖完全相同的指令及人工发现的重复或重叠；未读取解法、verifier 答案或历史轨迹。

协议名为 `rsi-v1-endless`。测试沿用固定 Terminal-Bench 2.1 的 73 个普通工程任务，分母仍为 73。

固定 revision 和排除项在 [SWE 配置](../../benchmarks/swebench.yaml) 与 [Terminal 配置](../../benchmarks/terminalbench.yaml) 中。
