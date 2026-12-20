# Gadi 上的 AppWorld 批处理

新作业统一以 `rsi-` 开头，不加实验版本号前缀或后缀。例如 `rsi-c1`、`rsi-o4r3`、`rsi-e08t6`。轮次和模型尺寸保留在作业名中。

本页记录本项目在 Gadi 上验证过的操作和故障。实验协议见 [AppWorld v2](appworld-v2.md)，Run 管理见 [实验配置](experiments.md)。队列限制以 [NCI 队列与计费表](https://opus.nci.org.au/spaces/Help/pages/236881198/Queue+Limits+and+Charge+Rates) 和当次 PBS 返回为准。

## AppWorld V3

使用 [V3 配置](../configs/experiments/appworld-v3.yaml) 和 [PBS 入口](../scripts/pbs/v3.sh)。官方 Train 的 90 题按 30 题一组轮转 3 次。官方 Dev 的 57 题全部用于反馈，不另做独立 Dev。Base R0 和各训练线 R9 自动评测 Test Normal，最终作业的 walltime 需包含这次评测。

V3 的 Run 位于 `outputs/v3`，共享 Expert 位于 `outputs/_expert/appworld_v3`。首次准备使用 `scripts/appworld/prepare_v3.py --local configs/local/appworld.yaml --apply`。R1–R6 每轮保留 V2 的 24 条记录（包括正常失败），各补采 6 题。R7–R9 各采集 30 题。复用来源见每轮 `reuse.json`，原始 API 用量留在 V2。

Ours 每轮评测 Dev，Expert SFT 和 Static Teaching 只在 R0、R3、R6、R9 评测 Dev。三种方法共享同尺寸的 V3 Base R0。

在 Gadi 登录节点的仓库根目录执行 `bash scripts/pbs/v3_r6.sh submit` 会安装新版 v3.sh，并首次提交两个尺寸的 Ours 和 Expert SFT 至 R6。每个尺寸按 R1–3 和 R4–6 分段，R3 和 R6 各挂一次 Test Normal，推理 seed 42。R3 评测和 R4–6 训练可并行。仅 Expert 依赖对应三轮的 CPU 补采。脚本会提交未完成的 Base 和采集作业，不启动 Static。提交中断后先查 qstat 与 `$WORK/logs/jobs.log`。

加载 `$WORK/scripts/runtime.sh` 后，在仓库根目录用 `bash scripts/pbs/v3.sh check` 查看状态。需要启动新版 Worker 时，在 Persistent Session 中使用 `bash scripts/pbs/v3.sh worker`，全局并发 8、单作业 4。已有 Worker 继续使用原参数，切换前先等待在途请求结束。

PBS 运行 `$WORK/scripts/v3.sh` 时传入 `WORK` 和下表变量。脚本本身不提交作业。

| V3_ACTION | 变量 | 用途 |
|---|---|---|
| collect | ROUND=1 至 9 | CPU 补采指定轮次，两个尺寸共用 |
| run | SIZE、METHOD，训练另传 ROUND | 单卡运行 Base 或从原目录续训至指定轮次。训练依赖同尺寸 Base，Expert 还需相应轮次采集完成 |
| evaluate | SIZE、METHOD、SPLIT、INFERENCE_SEED，可选 ROUND、RESUME_DIR | 独立评测 Base R0 或训练线指定轮次（默认 R9），SPLIT 取 test 或 test_challenge |

SIZE 取 `0.8B` 或 `4B`。METHOD 取 `base`、`expert_sft`、`static_teaching` 或 `ours`。教学与诊断并发 4，评测并发 16。

R9 分作业时，训练用 `V3_ACTION=run,ROUND=9,PAUSE_BEFORE_TEST=1`，在 Dev 和所需的演化完成后停在 test。对应的 Test Normal 用同一 SIZE、METHOD 和 `V3_ACTION=final_test,ROUND=9`，以 afterok 依赖该训练。它只续跑原 Run 的最终测试，结果写入 `evaluations/test/test-round-009`，完成后进入 done，无需再提交独立副本。

### 独立训练 Static R1–R6

在 Gadi 登录节点首次提交 Static 时，依次传入 0.8B、4B 的 Base 作业号。保留现有 Azure Worker，无需另开 tmux。

```bash
bash scripts/pbs/v3_r6.sh static "$BASE08" "$BASE4"
```

Static 和 Ours 可在对应尺寸 Base 成功后并行。若 PBS 历史已确认 Base 正常退出，则直接排队。Static 共享同尺寸 Base R0，从初始学生权重开始独立采集 R1 教学轨迹并训练，教师固定为 v000。

对已提交且仍依赖 Ours 的 Static R1–3，使用以下命令将上游改为已成功完成且仍在 PBS 历史中的对应 Base。每组参数依次为 Static R1–3 和 Base 作业号。仅修改这两份作业的 afterok，执行后用 qstat 核对各下游依赖。

```bash
bash scripts/pbs/v3_r6.sh parallel "$STATIC08_R3:$BASE08" "$STATIC4_R3:$BASE4"
```

Static R3 Test Normal 和 R4–6 都等 Static R1–3 成功，R6 Test Normal 等 Static R4–6 成功。两个尺寸各提交 4 份作业。0.8B 每段训练申请 135 分钟，4B 每段 160 分钟。每份评测申请 40 分钟，推理 seed 42。若已有 Static 作业或非空 Run，先检查原批次，避免重复提交。

### V3 五条中断实验线恢复至 R6

仅适用 0.8B Ours R3 feedback、4B Expert R6 train、4B Ours 和两条 Static R4 train。0.8B Expert 已完成，不参与恢复。在登录节点的仓库根目录运行以下入口。

- `bash scripts/pbs/v3_r6.sh check-resume` 只读列出已发布轮次、Megatron 迭代号、未发布的候选文件和诊断进度。出现 BLOCKED 时先人工确认，勿改 tracker。
- 确认归档完成、配额正常且候选仅为本次失败保存的文件后，`bash scripts/pbs/v3_r6.sh isolate` 将这些文件移至对应 Run 的 `checkpoints/stream/interrupted-RNN`。不删除文件，不释放容量。重新执行检查确认候选数量为零。
- `bash scripts/pbs/v3_r6.sh resume` 提交 6 份训练或反馈和 6 份 Test Normal。0.8B Ours R3 成功后放行 R3 测试和 R4–6 训练。每份 R6 测试等待对应训练成功。续跑保留原目录和原 Azure 请求策略。若中途提交失败，先看 qstat 和 jobs.log，勿整批重提。

## 每次连接前

1. 只使用 NCI 许可的账号和连接方式。每次 SSH、SCP、重连前实测公网出口。检测超时、结果冲突、非 AU 或无法确认 SSH 与检测走同一路径时停止。浏览器能打开网页、代理节点名和上次检测均不能代替本次检查。
2. 以下 PowerShell 示例适用于 IPv4 直连路径一致的情形。若启用了按域名分流或 SSH 专用代理，单独的 HTTPS 检测无法证明 SSH 的出口。不要为排查连接擅自结束进程或改系统路由。
3. SSH 超时后重新检查出口。断线后先查 PBS 再决定是否重提，尤其是已经发出 `qsub` 却没收到返回值时。

```powershell
$trace = curl.exe -4 --noproxy '*' -fsS --max-time 10 https://1.1.1.1/cdn-cgi/trace
if ($LASTEXITCODE -ne 0 -or $trace -notcontains 'loc=AU' -or -not ($trace -match '^ip=\d+\.')) {
    throw '未确认澳大利亚公网出口，停止连接'
}
ssh -4 -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=20 gadi
```

## 工作区和资源

- 登录默认在家目录。执行 `cd /scratch/wd09/sy3812/accept`，再执行 `source scripts/runtime.sh`。核实 `WORK` 指向该目录、`ACCOUNT=ba54`、`STORAGE=scratch/wd09`。不要使用示例里的 `-P wd09`、`gdata/wd0` 或旧项目路径。不要改共享家目录或创建软链接。
- `code/RSIforTeaching` 存放仓库。通过 GitHub 同步 main，核对提交版本。`scripts/` 放实际提交入口，`logs/` 放 PBS 日志和 `jobs.log`，`envs/`、`containers/`、`models/`、`data/`、`outputs/` 分开。scratch 会清理冷文件，重要结果另行备份。凭据不写进文档、仓库、命令行或日志。
- 使用 PBS。联网下载用 `copyq`，离线安装和构建用 `normal`，H200 用 `gpuhopper`。计算和大下载交给作业。单卡优先，本项目单作业最多 4 卡、同时最多 8 卡。按实际阶段估算 walltime。不要套用 Orion 的 Slurm 入口。
- 本次 `copyq` 对 Azure 的无凭据 GET 返回 HTTP 401 和请求 ID，只证明端点可达。`gpuhopper` 上 DNS 成功但 HTTPS 报 `ConnectError`。不能据此认定密钥失效或在线 Teacher 可用。普通 `qsub -q analysis` 被 PBS 以 ARE 专用为由拒绝，增加 CPU、GPU 无法解决。在线 Teacher 方案仍需单独验证。详见[悉尼大学联网说明](https://sydney-informatics-hub.github.io/usyd-gadi-onboarding-guide/notebooks/08_job_script.html#lack-of-internet-access-on-compute-nodes)。

## 按实测耗时估算回填时限

先查本地 `outputs/gadi-walltime.md` 的逐作业记录（不进 Git）。用 PBS 的 `resources_used.walltime` 比较相同尺寸、起始阶段和评测范围的已完成作业。排队和等待依赖的时间单列。以下是 2026-12-19 AppWorld v2、并发 2 的首批参考，未改提交脚本。

| 工作量 | 已观察到的时长 | 申请时考虑 |
|---|---|---|
| normal 4 核采集 24 题 | 约 12 分钟，含冷启动 | 暂留 20 分钟 |
| 单卡 H200 Expert，8 次更新加 18 题反馈 | 0.8B 约 21–23 分钟，4B 约 26 分钟 | 4B 仅有从 train 续跑的样本。更新数和上下文长度变化时重新估算，覆盖 checkpoint 保存 |
| 单卡 H200 Ours R1，含反馈与演化 | 0.8B 用时 42:35，4B 用时 42:05 | R2 暂按 70、65 分钟申请。0.8B 在 Expert R3 的反馈阶段曾耗时约 25 分钟。R3 需另计 Official Dev |

第 3、6、9 轮另有 57 题 Official Dev，第 9 轮还需 168 题 Test。按实际缺少的阶段另计，保留冷启动和长任务余量。时限较短可能增加回填机会，不能据此预测排队时间。

## 迁移 Expert 后，先核对再申请 GPU

上次只改了 `demonstrations/index.jsonl`，对应 `rollouts/<id>/result.json` 的 `directory` 仍指向旧机器。两个模型都能显示 `Shared Expert R1: 20/24 successful`，随后在 `export` 报 `Changed expert result`。[导出器](../src/rsiforteaching/data/dataset.py) 会比较整条记录。只查成功数或文件是否存在会漏掉该问题。

在已加载 `runtime.sh` 的工作区执行以下只读检查。通过项目函数定位共享源，核对轮次、题序、成功集合、每条成功记录及轨迹。此次 R1 两种尺寸共享同一份 24 题数据，其中 20 题成功、135 个执行步骤。其他批次按实际数据核对。

```bash
(
  set -eo pipefail
  cd "$REPO"
  module load "$PYTHON_MODULE"
  PYTHONPATH="$REPO/src" HF_HUB_OFFLINE=1 "$CONTROL/bin/python" -B - <<'PY'
from pathlib import Path
from rsiforteaching.config import load_config
from rsiforteaching.data.expert import expert_data, expert_root
from rsiforteaching.state import read, rows

for size in ("0.8B", "4B"):
    cfg = load_config("configs/experiments/appworld-v2.yaml", "expert_sft",
                      "configs/local/appworld.yaml", student="qwen3.5-" + size, seed=42)
    cfg["training"]["expert_root"] = str(expert_root(cfg))
    info, entries = expert_data(cfg, 1)
    steps = 0
    for entry in entries:
        d = Path(entry["directory"])
        if read(d / "result.json") != entry:
            raise ValueError(f"Changed expert result: {entry['id']}")
        trace = d / "trajectory.jsonl"
        if not trace.is_file():
            raise FileNotFoundError(trace)
        steps += sum(row["event"] == "observation" for row in rows(trace))
    print(size, len(entries), "/", info["total"], "steps", steps)
PY
)
```

若出现差异，先停止提交，列出差异字段。确认没有作业正在读写后，备份原件，仅在确认是路径迁移问题并获授权后同步两处 `directory`，保留 ID、轨迹、成绩和来源信息。复查整条记录相等。禁止关闭一致性校验。此次原件位于 `$WORK/backups/expert-r1`。

## 只跑 Expert SFT R1

1. 先查 `qstat -u "$USER"`、`tail "$WORK/logs/jobs.log"` 和目标 Run 的 `state.json`。确认同一 Run 没有排队、挂起或运行的副本。默认由用户提交，直接代提交须有对应任务授权。
2. 检查 `cmp "$REPO/scripts/pbs/expert.sh" "$WORK/scripts/expert.sh"`。当前 [configure.sh](../scripts/pbs/configure.sh) 没有安装此入口。缺失时可用 `install -m 700 "$REPO/scripts/pbs/expert.sh" "$WORK/scripts/expert.sh"`。已有差异先核对，避免覆盖本地改动。
3. [expert.sh](../scripts/pbs/expert.sh) 专用于 seed 42、已明确跳过 R0 的 R1 作业。标准流程仍用 `--shared-r0`。`--skip-r0` 仅用于 AppWorld v2 Expert SFT，不会导入或生成 R0 成绩。续跑保持原配置和 Run。`--resume-if-exists` 会从已保存阶段恢复，`--through-round 1` 在 R2 前停止。此入口不采集新示范，不调用在线 Teacher。
4. 在 `$WORK/scripts` 下按需分别执行 `bash expert.sh 0.8B` 或 `bash expert.sh 4B`。每条命令都会提交一份单卡作业，时限分别为 2、4 小时。只重提失败且已修复的那一份。

## Expert R2、R3 并行采集与分轮续训

用于两个尺寸均已跳过 R0 并完成 R1、尚未采集 R2 和 R3 的这一批 Run。保留原先的 `--skip-r0` 和 seed 42。直接调用 `bash expert.sh 0.8B` 或 `bash expert.sh 4B` 仍只跑到 R1。保持联网端 Worker 运行到两轮采集结束。在登录节点同步 main 后核对旧入口，确认没有自定义改动再安装。

```bash
source /scratch/wd09/sy3812/accept/scripts/runtime.sh
cd "$REPO"
git pull --ff-only origin main
if git show c76a72f:scripts/pbs/expert.sh | cmp -s - "$WORK/scripts/expert.sh" || cmp -s scripts/pbs/expert.sh "$WORK/scripts/expert.sh"; then
    install -m 700 scripts/pbs/expert.sh scripts/pbs/expert23.sh "$WORK/scripts/"
fi
cd "$WORK/scripts"
bash expert23.sh check
```

检查通过后执行一次 `bash expert23.sh submit`。检查模式不提交，提交模式会再次检查。两个 normal 作业 ec2、ec3 各申请 4 CPU、16 GB、20 分钟，使用共享 Worker 各自采集 24 题。每个尺寸单独提交两份单卡 gpuhopper 作业。es08r2、es4r2 仅等 ec2 成功，es08r3 等 ec3 和 es08r2 成功，es4r3 等 ec3 和 es4r2 成功。R2 时限分别为 45、55 分钟，R3 加评 57 题后时限为 80、100 分钟。

检查 `qstat -T -u "$USER"` 和 `tail "$WORK/logs/jobs.log"`。部分提交、超时或依赖失败时不要整批重提。先核对各作业的退出码、依赖与 Run 阶段。检查 R3 的 18 题反馈和 57 题 official_dev 成绩，以及 `R3 complete. R4 not started.`。

## 判断进展和失败原因

```bash
qstat -T -u "$USER"
tail "$WORK/logs/jobs.log"
# 将 JOBID 换成提交返回的完整作业号
qstat -xf JOBID | grep -E 'job_state|Exit_status|comment =|estimated.start_time|resources_used.walltime'
```

- `Q` 排队，`H` 挂起时查 `depend` 和上游退出码，`R` 运行，`F` 已结束。预计启动时间为空时不要猜。`F` 还需查 `Exit_status`、日志和产物。
- PBS 输出在 `$WORK/logs/expert08.o<数字作业号>` 或 `expert4.o<数字作业号>`。看 traceback 最后一行，再查 Run 下 `logs/attempts/`。`stage=export` 表示训练尚未开始，先查数据。镜像构建成功也不能证明 GPU 训练成功。
- R1 完成后核对 `checkpoints/round_001/checkpoint.json` 的实际更新数、`evaluations/dev/dev-round-001/metrics.json` 的 18 题结果及停止日志。状态可能已指向 R2 待执行阶段，结合 `R1 complete. R2 not started.` 判断是否按计划停止。

## AppWorld v2 在线 Teacher 与共享 R0

沿用上文的连接、目录和提交前检查。每个用户、每个 Azure 部署使用一个前台 Worker。H200 只把已经构造好的 Responses 请求放到私有的 `$WORK/azure_bridge`，按 Worker 实例和完整 PBS Job ID 隔离。共享目录里有未消费的私有内容，不要公开或提交。两路模拟 RTT 已验证文件往返，八路并发、实际 Azure 耗时及长期稳定性仍需实测。

### 同步和检查 Base

已有环境仅安装新入口。先检查工作区和脚本，若已有不同的 online.sh，先核对差异。不要在活跃作业期间替换它们正在使用的代码。

```bash
source /scratch/wd09/sy3812/accept/scripts/runtime.sh
cd "$REPO"
git status -sb
git pull --ff-only origin main
install -m 700 scripts/pbs/online.sh "$WORK/scripts/online.sh"
cmp scripts/pbs/online.sh "$WORK/scripts/online.sh"
module load "$PYTHON_MODULE"
run_path() {
    (cd "$REPO" && PYTHONPATH="$REPO/src" "$CONTROL/bin/python" -m rsiforteaching.cli path \
        --config configs/experiments/appworld-v2.yaml --local configs/local/appworld.yaml \
        --student "qwen3.5-$1" --method "$2" --seed 42)
}
qstat -T -u "$USER"
tail "$WORK/logs/jobs.log"
for size in 0.8B 4B; do
    base=$(run_path "$size" base) || break
    echo "$base"
    if test -f "$base/state.json"; then cat "$base/state.json"; fi
done
cd "$WORK/scripts"
```

按预算设置 `WALL_08` 和 `WALL_4` 为 HH:MM:SS，训练要覆盖一次有效 checkpoint。只在相应尺寸缺 Base 时单独提交，已有作业不要重复提交。Base 不依赖 Worker。

```bash
bash online.sh 0.8B base "${WALL_08:?}"
bash online.sh 4B base "${WALL_4:?}"
```

在线入口通过 CLI 查找同尺寸、同 seed 的 Base，传入 `--shared-r0`。沿用 `shared_score()` 对 test/done 阶段、dev 与 official_dev 成绩、任务和来源的校验。不要使用 Expert 的跳过 R0 选项。

### 在联网端启动和停止

使用 NCI 许可的联网端。仅在确认允许持续调用 Azure 时使用 Persistent Session，否则在已分配的 copyq 作业内运行，注意 10 小时时限并安排与 GPU 作业重叠。仅在联网端以现有安全方式提供 `AZURE_OPENAI_API_KEY`，不要把密钥放进 qsub、共享消息或日志。不要导出整个提交环境。

```bash
source /scratch/wd09/sy3812/accept/scripts/runtime.sh
cd "$REPO"
umask 077
module load "$PYTHON_MODULE"
PYTHONPATH="$REPO/src" "$CONTROL/bin/python" -u scripts/pbs/azure_worker.py \
    --root "$WORK/azure_bridge" --concurrency 8 --per-job 2
```

保持前台运行，首个心跳表示客户端已创建，启动不发推理请求。每 5 秒更新心跳，超过 30 秒视为离线。空闲轮询退避至 0.5 秒。每个作业最多 2 个在途调用，全局最多 8 个，按实际配额和 429 调低。所有作业结束后用 Ctrl+C 或 SIGTERM 停止接单，等待在途请求结束。不要由单个 GPU 作业管理共享 Worker。

### 按顺序提交和验证

回到加载过 runtime.sh 和 run_path 的提交终端。每次提交前检查队列、对应 Run 状态和脚本。每行只提交一个单卡作业。先运行 0.8B Static，确认第一条成功 Post 和 AppWorld 后续执行后，再逐条选择其余作业。

```bash
cd "$WORK/scripts"
run=$(run_path 0.8B static_teaching)
if test -f "$run/state.json"; then cat "$run/state.json"; fi
bash online.sh 0.8B static_teaching "${WALL_08:?}"
```

在本次 Attempt 已创建后检查记录。若有多个 Attempt，按启动时间核对目标目录。

```bash
attempt=$(ls -dt "$run"/logs/attempts/*/ | head -1)
cat "$attempt/attempt.json"
"$CONTROL/bin/python" - "$attempt/teacher_calls.jsonl" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    call = json.loads(line)
    if call["purpose"] == "teaching" and call.get("phase") == "post" and not call.get("issue"):
        print(call["time"], call["source_id"], call["usage"])
        break
PY
```

确认真实 token 用量和 queue_seconds、api_seconds、transport_seconds、total_seconds。后者和 seconds 相同，不能累加。只按各 Attempt 的 teacher_calls.jsonl 计费，不从 Worker 重复统计。

```bash
bash online.sh 0.8B ours "${WALL_08:?}"
bash online.sh 4B static_teaching "${WALL_4:?}"
bash online.sh 4B ours "${WALL_4:?}"
```

R1 按上文检查 checkpoint、18 题反馈评测和停止日志，允许零更新。Static 保持 v000，Ours 完成反思与演化并发布 v001。

续跑时第四个参数指定当前轮次。省略时教学作业仍只跑到 R1。R2 起提交前检查同名作业、Run 轮次和 Worker，教学起点另查上轮权重与 Teacher 快照。4B R1 的 PBS 内存记录达到 90 GB，后续轮次申请 120 GB。两份 Ours R2 可独立提交，无需单独采集。

```bash
cd "$WORK/scripts"
bash online.sh 0.8B ours 01:10:00 2
bash online.sh 4B ours 01:05:00 2
```

### 中断和恢复

排队最多 120 秒，总等待最多 1020 秒，外层取消优先。若日志出现 `uncertain`，按请求 ID 核对旧实例对应 Job 的 results、processing 和该 Attempt 调用记录。已有结果优先，不能根据 processing 文件推断 Azure 没有计费。重启 Worker 使用新目录，不自动接管旧请求。SDK 自身仍可能重试。

核实没有活跃副本且未决请求已处理后，按原命令续跑，沿用 `--resume-if-exists`。未落盘的任务重新执行时可能产生新调用。切回直连时停止使用在线入口并 `unset RSI_GADI_AZURE_DIR`，无需迁移 Run 或 checkpoint。H200 的出网限制仍然存在。
