# Gadi 上的 AppWorld 批处理

本页记录本项目在 Gadi 上验证过的操作和故障。实验协议见 [AppWorld v2](appworld-v2.md)，Run 管理见 [实验配置](experiments.md)。队列限制以 [NCI 队列与计费表](https://opus.nci.org.au/spaces/Help/pages/236881198/Queue+Limits+and+Charge+Rates) 和当次 PBS 返回为准。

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
