# SEUA100 个人队列

仅 SEUA100 上通过 `rsi-sched` 提交的实验启用守护。Orion 和直接调用原入口的工作流保持原样。队列中的一个任务覆盖整个 Run，切换模型时不交还分配。不同机器之间没有共享锁，同一个 Run 只交给一台机器。

## 查看与预览

```bash
gsched daemon status
gsched status
rsi-sched --events
rsi-sched app08 base
rsi-sched alf4 ours --recover
```

后两条只预览。选定一组 `alf08/alf4/app08/app4` 和方法 `base/ours/static_teaching/expert_sft`。确定没有重叠实验、确认允许使用 GPU 和相关付费服务后，显式添加 `--submit` 才会入队。断线后先查队列，避免重复提交。提交时不传凭据，教师凭据仍由站点入口按需加载。

## 失败与恢复

1. 查看 `gsched diag <批次>:run` 和 `gsched log <批次>:run`。先核对本机和 Orion 是否有同一 Run 在执行。队列按单卡、单任务和零自动重试运行。失败的独立批次不会暂停其他批次。
2. 用 `rsi-sched --events` 查看最近 20 条本机监控记录。日志仅包含本次启动标识、卡号、PID、显存与状态等信息，不收集命令行和密钥。运行中的冲突或低于 2048 MiB 的空闲显存只触发本机告警，没有外发通知。进入推理或训练前复查，如果仍有外部进程或无法确认设备，则阻止新阶段启动。调度器不能禁止其他账户访问 GPU。
3. `--recover` 只接受未完成的原 Run。优先用站点 `rsi-formal path` 和已保存配置核对身份。训练中断时查同轮 Megatron 迭代及数据游标，缺失或不完整就停下。预览成功后仍需查看 [实验恢复规则](../../docs/experiments.md)。真实执行时保留原工作流的完整配置及 HF 导出检查。若排队期间 state.json 修改时间改变，拒绝旧请求。不得盲目重放已付费步骤。
4. 控制器退出后，Linux 子进程收养机制接管仍存活的后代。只用 pidfd 向确认由当前守护进程直接收养的子进程发送终止信号。遇到 `cleanup_incomplete`、主机重启或守护程序被强制杀死时，重新核对存活进程后再恢复。守护本身不创建 checkpoint。

## 站点接口与验收

站点保留私有目录 `$G`、同级实验目录 `$R`，以及原有的 `$G/bin/gsched`、`$G/uuid.json` 与 `$R/bin/rsi-formal`。两个站点包装脚本分别用 teaching 环境的 Python 调用 `-I "$R/code/scripts/seua100/schedule.py" "$G" schedule "$@"` 和 `-I "$R/code/scripts/seua100/schedule.py" "$G" launch "$@"`。后者只供队列派发。调用时不需要修改全局环境。训练与推理启动前的检查由本目录两个解释器脚本按环境变量启用。

- CPU 验收覆盖模拟设备、外部进程、阶段切换、故障恢复、退出码和脱离会话的测试进程。Linux 专用进程测试需在 Linux 运行。
- 首次真实验证先用一张卡检查推理与容器，再核对 SGLang、Slime/Ray、SGLang 的切换、物理卡归属及退出后残留。需要单独授权实际实验。
- 确认单卡完整流程后再评估缩短轮询、提高并发、自动依赖和跨机器分配。避免同时运行两个派发器。
