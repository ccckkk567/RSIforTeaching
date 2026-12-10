# 运行记录与恢复

进入点是 rsiforteaching.cli:main。workflows.experiment.run_experiment 按 state.json.stage 推进。独立阶段命令检查轮次和阶段；GPU 后端在对应阶段加载。首次启动保存合并配置。配置文件中 project/assets/output_root 相对实验文件所在目录，机器上的模型、解释器、清单和 slime 路径使用绝对路径。

| 路径（相对 run） | 用途 |
|---|---|
| rollouts/UUID/{task.json,trajectory.jsonl,teaching_log.jsonl,agent.json,result.json} | 固定快照、实际请求与接受结果、候选与判断、停止原因、最终 verifier |
| memory/experiences.jsonl、harness_versions/vNNN/skills、evolution/ | 一份 Memory、文本 Skill 快照、更新和有限修正记录 |
| demonstrations/index.jsonl、datasets/round_NNN/ | 成功索引、train.jsonl、样本/轨迹/步/版本来源 |
| checkpoints/round_NNN/ | 训练日志、Megatron 训练状态、HF 导出、checkpoint.json |
| evaluations/{dev,test}/、harbor/ | Student-only 轨迹、汇总、反馈，以及 Harbor 原生 trial 产物 |
| logs/ | Teacher 调用用量与 SGLang 启动输出 |

恢复在阶段边界进行。已完成的 Trial 结果按任务绝对路径复用；失败的反思可在显式恢复时重新执行。演化失败停止自动续发，旧版本和消费位置保留。阶段中断后检查 run 内对应结果和错误。跨文件写入中途的进程崩溃没有事务重放保证。学习反馈使用已有反思记录，避免在只需重试演化时重复追加经验。

部署时模型和输出目录须能被训练节点共同访问。readiness 使用 SGLang 自身成功日志；端口冲突或启动失败不会发布新 active Student。训练按实际 tracker 和 safetensors 引用模型。

批次、task.json 和 Reflection 保存 memory_after / memory_through，记录视图边界。Skills 过滤发生在 Teacher.structured 组装请求时；磁盘快照保留原文。
