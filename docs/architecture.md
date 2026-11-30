# 模块边界

| 模块 | 输入与职责 |
|---|---|
| student/harness、integrations/inference | 历史、上下文预算、原生工具、HF tokenizer 和异步 HTTP 纯生成 |
| interaction/controller、rollout | 集中选择响应；唯一循环负责提交和执行 |
| integrations/harbor | 向 Job 注册自定义 Agent 与 END 回调；试验 UUID 关联私有轨迹及 verifier |
| teacher/harness、integrations/tinker | 独立调用上下文、任务内会话、版本视图、外置协议、Kimi 官方采样 |
| teacher/reflection、memory、skills、evolution | 按来源追加经验；从同一旧目录尝试整组修改；成功后直接采用新版本 |
| workflows/learning | 有所有权的后台 Reflection 与单个串行 Evolution；收尾后交接给训练 |
| data/dataset、integrations/slime | 基于真实教学索引导出每步目标；在外部工作目录运行训练并读取实际产物 |
| integrations/service、workflows/experiment | 持有本进程组的 SGLang 句柄，组织基线、训练、权重切换与评估 |
| evaluation/metrics、cli | 从已有运行记录汇总成本与任务结果；CLI 和完整运行调用相同业务函数 |

宿主 run 目录保存 Teacher 经验、各次模型决定和版本，不应配置为任务容器挂载。数据合同不依赖外部 GPU 库。
