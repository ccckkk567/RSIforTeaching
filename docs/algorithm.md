# 教学和学习

[V2 Pilot](helios-pilot-v2.md) 启用思路前缀协议。Pre 的 teacher_act 和 Post 的 revise 只生成教学计划，Student 在同一条响应中续写一次并决定工具调用。成功轨迹继续采用整条 accepted response 的 SFT 监督。下文描述原 V1 协议。

每步从正式历史投影出本次 Student 请求。Teacher 在 Pre 阶段直接给出任务响应，或交给 Student 生成。后者均进入 Post；Teacher 接受 proposal 或给出完整替换。Expert 用原生任务工具求解。选定后只提交一次，按顺序执行其中所有工具，记录每次实际观察。Teacher 私有判断独立留档。

Ours 在每条有教学过程的 Trial END 后提交 Reflection，成功与失败均可产生经验。反思开始读取当前 Skills，同时保存源轨迹版本。已完成的轨迹反思数触发 Evolution；零条经验的有效反思仍计数。Evolution 消费固定区间内全部新经验、受预算限制的近期历史和修改记录。成功发布或有效 no-op 后才推进两个截点。写入可与模型调用并发，版本发布在同一事件循环中同步完成。

只有 verifier 明确成功的教学轨迹进入训练索引。当前目标包含完整任务 reasoning、工具调用或最终答案。历史 assistant loss 为 0，当前 accepted assistant 为 1。上下文不足时教学明确停止，训练样本过长时导出失败并报告源位置。空数据跳过本轮训练，保留现有权重。更新后的 Student 在同一 dev 集评估；训练数据来源、涉及的 Teacher 版本和前后结果一同参与学习反馈。test 仅用于报告。
