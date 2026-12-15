# 教学和学习

SWE 与 ALFWorld 的 ctx1 运行共用完整 Teacher 示范协议。旧 SWE pilot 使用过的前缀续写仅用于解释历史结果。

每步从正式历史投影出本次 Student 请求。Teacher 在 Pre 阶段直接给出任务响应，或交给 Student 生成。后者均进入 Post；Teacher 接受 proposal 或给出完整替换。Expert 用原生任务工具求解。选定后只提交一次，按顺序执行其中所有工具，记录每次实际观察。Teacher 私有判断独立留档。

Ours 在每条有教学过程的 Trial END 后提交 Reflection，成功与失败均可产生经验。反思开始读取当前 Skills，同时保存源轨迹版本。已完成的轨迹反思数触发 Evolution；零条经验的有效反思仍计数。Evolution 消费固定区间内全部新经验、受预算限制的近期历史和修改记录。成功发布或有效 no-op 后才推进两个截点。写入可与模型调用并发，版本发布在同一事件循环中同步完成。

只有 verifier 明确成功的教学轨迹进入训练索引。当前目标包含完整任务 reasoning、工具调用或最终答案。历史 assistant loss 为 0，当前 accepted assistant 为 1。上下文不足时教学明确停止，训练样本过长时导出失败并报告源位置。所有训练入口在 export 检查完整 batch 数，零样本或不足一次更新即停止。更新后的 Student 在同一 dev 集评估；训练数据来源、涉及的 Teacher 版本和前后结果一同参与学习反馈。test 仅用于报告。

| Skill 头部的 stage | Teaching | Reflection | Evolution |
|---|---|---|---|
| teaching | ✓ | ✓ | ✓ |
| reflection | | ✓ | ✓ |
| evolution | | | ✓ |
| 旧文件无标签 | ✓ | ✓ | ✓ |

Teacher 可自由重组文件，创建或编辑后的最终内容须带合法 stage。容量上限按所有文件含头部的总字符数计算。
Teaching 和 Reflection 都在字符预算内读取区间 (memory_after, memory_through]。Evolution 继续取得截至消费位置的近期历史、本次全部新经验及修改摘要。普通纠正用完后，只有超预算的候选可再压缩，默认最多两次。教师主动保留原策略或快反馈最终超限时推进消费位置。轮末学生学习反馈最终超限时停在 feedback，保留原版和未消费经验，恢复后重试同一区间。
ALFWorld 冻结每批的版本和上下界，批间演化后历史可以为空。恢复旧批次时缺失的下界按零处理。
