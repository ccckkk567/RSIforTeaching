# 上游接口记录

本轮本地 HTTPS Git 克隆在代理连接阶段失败。通过 GitHub 的文件接口按固定提交读取实际源码，阅读副本位于忽略的 references/ 下。它们是源码摘取，不能作为完整 Git checkout 或运行依赖。两个 Qwen 模板通过 Hugging Face 文件页面获取供文本渲染核对；训练和推理读取实际模型目录中的官方模板。

| 来源 | 所读提交 | 使用位置 |
|---|---|---|
| [harbor-framework/harbor](https://github.com/harbor-framework/harbor/tree/cf4bd0043f4e3a91847edf1b799343caf74cf182) | `cf4bd0043f4e` | BaseAgent、Job、END hook、Trial UUID、环境 exec 与最终 verifier；另读 datasets CLI 和 SWE-bench adapter |
| [SWE-agent/mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent/tree/04d809ceab9df28f9adaed044884180159172930) | `04d809ceab9d` | query 与执行边界、原生工具解析 |
| [metaevo-ai/harness-zero](https://github.com/metaevo-ai/harness-zero/tree/2ebbfea7f52ccbfd7b11ef787935cbc5691ebf0f) | `2ebbfea7f52c` | proposal、完整 replacement、工具历史与训练消息 |
| [THUDM/slime](https://github.com/THUDM/slime/tree/e3b669fd1919b12e9c30749cbb11becfd6a271ce) | `e3b669fd1919` | SFT rollout、消息数据、qwen3_5 mask、两个模型参数文件、HF 与 Megatron 加载/导出、同轮数据游标 |
| [microsoft/SkillOpt](https://github.com/microsoft/SkillOpt/tree/6836eb22fdf3d0fe43f8988fbaa18e0349fc14c9) | `6836eb22fdf3` | 轨迹整理、外置反思 Prompt 与改进经验 |
| [sentient-agi/EvoSkill](https://github.com/sentient-agi/EvoSkill/tree/331ac10aac04d179942d1dfdd88732d4a52a869f) | `331ac10aac04` | v2.0.0 的技能目录继承 |
| [thinking-machines-lab/tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook/tree/a8e719a50f21290d02e6e53899128ee37d1d2364) | `a8e719a50f21` | Kimi renderer、ParseTermination、模型映射、chat CLI 的实际采样与解析 |
| [sgl-project/sglang](https://github.com/sgl-project/sglang/tree/9f1a9f6273386d2ab99ac6f215c96ce2bde47a96) | `9f1a9f627338` | OpenAI 请求模板参数、reasoning/parser 和启动完成日志 |

Harbor 0.27.0 源码与 Python extra 使用同一提交。真实 END 事件有 event.trial_id、event.config 和 event.result；并发数在 JobConfig.n_concurrent_trials 上。Kimi 使用官方工具声明前缀、ThinkingPart、sample 和 parse_response；解析须检查 termination.is_clean。slime 在 dataset 层将 tools 放入 metadata，SFT rollout 接收 messages，原生 mask 按 step_loss_mask 选择当前目标。独立训练从 --load 指定 HF 权重，同轮恢复从本轮 Megatron 目录恢复 optimizer 和游标。--save-hf 接受 rollout_id 模板。

实现自行编写，运行时调用上游公共接口或 source 所选 slime 模型参数文件。未将参考仓库的源码、Prompt 或模型模板打包进项目。源码许可与原声明保留在上游版本中。两个模板的位置为 [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/chat_template.jinja) 和 [4B](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/chat_template.jinja)。

训练环境使用表中固定的 slime checkout。V1 的数据准备读取以下固定来源。

| 用途 | 固定来源 | 使用内容 |
|---|---|---|
| SWE train/dev 选题 | [SWE-Gym Full](https://huggingface.co/datasets/SWE-Gym/SWE-Gym/tree/bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb) | train Parquet 中的 repo 和 instance_id |
| SWE train/dev 执行 | [SWE-Gym 发布快照](https://github.com/harbor-framework/harbor-datasets/tree/f06d53469810913be9689c35580101fe8f4ae57d/datasets/swegym) | 按固定清单复制完整的 Harbor task 和 verifier |
| SWE test | [Verified 快照](https://github.com/harbor-framework/harbor-datasets/tree/86723674f04e4209ac479d0fb75d9d9f44b4377e/datasets/swebench-verified) | Harbor 的 swebench adapter metadata 指向的 500 个目录 |
| Terminal train/dev | [Endless Terminals 1K](https://huggingface.co/datasets/laion/endless-terminals-rootless-apptainer/tree/7cb408d5c17c1424a5a0d5797b752e134cafdc8f) | compatible manifest、SHA256SUMS 和原生 Harbor 任务 archive |
| Terminal test | [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1/tree/12b7565679ce5006230b820666353673a133db93/tasks) | 固定快照 89 题中的 73 道工程任务 |

早期 SWE-Gym 任务由 Harbor 的 adapter 本地生成。当前批次以固定发布快照提供任务实现和评分脚本。AgentConfig 的 `override_timeout_sec` 优先于任务文件的 Agent 时限。slime 的 rollout manager 按完整 batch 计算每 epoch 的 rollout 数，Megatron scheduler 使用推导的训练长度。Tinker cookbook 选取 renderer/tokenizer 时处理模型 ID 后缀。
