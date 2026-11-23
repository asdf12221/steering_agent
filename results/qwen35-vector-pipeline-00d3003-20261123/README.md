# 12 项研究 Agent 评测：12/12 完成

固定 feature/vector-candidate-pipeline（00d3003），常驻 Qwen3.5-9B 规划、Qwen3-VL-4B-Instruct 推理。每项从空记忆开始，最多 12 轮；每轮做两折 50/50 Fit/Selection 轮换。100 题冻结验证和最终测试只评估选定策略。

已完成任务中：3 项提升、7 项持平、2 项下降；138/144 轮探索完成，共 884 组可评分候选。测试共 11,014 题，其中 11,014 题的基线输出与上轮逐题一致。

| 任务 | 状态 | 探索完成 / 尝试 | 候选组数 | 测试题数 | 指标 | 基线 | Agent | Δ pp | 旧记忆版 Δ pp | 同基线输出 |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| [vsi](vsi/exploration.md) | 完成 | 12/12 | 76 | 365 | MRA | 30.49% | 30.49% | +0.00 | +0.36 | 365/365 |
| [cv](cv/exploration.md) | 完成 | 12/12 | 76 | 588 | MRA | 74.00% | 73.88% | -0.12 | +0.26 | 588/588 |
| [3dsr](3dsr/exploration.md) | 完成 | 12/12 | 76 | 2,425 | exact_accuracy | 59.22% | 59.22% | +0.00 | +0.00 | 2,425/2,425 |
| [spacecast](spacecast/exploration.md) | 完成 | 12/12 | 76 | 2,294 | exact_accuracy | 24.46% | 24.89% | +0.44 | +0.31 | 2,294/2,294 |
| [flow](flow/exploration.md) | 完成 | 6/12 | 44 | 433 | exact_accuracy | 54.73% | 53.58% | -1.15 | -0.69 | 433/433 |
| [depth](depth/exploration.md) | 完成 | 12/12 | 76 | 400 | exact_accuracy | 94.00% | 94.00% | +0.00 | +0.00 | 400/400 |
| [distance](distance/exploration.md) | 完成 | 12/12 | 76 | 400 | exact_accuracy | 88.00% | 88.00% | +0.00 | +0.00 | 400/400 |
| [mmsi](mmsi/exploration.md) | 完成 | 12/12 | 76 | 800 | exact_accuracy | 29.12% | 29.12% | +0.00 | +0.00 | 800/800 |
| [ssi](ssi/exploration.md) | 完成 | 12/12 | 80 | 800 | exact_accuracy | 20.12% | 21.25% | +1.12 | +0.00 | 800/800 |
| [mmvp](mmvp/exploration.md) | 完成 | 12/12 | 76 | 100 | exact_accuracy | 80.00% | 80.00% | +0.00 | +0.00 | 100/100 |
| [perception](perception/exploration.md) | 完成 | 12/12 | 76 | 1,109 | exact_accuracy | 30.84% | 31.38% | +0.54 | +0.45 | 1,109/1,109 |
| [multihop](multihop/exploration.md) | 完成 | 12/12 | 76 | 1,300 | exact_accuracy | 24.23% | 24.23% | +0.00 | +0.00 | 1,300/1,300 |

Δ pp 为本轮 Agent 减本轮基线；旧记忆版 Δ pp 按旧记忆版各自基线计算。相同测试 ID 便于配对比较，但这些是此前已经评测过的题，不是首次使用的新测试集。

任务链接指向运行日志，完成后指向逐轮探索索引。CV 和 VSI 的初次上限错误及修复前日志保留在 `preflight-retries/`；修复只提高构造上限至 64，保留 Top-8 预检。

恢复后，Qwen3.5-9B 在 GPU 0/1 分片；规划投票使用较短摘要，完整候选及逐折证据仍保存在磁盘。[重调度日志](continuation_compact.log) · [分片配置](planner_shard_placement.json)
