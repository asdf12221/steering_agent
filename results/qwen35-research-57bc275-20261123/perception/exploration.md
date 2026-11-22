# perception：新版 Agent 探索记录

成功完成 12/12 轮，失败 0 轮。冻结轮次：trial-0002；策略：regularized_lda，第 16 层，强度 0.4。
冻结后验证（100 题）：32.00% → 32.00%（+0.00 pp）。
最终测试（exact_accuracy，1109 题）：30.84% → 31.29%（+0.45 pp）。

[运行日志](run.log) · [规划投票](planner_decisions.jsonl) · [记忆事件](memory/experiment_events.jsonl) · [冻结与验证](finalization.json) · [测试预测](test_predictions.jsonl) · [测试指标](test_metrics.json)

| 轮次 | 向量构造方法 | 反例 | 激活池化 | 层 | 强度 | 选择集最佳候选 Δ pp | 产物 |
|---|---|---|---|---|---|---:|---|
| trial-0001 | regularized_lda | multi_negative | answer_last_token | 16 | 0.1, 0.4 | +2.00 | [提案](trials/trial-0001/proposal.json) · [工具轨迹](trials/trial-0001/fold-0/react_trajectory.jsonl) · [候选预测](trials/trial-0001/fold-0/selection_predictions.jsonl) · [注入检查](trials/trial-0001/fold-0/injection_validation.json) |
| trial-0002 | regularized_lda | model_hard | answer_last_token | 16 | 0.1, 0.4 | +4.00 | [提案](trials/trial-0002/proposal.json) · [工具轨迹](trials/trial-0002/fold-0/react_trajectory.jsonl) · [候选预测](trials/trial-0002/fold-0/selection_predictions.jsonl) · [注入检查](trials/trial-0002/fold-0/injection_validation.json) |
| trial-0003 | regularized_lda | plausible | answer_last_token | 16 | 0.1, 0.4 | +2.00 | [提案](trials/trial-0003/proposal.json) · [工具轨迹](trials/trial-0003/fold-0/react_trajectory.jsonl) · [候选预测](trials/trial-0003/fold-0/selection_predictions.jsonl) · [注入检查](trials/trial-0003/fold-0/injection_validation.json) |
| trial-0004 | robust_mean_contrastive | multi_negative | answer_last_token | 16 | 0.1, 0.4 | +2.00 | [提案](trials/trial-0004/proposal.json) · [工具轨迹](trials/trial-0004/fold-0/react_trajectory.jsonl) · [候选预测](trials/trial-0004/fold-0/selection_predictions.jsonl) · [注入检查](trials/trial-0004/fold-0/injection_validation.json) |
| trial-0005 | mass_mean_shift | multi_negative | answer_last_token | 16 | 0.1, 0.4 | +2.00 | [提案](trials/trial-0005/proposal.json) · [工具轨迹](trials/trial-0005/fold-0/react_trajectory.jsonl) · [候选预测](trials/trial-0005/fold-0/selection_predictions.jsonl) · [注入检查](trials/trial-0005/fold-0/injection_validation.json) |
| trial-0006 | mean_contrastive | near_miss | answer_last_token | 16 | 0.1, 0.4 | +2.00 | [提案](trials/trial-0006/proposal.json) · [工具轨迹](trials/trial-0006/fold-0/react_trajectory.jsonl) · [候选预测](trials/trial-0006/fold-0/selection_predictions.jsonl) · [注入检查](trials/trial-0006/fold-0/injection_validation.json) |
| trial-0007 | mean_contrastive | multi_negative | answer_last_token | 24 | 0.1, 0.4 | +2.00 | [提案](trials/trial-0007/proposal.json) · [工具轨迹](trials/trial-0007/fold-0/react_trajectory.jsonl) · [候选预测](trials/trial-0007/fold-0/selection_predictions.jsonl) · [注入检查](trials/trial-0007/fold-0/injection_validation.json) |
| trial-0008 | normalized_contrastive | multi_negative | answer_mean_pool | 16 | 0.1, 0.4 | +2.00 | [提案](trials/trial-0008/proposal.json) · [工具轨迹](trials/trial-0008/fold-0/react_trajectory.jsonl) · [候选预测](trials/trial-0008/fold-0/selection_predictions.jsonl) · [注入检查](trials/trial-0008/fold-0/injection_validation.json) |
| trial-0009 | mean_contrastive | multi_negative | answer_last_token | 16 | 0.02, 0.08 | +2.00 | [提案](trials/trial-0009/proposal.json) · [工具轨迹](trials/trial-0009/fold-0/react_trajectory.jsonl) · [候选预测](trials/trial-0009/fold-0/selection_predictions.jsonl) · [注入检查](trials/trial-0009/fold-0/injection_validation.json) |
| trial-0010 | mean_contrastive | model_hard | answer_last_token | 16 | 0.1, 0.4 | +2.00 | [提案](trials/trial-0010/proposal.json) · [工具轨迹](trials/trial-0010/fold-0/react_trajectory.jsonl) · [候选预测](trials/trial-0010/fold-0/selection_predictions.jsonl) · [注入检查](trials/trial-0010/fold-0/injection_validation.json) |
| trial-0011 | mean_contrastive | multi_negative | answer_last_token | 16 | 0.2, 0.4 | +2.00 | [提案](trials/trial-0011/proposal.json) · [工具轨迹](trials/trial-0011/fold-0/react_trajectory.jsonl) · [候选预测](trials/trial-0011/fold-0/selection_predictions.jsonl) · [注入检查](trials/trial-0011/fold-0/injection_validation.json) |
| trial-0012 | probe_direction | multi_negative | answer_last_token | 16 | 0.1, 0.4 | +2.00 | [提案](trials/trial-0012/proposal.json) · [工具轨迹](trials/trial-0012/fold-0/react_trajectory.jsonl) · [候选预测](trials/trial-0012/fold-0/selection_predictions.jsonl) · [注入检查](trials/trial-0012/fold-0/injection_validation.json) |
