# 情感方向与强度：最终标注规范 v2

方向、强度、混合/不确定分别保存。此规范适用于人工复核，不是已训练的强度预测器。

| 字段 | 允许值 | 含义 |
|---|---|---|
| manual_polarity_v2 | positive / negative / neutral / 空 | 文本评价方向；明确弱正面仍为正面，弱负面仍为负面 |
| sentiment_intensity | weak / medium / strong / none / unspecified / 空 | 弱、中、强；中性为none；方向明确但未说明强度为unspecified；未标注留空 |
| mixed_or_uncertain | none / mixed / uncertain | 是否正负混合或无法判断，不与中性混为一类 |
| annotation_status_v2 | labeled / intensity_pending / mixed_pending / needs_review / unlabeled | 当前标注完成程度 |
| intensity_source | explicit_manual_weak / explicit_manual_medium / explicit_manual_strong / not_applicable_neutral / needs_confirmation / needs_review / unlabeled | 推导依据或待确认原因 |

## 使用规则

- “中性，但偏向负面，情绪不大”按新规范记为negative + weak；原中文判断完整保存在manual_label。
- 只有“偏负面”或“负面”，没有明确强度描述时，记为negative + unspecified，不凭措辞猜强度。
- “正面”同理，强度未说明就待确认；不根据review_score或reviewer_note中的1～5分推断强弱。
- 明确中性记为neutral + none；正负混合单独标mixed，方向暂留空待复核；无法理解或未标注也不强行当中性。
- 不从模型置信度或SVM分数推导强度；置信度表示对类别判断的把握，强度是文字表达的程度。
- 当前没有逐条重新解读评论或覆盖你的原判断，只把明确写出的方向/强度结构化。
- 现有三分类模型、星级弱标签、所有旧实验和历史分数保持不变；这次不重新训练或计算“强度准确率”。

## 版本与历史结果

旧manual_label、reviewer_note以及全部原字段保留；更新前原CSV字节备份为review_samples_before.csv。
旧 manual_review_audit 的结构化评估结果采用当时“中性但偏负面按主标签中性”的v1口径，仅作为历史结果，不能当作本v2规范的评估。
后续如需按v2训练，应显式使用manual_polarity_v2，并另建实验和评估划分；现有审计脚本仍复现历史v1口径。

## 标注示例

| 文字 | 方向 | 强度/状态 |
|---|---|---|
| 有些瑕疵，有点介意 | negative | weak |
| 挺满意 | positive | 需要标注者确认强度 |
| 昨天收到包裹 | neutral | none |
| 商品很好，但发错颜色 | 待整体判断 | mixed |
| 错字太多，无法确定句意 | 空 | uncertain |

补充强度时，可直接在review_samples.csv的新版列中填写，不必修改原中文判断。

参考：[Stanford情感树库论文](https://aclanthology.org/D13-1170.pdf)、[AWS中性与混合定义](https://docs.aws.amazon.com/comprehend/latest/dg/how-sentiment.html)。
