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
## 当前训练入口
- 从非测试窗口生成待填写表：`run_retrain_v2.py --prepare-annotations …`。人工阅读正文后填写方向和强度；不把评分或模型预测抄进人工列。
- 训练关键字段：`order_id`、`review_comment_message`、`manual_polarity_v2`、`sentiment_intensity`、`mixed_or_uncertain`、`annotation_schema`（固定为 `polarity_intensity_v2`）。实验过程中不覆盖已存的人工作品。
- `run_retrain_v2.py --annotations …` 仅重新拟合 V2；测试集标签仍来自评分。模型预测的是方向，不预测强度。

## 标注示例

| 文字 | 方向 | 强度/状态 |
|---|---|---|
| 有些瑕疵，有点介意 | negative | weak |
| 挺满意 | positive | 需要标注者确认强度 |
| 昨天收到包裹 | neutral | none |
| 商品很好，但发错颜色 | 待整体判断 | mixed |
| 错字太多，无法确定句意 | 空 | uncertain |

补充强度时可直接填写 V2 字段，不必修改原判断。

参考：[Stanford情感树库论文](https://aclanthology.org/D13-1170.pdf)、[AWS中性与混合定义](https://docs.aws.amazon.com/comprehend/latest/dg/how-sentiment.html)。
