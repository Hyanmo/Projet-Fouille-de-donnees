# Olist 传统数据挖掘

用公开 Olist CSV 构建订单/商品两种粒度，保留从数据探查到模型验证的过程，不依赖大模型。原始数据、人工标注、模型文件及运行结果均留在本地。

## 复现

1. 按 [数据说明](data/README.md) 放置 Olist CSV。
2. 在项目根目录执行 `make setup-data && make data`：清洗、销售与客户统计、异常、历史预测和统计证据。
3. 执行 `make test-data` 验证传统管线，`make app` 启动看板。评论模型只有 V2，需单独准备本地标注才能训练。

| Notebook | 探查与分析 |
|---|---|
| [01](01_data_preparation.ipynb) | 官方背景与表关系、字段释义、本地键与关联验证、连接反例、日期及缺失、清洗规则与金额守恒 |
| [02](02_business_analysis.ipynb) | 销售、产品与地区、RFM、复购、配送与满意度 |
| [03](03_sales_forecast_anomalies.ipynb) | 异常筛查、月度基线与逐月回测 |
| [04](04_daily_forecast_models.ipynb) | 日级基线、随机森林和 XGBoost，验证期选模、固定测试对照 |
| [05](05_sentiment_v2.ipynb) | 仅情感 V2：人工覆盖、固定时间测试、中性类别取舍、葡语推理 |
| [06](06_statistical_evidence.ipynb) | 完整随访队列、分组异常、满意度分母与预测区间 |
| [07](07_basket_association.ipynb) | Apriori 购物篮：SKU/品类粒度、支持度阈值与时间留出复核 |

## Notebook 执行结果

2026-12-14 已在项目 Python 环境中从头执行 01—06，共 48 个代码单元全部通过，表格与图形输出保存在各 `.ipynb` 中，可直接在 GitHub 查看。01—03 读取本地原始 CSV 计算；04—06 读取已有预测、情感 V2 与统计补充实验产物，其中 05 同时加载模型验证推理。本次执行未重新训练这些模型。根目录的课程说明 Notebook 仅有 Markdown，无代码单元。

## 情感 V2

已有 V2 标签可直接给训练入口（不必复跑 V1 或旧调参脚本）。若没有标注，从非测试窗口生成一份待填写样本：

```bash
.venv/bin/python traditional_analysis/run_retrain_v2.py --prepare-annotations traditional_analysis/outputs/annotations_v2.csv
# 按 annotation_guide_zh.md 人工阅读并填写，不用星级填充人工字段
make sentiment-v2 ANNOTATIONS=traditional_analysis/outputs/annotations_v2.csv
```

训练会核对评论原文与样本范围，拒绝测试集记录。默认重训固定的基础与中性调整两支 V2 SVM，后者是测试前已冻结的默认模型；如需其余 V2 对照，运行 `make setup-experiments` 后用 `run_retrain_v2.py --annotations … --include-neural --output-dir …` 另建实验目录。历史选参配置随源码保存，训练不会重新按测试分数选模。已有人工标注不改写；已有完整输出不能覆盖。看板仅读取默认目录 `traditional_analysis/outputs/retrain_v2/` 下已完成的 V2，不静默回退。

选参过程没有并入看板入口，也没有用测试集重新选一遍。需要复核时，可按下表从 Notebook 05 追到保留的实验实现：

| 实验步骤 | 保留位置与职责 |
|---|---|
| 学习率、初始化及早停 | [tuning.py](olist_analysis/tuning.py) 的 `trial_plan`、`run_tuning`：验证集比较学习率、初始化和神经模型配置。 |
| SVM 表示与神经训练对照 | [svm_earlystop.py](olist_analysis/svm_earlystop.py) 的 `svm_plan`、`run_comparison`：词、字符和组合表示，以及长训练观察。 |
| 中性类取舍 | [neutral_review.py](olist_analysis/neutral_review.py) 的 `choose_rules`：比较中性类权重与判定边界，保留整体指标容许的降幅。 |
| 人工标注与最终重训 | [标注指南](annotation_guide_zh.md)、[retrain_v2.py](olist_analysis/retrain_v2.py) 与[冻结配置](olist_analysis/sentiment_v2_config.json)：核对原文、排除测试样本，按已选参数重训 V2。 |

人工覆盖仅用于少量训练记录，剩余训练标签及全测试集仍来自评分。正式报告须保留这个限制；未验证中文或法语评论，也未训练情感强度预测。

## 交付边界

传统数据挖掘已覆盖课程所列的核心统计与多项进阶能力。预测是历史回测，情景是显式假设下的算术模拟，评分和延误只是关联。若要提升 V2 的结论强度，下一步是单独盲标一组时间留出的葡语评论，而不是在同一弱标签测试集上继续调参。项目总验收还包括 CrewAI、MCP、对话、可复现演示与最终报告。
