# Olist 传统分析：提交版

用 8 张公开 CSV 生成可供看板和智能体复用的统计证据。本层不依赖大模型、人工标注工作表或旧实验结果。

## 复现

1. 按 [数据说明](data/README.md) 放置原始 Olist CSV。
2. 在项目根目录执行 make setup-data 和 make data。前者安装依赖；后者完成清洗、核心统计、模型训练与证据校验。
3. 执行 make app 查看中法双语看板，执行 make test-data 验证传统分析。原始 CSV、训练后的模型和结果文件只在本地生成。

| 保留的能力 | 实现 |
|---|---|
| 数据质量、字段字典、去重与关联 | 区分订单和商品行，防止金额重复累计 |
| 销售与经营分析 | 销售、客单价、产品/类别/地区、时期比较、MAD 异常 |
| 客户分析 | RFM、复购、30/60/90 天完整队列；不将复购率当作未来流失概率 |
| 配送与满意度 | 独立分母、差评与延误的分层分析及区间；不作因果推断 |
| 销售预测 | 朴素基线、随机森林和 XGBoost；用验证期误差选模，最终保留一个模型文件 |
| 文本情感 | TF-IDF + 线性 SVM/逻辑回归、与多数类对照；按时间留出，按验证期宏 F1 选模，保存一个模型文件 |
| 情景模拟 | 给定价格变化与假设销量时的金额变化，不是需求预测 |

情感标签来自星级，不能作为人工情感金标准。预测是历史回测，不能作为今天的预测。数据不含完整成本，不汇报真实利润。

## 实验路径（01–10）

| 步骤 | 内容 |
|---|---|
| [01](01_data_preparation.ipynb)、[02](02_business_analysis.ipynb) | 数据清洗，销售、客户、配送与满意度 |
| [03](03_sales_forecast_anomalies.ipynb)、[04](04_forecast_sentiment_models.ipynb) | 预测、异常、历史回测、文本分类模型比较与新评论推理 |
| [05](05_sentiment_tuning.ipynb)、[06](06_svm_neural_early_stopping.ipynb) | 18 组 MLP/TextCNN/GRU 初始化与学习率实验；24 组线性 SVM 特征、正则化及权重实验；CNN/GRU 早停对照 |
| [07](07_neutral_class_review.ipynb) | 中性类权重与边界搜索、人工抽样复核 |
| [08](08_annotation_audit.ipynb)、[09](09_sentiment_retraining.ipynb) | 人工标签核对、V2 重训及固定测试复评 |
| [10](10_statistical_evidence.ipynb) | 队列、异常、满意度、预测区间和带来源的统计证据 |

从项目根目录执行 **make setup-experiments** 为研究实验额外安装 PyTorch。默认 **make data** 仍运行可复现的轻量预测和情感分类，不自动触发耗时调参或改写人工标签。按顺序运行：

```
.venv/bin/python traditional_analysis/run_sentiment_tuning.py
.venv/bin/python traditional_analysis/run_svm_earlystop.py
.venv/bin/python traditional_analysis/run_neutral_review.py
```

07 完成人工填写后，08 使用 run_manual_audit.py 核对；09 的标注结构见 [标注规范](annotation_guide_zh.md)，在本地保留和备份人工样本后可用 finalize_sentiment_annotations.py 升级结构，再用 run_retrain_v2.py 重训。没有人工数据时停在 07，不生成或虚构标注。续跑会校验数据和代码指纹；如果旧目录不匹配，请另选输出目录，不覆盖已有实验。

旧实验可以在对应 Notebook 中直接浏览本地存档；新实验写入传统分析目录中的 outputs，不覆盖存档。

每个阶段输出评估 CSV、配置/证据 JSON、图表与模型，Notebook 直接读取。流水线不再重复生成 Markdown 分析报告。项目进度报告与分析产物不同，仍按约定只留本地。
