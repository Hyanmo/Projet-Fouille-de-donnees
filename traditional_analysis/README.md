<!-- CURRENT_PROJECT_MAP_BEGIN -->
# Olist传统分析：当前状态与逐文件导航

本文件夹只保存传统Python分析：数据准备、统计与模型代码、Notebook、原始数据、分析结果和对应测试。

看板位于 [../dashboard/](../dashboard/README.md)，Agent工作流位于 [../agent_system/](../agent_system/README.md)。总体目录说明见 [项目根目录README](../README.md)。它们读取本目录的分析结果，各自的代码、配置和运行记录保存在各自目录。

## 先看哪里

- 项目完成度补强：[10_analysis_supplement.ipynb](10_analysis_supplement.ipynb) → [补强报告](outputs/supplement/report_zh.md) → [证据元数据](outputs/supplement/evidence.json)。包括队列复购、分层异常、满意度区间和预测诊断；人工独立情感测试仍待真实标注。
- 当前V2情感重训：[09_retrain_v2.ipynb](09_retrain_v2.ipynb) → [V2报告](outputs/retrain_v2/report_zh.md) → [V2模型](outputs/retrain_v2/models/)。
- 原始业务分析：[02_business_analysis.ipynb](02_business_analysis.ipynb)及[基础总报告](outputs/report_zh.md)。
- 当前人工标注主表：[review_samples.csv](outputs/neutral_review/review_samples.csv)；[V2规范](outputs/annotation_schema_v2/annotation_guide_zh.md)；[中文阅读页](outputs/annotation_schema_v2/review_samples_reading_zh.md)。
- 预测模型比较：[04_model_comparison.ipynb](04_model_comparison.ipynb)中的日销售部分及[预测指标](outputs/ml_forecast_metrics.csv)。
- `retrain_v2_preliminary/`是预备版本，不用于最终结果。读取已有结果无需重新训练。

## 已做的分析

| 模块 | 已完成内容 |
|---|---|
| 数据工程 | 8张CSV质量检查、主键/缺失/重复/日期处理、关联质量、订单与商品两种粒度、避免重复累计金额、数据字典 |
| 销售 | 商品销售额/运费/支付额分开统计，订单数、客单价、月度趋势、产品/类别/卖家/地区排名及时期比较 |
| 客户 | 真实客户标识、RFM与规则分组、复购率、90天复购与首单配送/评分的描述性关联 |
| 配送与满意度 | 配送时长、准时/延误、评分分布、类别差评率、配送与评分关系、评论覆盖率 |
| 异常 | 历史滚动中位数与MAD检测月销售、订单数、客单价异常 |
| 预测 | 月度简单基线；日销售滞后/滚动/日历特征，随机森林/XGBoost，按时间验证及7天递归预测 |
| 文本情感 | 逻辑回归、线性SVM、MLP、TextCNN、GRU；初始化/学习率调优、SVM特征/C/权重搜索、早停对照 |
| 人工复核与V2 | 中性边界调优，24条双语样本，人工判断核对，方向/强度分开，按V2重训5模型 |
| 统计补强 | 完整随访队列30/60/90天复购及区间，州/品类MAD与环比金额分解，满意度分层/分母/区间，预测跨度及月份/星期误差、日历覆盖和1–7天验证残差区间 |

## 按“项目完成度”复现补强

从项目根目录运行（使用已准备的数据与预测，无需重训）：

```bash
traditional_analysis/.venv/bin/python traditional_analysis/run_supplement.py
```

输出到 `outputs/supplement/`：9张分析CSV、中文报告、证据JSON、150条历史测试评论的双人盲审填写表及抽样来源记录。看板“项目完成度 → 传统分析补强结果”展示报告、队列曲线、全部分析表和下载。新结果是全局离线分析，不随侧栏筛选变化。

业务窗口沿用 `outputs/ml_forecast_config.csv`（当前2017-01-01至2018-07-31），识别队列首购使用截止日前全部历史；检查日销售与订单商品额口径一致后才生成。异常评分要求当月与前6个月每月至少30单；不能评分不等于正常。满意度区间为Wilson95%，小样本及缺评明确列出。预测区间只对验证过的1–7天提供，报告经验覆盖与宽度；8–28天留空，不能宣称覆盖保证。

`sentiment_blind_audit.csv`隐藏星级/预测，预留两位标注者、裁决、强度、混合/不确定和备注字段，重跑不覆盖。方向填写 `positive / neutral / negative`，无法判断时留空并说明原因，采用[现有V2边界规范](outputs/annotation_schema_v2/annotation_guide_zh.md)。这是已反复评估测试集的回顾盲审，禁止加入训练，不能充当独立金标准。真正独立评估需另外采集未参与既有实验的新评论并进行真实双人标注；未完成前不输出人工准确率或一致性指标。

## 当前结果口径与范围

- V2重训使用22条人工方向、修正14条原评分目标，并剔除2条待定评论；其余27891条训练记录仍是评分弱标签。
- 测试集仍为6988条原评分弱标签，不是全量V2人工情感金标准。强度目前是人工标注字段，没有训练强度预测器。
- 最新V2标准SVM准确率82.96%、宏F1=0.6630；中性调整SVM 82.27%/0.6771；MLP 78.89%/0.6701；CNN 77.96%/0.6524；GRU 77.69%/0.6616。
- 日销售预测测试WAPE：XGBoost约19.17%、随机森林20.45%；这是历史窗口回溯实验。
- 没有完整成本数据，因此没有计算真实利润；未做因果识别或可靠的客户流失预测。共享函数与看板支持价格/假设销量的算术情景，尚无价格弹性估计。

## 文件夹结构

```text
traditional_analysis/
├── 01_... 至 10_...ipynb    分析过程与结果阅读入口
├── run_*.py                 各阶段可执行入口
├── olist_analysis/          可复用分析与模型代码
├── data/                    原始数据、压缩包及来源记录
├── outputs/                 结果表、图表、模型与历史实验
├── tests/                   数据/模型/标注回归检查
├── requirements.txt         依赖版本
└── .venv/                   本地Python运行环境（不属分析源码）
```

## Notebook逐文件说明

| 文件 | 用途 |
|---|---|
| [01_data_preparation.ipynb](01_data_preparation.ipynb) | 读取8张表、质量检查、清洗、构建订单/商品两种粒度，并核对关联没有重复累计金额。 |
| [02_business_analysis.ipynb](02_business_analysis.ipynb) | 销售趋势、类别/产品/地区比较，客户RFM和复购，配送时长与评分关系。 |
| [03_advanced_analysis.ipynb](03_advanced_analysis.ipynb) | 异常检测、月度预测基线、早期情感分类结果与完整管线报告。 |
| [04_model_comparison.ipynb](04_model_comparison.ipynb) | 原始模型对比：逻辑回归/SVM/MLP/TextCNN/GRU；日销售随机森林/XGBoost预测。属于历史基线。 |
| [05_sentiment_tuning.ipynb](05_sentiment_tuning.ipynb) | 18组初始化/学习率实验、早停、验证集选参及重训对比。 |
| [06_svm_earlystop.ipynb](06_svm_earlystop.ipynb) | 24组线性SVM特征/C/权重搜索，以及CNN/GRU更宽松的早停对照。 |
| [07_neutral_review.ipynb](07_neutral_review.ipynb) | 中性权重/分数边界调优、24条双语评论复核、全部3星样本及最终V2方向/强度字段。 |
| [08_manual_review_audit.ipynb](08_manual_review_audit.ipynb) | V1人工判断核对：22条已标注、8处目标更正、不同边界口径和重训对照。保留历史V1定义。 |
| [09_retrain_v2.ipynb](09_retrain_v2.ipynb) | 最新V2重训：22条有效人工方向、14处目标更正、剔除2条待定评论，比较5个固定模型。 |
| [10_analysis_supplement.ipynb](10_analysis_supplement.ipynb) | 按完成度建议复现补强并阅读队列、异常、满意度、预测结果及证据。 |

## 运行入口与环境文件

| 文件 | 用途 |
|---|---|
| [.gitignore](.gitignore) | 排除虚拟环境、缓存、原始数据和生成结果，避免提交大文件。 |
| [README.md](README.md) | 项目总说明、本文件导航、运行命令和各阶段方法说明。 |
| [finalize_sentiment_annotations.py](finalize_sentiment_annotations.py) | 为人工复核CSV增加V2方向/强度/混合标记，备份原CSV，生成规范与阅读页；不训练模型。 |
| [requirements.txt](requirements.txt) | Python依赖及Intel Mac兼容版本约束。 |
| [run_analysis.py](run_analysis.py) | 完整传统分析入口；生成基础业务分析、异常、预测和最初情感模型比较，写入outputs根目录；不自动运行后续专项实验。 |
| [run_supplement.py](run_supplement.py) | 读取已有清洗表/预测结果，补充统计、中文报告、结构化证据和保留人工填写的盲审样本；不重训模型。 |
| [run_manual_audit.py](run_manual_audit.py) | 读取中文人工判断，按历史V1主标签核对预测、修正派生训练目标并复评；不自动使用V2结构化列。 |
| [run_neutral_review.py](run_neutral_review.py) | 运行35组中性权重/分数补偿组合并抽样复核；--render-only只刷新辅助译文阅读页。 |
| [run_retrain_v2.py](run_retrain_v2.py) | 按manual_polarity_v2重训两个SVM分支、MLP、CNN、GRU；排除待定项，结果写outputs/retrain_v2/。 |
| [run_sentiment_tuning.py](run_sentiment_tuning.py) | 运行18组初始化/学习率调参，结果写outputs/tuning/。 |
| [run_svm_earlystop.py](run_svm_earlystop.py) | 运行24组线性SVM搜索与宽松早停对照，结果写outputs/svm_earlystop/；也刷新SVM搜索图。 |
| [setup_xgboost_macos.py](setup_xgboost_macos.py) | Intel Mac环境修复辅助脚本：配置项目虚拟环境的XGBoost OpenMP依赖路径；不是分析代码。 |

## olist_analysis：算法和处理代码

| 文件 | 用途 |
|---|---|
| [__init__.py](olist_analysis/__init__.py) | 将olist_analysis定义为可导入的Python包。 |
| [business_metrics.py](olist_analysis/business_metrics.py) | 共享统计函数：筛选、销售指标、RFM、排名、时期比较和算术情景，无界面或Agent依赖。 |
| [analysis.py](olist_analysis/analysis.py) | 可复用业务函数：销售汇总、时期/地区/产品比较、RFM、满意度与配送、月度序列、MAD异常、月度预测基线和90天复购关联。 |
| [supplement.py](olist_analysis/supplement.py) | 队列删失控制、分层MAD/金额分解/占比变化、Wilson区间、冻结验证残差区间、时间分层误差与日历覆盖。 |
| [annotation_schema.py](olist_analysis/annotation_schema.py) | V2人工标注结构：方向与强度分离，混合/不确定标记，原表备份、字段升级和中文规范/阅读页。 |
| [data.py](olist_analysis/data.py) | CSV加载、字段/主键检查、日期数值转换、缺失/重复/关联质量检查；汇总支付、选择评价，构建订单和商品表；含中文字段说明。 |
| [forecasting.py](olist_analysis/forecasting.py) | 日销售滞后/滚动/日历特征，随机森林和XGBoost，7天递归预测、滚动验证与测试、模型保存。 |
| [manual_audit.py](olist_analysis/manual_audit.py) | 中文人工判断的V1映射、主/次标签和明确样本三种核对口径、人工目标更正、固定测试复评。 |
| [neutral_review.py](olist_analysis/neutral_review.py) | 中性权重与边界搜索、验证约束选择、3星评论导出、24条分组样本、中文辅助阅读页。 |
| [neutral_rules.py](olist_analysis/neutral_rules.py) | 中性类别分数补偿规则；按类别名称定位中性列，分数不是概率。 |
| [pipeline.py](olist_analysis/pipeline.py) | 连接各基础分析模块，导出CSV、图表与中文总报告；是run_analysis.py的核心管线。 |
| [retrain_v2.py](olist_analysis/retrain_v2.py) | 校验V2人工方向、阻止测试标签进入训练、剔除待定项、更新训练目标、重训5模型并保留标签来源。 |
| [sentiment.py](olist_analysis/sentiment.py) | 评论预处理、按日期拆分、TF-IDF/逻辑回归/线性SVM/MLP，统一模型对比和predict_sentiment_bundle推理入口。 |
| [svm_earlystop.py](olist_analysis/svm_earlystop.py) | 词级/字符级/组合TF-IDF，24组线性SVM搜索，以及更宽松的CNN/GRU观察、固定测试对照。 |
| [textcnn.py](olist_analysis/textcnn.py) | TextCNN、分词/词表/编码、共享序列训练、初始化、学习率调度、早停和恢复期、检查点与预测。 |
| [textrnn.py](olist_analysis/textrnn.py) | 小型单层GRU（RNN变体），打包有效序列排除填充词，复用训练和保存接口。 |
| [tuning.py](olist_analysis/tuning.py) | 18组初始化/学习率计划、MLP逐轮训练、验证选参、学习率回放、版本指纹和专项调参报告。 |

## tests：检查文件

| 文件 | 用途 |
|---|---|
| [test_analysis.py](tests/test_analysis.py) | 订单多对多连接不重复累计、配送日期、RFM真实客户标识、时期比较和月度边界等回归检查。 |
| [test_supplement.py](tests/test_supplement.py) | 不完整队列隐藏、未来数据隔离、品类去重及缺评分母、异常历史基期/样本门槛/金额守恒、区间不使用测试目标和时间顺序检查。 |
| [test_annotation_schema.py](tests/test_annotation_schema.py) | 弱情感方向与中性分开、未说明强度不猜测、原字段和精确备份保护。 |
| [test_earlystop.py](tests/test_earlystop.py) | 最少观察轮数、耐心和学习率下调后的恢复期规则。 |
| [test_manual_audit.py](tests/test_manual_audit.py) | 中文主/次标签不被静默改写、留空/边界项的统计分母、CSV换行兼容。 |
| [test_models.py](tests/test_models.py) | 预测特征/递归预测无未来信息泄漏，以及文本去重和时间拆分检查。 |
| [test_neutral_review.py](tests/test_neutral_review.py) | 中性分数补偿、零偏置兼容、验证约束和刷新译文时保留人工备注。 |
| [test_retrain_v2.py](tests/test_retrain_v2.py) | 显式采用V2方向、强度待确认仍可训方向、剔除待定项、阻止测试ID泄漏和非法标签。 |
| [test_textcnn.py](tests/test_textcnn.py) | CNN词表未知词、填充不改变预测、训练与检查点重载。 |
| [test_textrnn.py](tests/test_textrnn.py) | GRU填充/批次排序不改变预测、检查点重载和恢复验证最佳轮。 |
| [test_tuning.py](tests/test_tuning.py) | 自定义初始化、循环门正交性质、学习率回放、MLP恢复最佳轮。 |

## data：数据文件

| 文件 | 用途 |
|---|---|
| [olist.zip](data/olist.zip) | 下载的原始Olist压缩包；分析实际读取raw中的8张表。 |
| [source_manifest.json](data/source_manifest.json) | 原始数据来源、下载日期、文件大小和SHA-256校验记录。 |

### data/raw：实际读取的原始表

| 文件 | 用途 |
|---|---|
| [.gitkeep](data/raw/.gitkeep) | 原始数据目录的Git占位文件，无分析计算作用。 |
| [olist_customers_dataset.csv](data/raw/olist_customers_dataset.csv) | 订单客户记录ID、真实客户标识、城市/州/邮编。 |
| [olist_order_items_dataset.csv](data/raw/olist_order_items_dataset.csv) | 订单商品行、产品/卖家ID、商品价格和运费。 |
| [olist_order_payments_dataset.csv](data/raw/olist_order_payments_dataset.csv) | 订单支付记录、方式、分期数和金额。 |
| [olist_order_reviews_dataset.csv](data/raw/olist_order_reviews_dataset.csv) | 客户评分、评论正文/标题及评价日期。 |
| [olist_orders_dataset.csv](data/raw/olist_orders_dataset.csv) | 订单ID、状态和下单/审批/配送相关日期。 |
| [olist_products_dataset.csv](data/raw/olist_products_dataset.csv) | 产品ID、类别、描述长度、图片数和尺寸重量。 |
| [olist_sellers_dataset.csv](data/raw/olist_sellers_dataset.csv) | 卖家ID、城市/州/邮编。 |
| [product_category_name_translation.csv](data/raw/product_category_name_translation.csv) | 葡萄牙语类别名到英语类别名的映射。 |

## outputs：基础结果逐文件说明

| 文件 | 用途 |
|---|---|
| [anomalies.csv](outputs/anomalies.csv) | 月度销售额、订单数、客单价的历史中位数/MAD分数与异常标记。 |
| [category_sales.csv](outputs/category_sales.csv) | 产品类别销售额、商品数、订单数和平均商品价格。 |
| [category_satisfaction.csv](outputs/category_satisfaction.csv) | 按订单-类别去重的评价数量、平均评分、差评率与配送延误率。 |
| [comment_coverage.csv](outputs/comment_coverage.csv) | 有文本评论的订单数量与覆盖比例。 |
| [comments_for_sentiment.csv](outputs/comments_for_sentiment.csv) | 可用于文本分析的原始评论及订单评分明细。 |
| [customer_segments.csv](outputs/customer_segments.csv) | RFM规则分组后的客户数量、最近购买、频次和金额概况。 |
| [customer_summary.csv](outputs/customer_summary.csv) | 客户总数、复购客户数、观察期复购率与观察日。 |
| [daily_sales.csv](outputs/daily_sales.csv) | 预测实验使用的按日商品销售额序列。 |
| [data_dictionary.csv](outputs/data_dictionary.csv) | 原始表字段的中文含义、类型与非空数量。 |
| [data_quality.csv](outputs/data_quality.csv) | 缺失、重复、非法日期/数值、关联缺失和销售排除数量等检查结果。 |
| [delivery_satisfaction.csv](outputs/delivery_satisfaction.csv) | 准时/延误订单的配送时长与评分比较。 |
| [forecast.csv](outputs/forecast.csv) | 月度最近3个月均值基线的后续3个月预测。 |
| [forecast_backtest.csv](outputs/forecast_backtest.csv) | 月度上月值/3月均值/线性趋势的逐月向前预测明细。 |
| [forecast_metrics.csv](outputs/forecast_metrics.csv) | 月度基线的MAE、RMSE和WAPE。 |
| [items_prepared.csv](outputs/items_prepared.csv) | 清洗关联后的商品粒度表，一行一订单商品。 |
| [loyalty_associations.csv](outputs/loyalty_associations.csv) | 有足够90天观察期客户的首单配送/评分与复购率关联。 |
| [ml_forecast.csv](outputs/ml_forecast.csv) | 各日级模型以历史截止日为起点的28天预测，并标记验证选中模型。 |
| [ml_forecast_backtest.csv](outputs/ml_forecast_backtest.csv) | 日级模型每个预测原点、训练截止日、跨度、实际值与预测误差。 |
| [ml_forecast_config.csv](outputs/ml_forecast_config.csv) | 日级窗口、28天验证/56天测试、7天递归跨度和选中模型配置。 |
| [ml_forecast_feature_importance.csv](outputs/ml_forecast_feature_importance.csv) | 随机森林/XGBoost的特征重要性，不代表因果。 |
| [ml_forecast_metrics.csv](outputs/ml_forecast_metrics.csv) | 日级预测验证/测试的MAE、RMSE、WAPE及用时。 |
| [monthly_sales.csv](outputs/monthly_sales.csv) | 按月汇总的订单数、商品金额、运费和客单价。 |
| [monthly_series.csv](outputs/monthly_series.csv) | 完整月度网格、销售/订单/客单价和边界/建模排除标记。 |
| [orders_prepared.csv](outputs/orders_prepared.csv) | 订单粒度主表，一行一订单；含汇总商品/支付、选定评价、配送及有效性标记。 |
| [payment_methods.csv](outputs/payment_methods.csv) | 按支付方式统计支付金额、记录数及涉及订单数。 |
| [period_comparison_category.csv](outputs/period_comparison_category.csv) | 两个指定月份/时期各类别的销售变化与日均指标。 |
| [period_comparison_customer_state.csv](outputs/period_comparison_customer_state.csv) | 两个指定月份/时期各州的销售变化与日均指标。 |
| [product_sales.csv](outputs/product_sales.csv) | 单个产品的销售额、商品数、订单数与平均价格排名。 |
| [regional_sales.csv](outputs/regional_sales.csv) | 客户所在州的销售额、订单量与客单价比较。 |
| [report_zh.md](outputs/report_zh.md) | 基础完整管线的中文总报告；其中情感结果是早期基线，不是最新V2。 |
| [review_distribution.csv](outputs/review_distribution.csv) | 订单评分1～5分的数量分布。 |
| [rfm_customers.csv](outputs/rfm_customers.csv) | 逐客户R/F/M、最近购买、观察日和规则分组。 |
| [sales_summary.csv](outputs/sales_summary.csv) | 整体有效订单、商品销售额、运费、支付额、客单价和日期范围。 |
| [seller_sales.csv](outputs/seller_sales.csv) | 卖家销售额、商品数与订单数等表现。 |
| [sentiment_baseline.csv](outputs/sentiment_baseline.csv) | 早期情感实验的划分规模、日期、验证选中模型和多数类基线。 |
| [sentiment_confusion.csv](outputs/sentiment_confusion.csv) | 早期各情感模型的测试混淆矩阵。 |
| [sentiment_gru_config.csv](outputs/sentiment_gru_config.csv) | 早期GRU的词表/维度/轮数/参数量配置。 |
| [sentiment_gru_history.csv](outputs/sentiment_gru_history.csv) | 早期GRU验证及重训的逐轮损失、F1和用时。 |
| [sentiment_metrics.csv](outputs/sentiment_metrics.csv) | 早期各情感模型的每类精确率/召回率/F1和支持数。 |
| [sentiment_model_comparison.csv](outputs/sentiment_model_comparison.csv) | 早期模型的测试准确率、各类平均F1、训练用时与选中标记。 |
| [sentiment_test_predictions.csv](outputs/sentiment_test_predictions.csv) | 早期各模型对相同测试评论的逐条预测。 |
| [sentiment_textcnn_config.csv](outputs/sentiment_textcnn_config.csv) | 早期TextCNN配置、词表大小、选中轮数和参数量。 |
| [sentiment_textcnn_history.csv](outputs/sentiment_textcnn_history.csv) | 早期TextCNN验证及重训过程。 |
| [sentiment_validation.csv](outputs/sentiment_validation.csv) | 早期模型的验证集得分，用于当时的模型选择。 |

### outputs/figures

基础业务、预测与早期情感分类图表。

| 文件 | 用途 |
|---|---|
| [category_sales.png](outputs/figures/category_sales.png) | 销售额最高的15个类别图。 |
| [delivery_satisfaction.png](outputs/figures/delivery_satisfaction.png) | 准时与延误组的平均评分图。 |
| [forecast.png](outputs/figures/forecast.png) | 月度最近3个月均值预测图。 |
| [ml_forecast_comparison.png](outputs/figures/ml_forecast_comparison.png) | 日级预测模型测试WAPE对比，越低越好。 |
| [ml_forecast_test.png](outputs/figures/ml_forecast_test.png) | 日级预测各模型与真实销售的固定测试期折线对比。 |
| [monthly_series.png](outputs/figures/monthly_series.png) | 完整月度销售趋势，包含边界月份，不能把尾部零值当作真实业务崩跌。 |
| [regional_sales.png](outputs/figures/regional_sales.png) | 按州的销售额图。 |
| [review_distribution.png](outputs/figures/review_distribution.png) | 1～5星订单评分分布图。 |
| [sentiment_comparison.png](outputs/figures/sentiment_comparison.png) | 早期情感模型的测试宏F1对比。 |
| [sentiment_gru_training.png](outputs/figures/sentiment_gru_training.png) | 早期GRU损失和验证F1曲线。 |
| [sentiment_textcnn_training.png](outputs/figures/sentiment_textcnn_training.png) | 早期TextCNN损失和验证F1曲线。 |

### outputs/models

基础管线模型。forecast_selected是销售预测；这里的情感模型是早期版本。

| 文件 | 用途 |
|---|---|
| [forecast_selected.joblib](outputs/models/forecast_selected.joblib) | 验证选中的日级XGBoost预测模型、训练历史与特征配置，用于递归预测。 |
| [sentiment_gru.pt](outputs/models/sentiment_gru.pt) | 本阶段CNN/GRU最终权重、词表、结构配置与选中轮数；不包含强度分类器。 |
| [sentiment_selected.joblib](outputs/models/sentiment_selected.joblib) | 本阶段（models）的选中/固定导出情感模型入口；不同目录代表不同历史版本。 |
| [sentiment_textcnn.pt](outputs/models/sentiment_textcnn.pt) | 本阶段CNN/GRU最终权重、词表、结构配置与选中轮数；不包含强度分类器。 |

### outputs/tuning

18组初始化/学习率调参结果。

| 文件 | 用途 |
|---|---|
| [class_metrics.csv](outputs/tuning/class_metrics.csv) | 该轮模型在固定评分标签测试集上的逐类Precision/Recall/F1/support。 |
| [completion.json](outputs/tuning/completion.json) | 本轮完成标记与简要结果元数据。 |
| [confusion.csv](outputs/tuning/confusion.csv) | 该轮模型在固定测试集上的混淆矩阵。 |
| [figures/before_after.png](outputs/tuning/figures/before_after.png) | 初始化/学习率调优前后各模型测试宏F1对比。 |
| [figures/selected_training.png](outputs/tuning/figures/selected_training.png) | 调优选中配置的验证F1与学习率路径。 |
| [manifest.json](outputs/tuning/manifest.json) | 本轮输入/版本/参数/数据或代码指纹及追溯信息；具体字段随实验阶段不同。 |
| [models/01_textcnn.pt](outputs/tuning/models/01_textcnn.pt) | 调参第01号textcnn候选的验证阶段模型；不是最终重训模型。 |
| [models/02_textcnn.pt](outputs/tuning/models/02_textcnn.pt) | 调参第02号textcnn候选的验证阶段模型；不是最终重训模型。 |
| [models/03_textcnn.pt](outputs/tuning/models/03_textcnn.pt) | 调参第03号textcnn候选的验证阶段模型；不是最终重训模型。 |
| [models/04_textcnn.pt](outputs/tuning/models/04_textcnn.pt) | 调参第04号textcnn候选的验证阶段模型；不是最终重训模型。 |
| [models/05_textcnn.pt](outputs/tuning/models/05_textcnn.pt) | 调参第05号textcnn候选的验证阶段模型；不是最终重训模型。 |
| [models/06_textcnn.pt](outputs/tuning/models/06_textcnn.pt) | 调参第06号textcnn候选的验证阶段模型；不是最终重训模型。 |
| [models/07_gru.pt](outputs/tuning/models/07_gru.pt) | 调参第07号gru候选的验证阶段模型；不是最终重训模型。 |
| [models/08_gru.pt](outputs/tuning/models/08_gru.pt) | 调参第08号gru候选的验证阶段模型；不是最终重训模型。 |
| [models/09_gru.pt](outputs/tuning/models/09_gru.pt) | 调参第09号gru候选的验证阶段模型；不是最终重训模型。 |
| [models/10_gru.pt](outputs/tuning/models/10_gru.pt) | 调参第10号gru候选的验证阶段模型；不是最终重训模型。 |
| [models/11_gru.pt](outputs/tuning/models/11_gru.pt) | 调参第11号gru候选的验证阶段模型；不是最终重训模型。 |
| [models/12_gru.pt](outputs/tuning/models/12_gru.pt) | 调参第12号gru候选的验证阶段模型；不是最终重训模型。 |
| [models/13_mlp.joblib](outputs/tuning/models/13_mlp.joblib) | 调参第13号mlp候选的验证阶段模型；不是最终重训模型。 |
| [models/14_mlp.joblib](outputs/tuning/models/14_mlp.joblib) | 调参第14号mlp候选的验证阶段模型；不是最终重训模型。 |
| [models/15_mlp.joblib](outputs/tuning/models/15_mlp.joblib) | 调参第15号mlp候选的验证阶段模型；不是最终重训模型。 |
| [models/16_mlp.joblib](outputs/tuning/models/16_mlp.joblib) | 调参第16号mlp候选的验证阶段模型；不是最终重训模型。 |
| [models/17_mlp.joblib](outputs/tuning/models/17_mlp.joblib) | 调参第17号mlp候选的验证阶段模型；不是最终重训模型。 |
| [models/18_mlp.joblib](outputs/tuning/models/18_mlp.joblib) | 调参第18号mlp候选的验证阶段模型；不是最终重训模型。 |
| [models/gru_tuned.pt](outputs/tuning/models/gru_tuned.pt) | 本阶段CNN/GRU最终权重、词表、结构配置与选中轮数；不包含强度分类器。 |
| [models/logistic_regression.joblib](outputs/tuning/models/logistic_regression.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/mlp.joblib](outputs/tuning/models/mlp.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/sentiment_selected.joblib](outputs/tuning/models/sentiment_selected.joblib) | 本阶段（tuning）的选中/固定导出情感模型入口；不同目录代表不同历史版本。 |
| [models/textcnn_tuned.pt](outputs/tuning/models/textcnn_tuned.pt) | 本阶段CNN/GRU最终权重、词表、结构配置与选中轮数；不包含强度分类器。 |
| [refit_history.csv](outputs/tuning/refit_history.csv) | 参数确定后最终重训的逐轮记录。 |
| [report_zh.md](outputs/tuning/report_zh.md) | 该实验阶段的中文方法、结果、限制和输出说明。 |
| [selected_configs.json](outputs/tuning/selected_configs.json) | 读取本轮测试分数前锁定的模型、配置、轮数或学习率路径。 |
| [test_comparison.csv](outputs/tuning/test_comparison.csv) | 该轮与历史参照在同一评分标签测试集上的指标对照。 |
| [test_predictions.csv](outputs/tuning/test_predictions.csv) | 该轮固定测试评论的逐条预测、原评分标签和模型/规则名称。 |
| [trial_history.csv](outputs/tuning/trial_history.csv) | 全部18次候选实验的逐轮损失、验证F1与学习率。 |
| [trials.csv](outputs/tuning/trials.csv) | 18组初始化/学习率候选的验证分数、配置JSON、最佳轮数与用时。 |
| [validation_summary.csv](outputs/tuning/validation_summary.csv) | 该轮候选模型/配置的验证集汇总与选中标记。 |

### outputs/svm_earlystop

24组SVM搜索和CNN/GRU宽松早停对照。

| 文件 | 用途 |
|---|---|
| [class_metrics.csv](outputs/svm_earlystop/class_metrics.csv) | 该轮模型在固定评分标签测试集上的逐类Precision/Recall/F1/support。 |
| [completion.json](outputs/svm_earlystop/completion.json) | 本轮完成标记与简要结果元数据。 |
| [confusion.csv](outputs/svm_earlystop/confusion.csv) | 该轮模型在固定测试集上的混淆矩阵。 |
| [figures/long_observation.png](outputs/svm_earlystop/figures/long_observation.png) | CNN/GRU各观察17轮的完整F1/LR曲线及最佳检查点。 |
| [figures/svm_search.png](outputs/svm_earlystop/figures/svm_search.png) | 24组SVM验证宏F1网格，按是否使用平衡权重分图。 |
| [manifest.json](outputs/svm_earlystop/manifest.json) | 本轮输入/版本/参数/数据或代码指纹及追溯信息；具体字段随实验阶段不同。 |
| [models/gru.joblib](outputs/svm_earlystop/models/gru.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/gru_long.pt](outputs/svm_earlystop/models/gru_long.pt) | 本阶段CNN/GRU最终权重、词表、结构配置与选中轮数；不包含强度分类器。 |
| [models/gru_validation.pt](outputs/svm_earlystop/models/gru_validation.pt) | 仅验证阶段的神经网络最佳检查点，含词表和配置；非最终80%数据重训模型。 |
| [models/linear_svm.joblib](outputs/svm_earlystop/models/linear_svm.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/logistic_regression.joblib](outputs/svm_earlystop/models/logistic_regression.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/mlp_previous.joblib](outputs/svm_earlystop/models/mlp_previous.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/sentiment_selected.joblib](outputs/svm_earlystop/models/sentiment_selected.joblib) | 本阶段（svm_earlystop）的选中/固定导出情感模型入口；不同目录代表不同历史版本。 |
| [models/textcnn.joblib](outputs/svm_earlystop/models/textcnn.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/textcnn_long.pt](outputs/svm_earlystop/models/textcnn_long.pt) | 本阶段CNN/GRU最终权重、词表、结构配置与选中轮数；不包含强度分类器。 |
| [models/textcnn_validation.pt](outputs/svm_earlystop/models/textcnn_validation.pt) | 仅验证阶段的神经网络最佳检查点，含词表和配置；非最终80%数据重训模型。 |
| [neural_history.csv](outputs/svm_earlystop/neural_history.csv) | 宽松早停每轮验证F1、学习率、不改善轮数和最近降学习率位置。 |
| [neural_validation.csv](outputs/svm_earlystop/neural_validation.csv) | CNN/GRU宽松早停的验证结果、实际观察轮数与最佳轮。 |
| [refit_history.csv](outputs/svm_earlystop/refit_history.csv) | 参数确定后最终重训的逐轮记录。 |
| [report_zh.md](outputs/svm_earlystop/report_zh.md) | 该实验阶段的中文方法、结果、限制和输出说明。 |
| [selected_configs.json](outputs/svm_earlystop/selected_configs.json) | 读取本轮测试分数前锁定的模型、配置、轮数或学习率路径。 |
| [svm_trials.csv](outputs/svm_earlystop/svm_trials.csv) | 24组线性SVM特征/C/类别权重的验证分数、维度、收敛与用时。 |
| [test_comparison.csv](outputs/svm_earlystop/test_comparison.csv) | 该轮与历史参照在同一评分标签测试集上的指标对照。 |
| [test_predictions.csv](outputs/svm_earlystop/test_predictions.csv) | 该轮固定测试评论的逐条预测、原评分标签和模型/规则名称。 |
| [validation_summary.csv](outputs/svm_earlystop/validation_summary.csv) | 该轮候选模型/配置的验证集汇总与选中标记。 |

### outputs/neutral_review

35组中性边界/权重实验、评论样本与当前人工标注主表。

| 文件 | 用途 |
|---|---|
| [all_three_star_reviews.csv](outputs/neutral_review/all_three_star_reviews.csv) | 实验评论中全部3192条3星记录，标记训练/验证/测试，附人工复核空栏。 |
| [class_metrics.csv](outputs/neutral_review/class_metrics.csv) | 该轮模型在固定评分标签测试集上的逐类Precision/Recall/F1/support。 |
| [completion.json](outputs/neutral_review/completion.json) | 本轮完成标记与简要结果元数据。 |
| [confusion.csv](outputs/neutral_review/confusion.csv) | 该轮模型在固定测试集上的混淆矩阵。 |
| [manifest.json](outputs/neutral_review/manifest.json) | 本轮输入/版本/参数/数据或代码指纹及追溯信息；具体字段随实验阶段不同。 |
| [models/baseline.joblib](outputs/neutral_review/models/baseline.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/macro_balanced.joblib](outputs/neutral_review/models/macro_balanced.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/neutral_focused.joblib](outputs/neutral_review/models/neutral_focused.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/sentiment_selected.joblib](outputs/neutral_review/models/sentiment_selected.joblib) | 本阶段（neutral_review）的选中/固定导出情感模型入口；不同目录代表不同历史版本。 |
| [neutral_samples_zh.md](outputs/neutral_review/neutral_samples_zh.md) | 早期24条样本阅读页；最新V2阅读页在annotation_schema_v2目录。 |
| [neutral_tradeoff.png](outputs/neutral_review/neutral_tradeoff.png) | 中性精确率与召回率的验证权衡，颜色表示分数偏置。 |
| [report_zh.md](outputs/neutral_review/report_zh.md) | 该实验阶段的中文方法、结果、限制和输出说明。 |
| [review_samples.csv](outputs/neutral_review/review_samples.csv) | 人工标注主表：24条评论、译文、原/新预测、你的判断与备注，以及新增V2方向/强度列。可编辑主表。 |
| [review_translations_zh.json](outputs/neutral_review/review_translations_zh.json) | 按order_id索引的24条中文参考译文；不作为模型输入或情感真值。 |
| [selected_rules.json](outputs/neutral_review/selected_rules.json) | 中性权重乘数和分数补偿值的冻结选择，含基线/宏F1优先/中性优先。 |
| [test_comparison.csv](outputs/neutral_review/test_comparison.csv) | 该轮与历史参照在同一评分标签测试集上的指标对照。 |
| [test_predictions.csv](outputs/neutral_review/test_predictions.csv) | 该轮固定测试评论的逐条预测、原评分标签和模型/规则名称。 |
| [validation_grid.csv](outputs/neutral_review/validation_grid.csv) | 35组中性权重/分数补偿的验证表现及全局指标约束是否通过。 |
| [validation_neutral_cases.csv](outputs/neutral_review/validation_neutral_cases.csv) | 验证集中弱标签为中性或原/新规则判中性的全部相关评论及分数。 |

### outputs/manual_review_audit

V1人工复核和8处训练目标更正，保留历史主标签口径。

| 文件 | 用途 |
|---|---|
| [applied_label_changes.csv](outputs/manual_review_audit/applied_label_changes.csv) | V1实际应用的8处派生训练目标更正。 |
| [completion.json](outputs/manual_review_audit/completion.json) | 本轮完成标记与简要结果元数据。 |
| [fixed_test_comparison.csv](outputs/manual_review_audit/fixed_test_comparison.csv) | 加入8处V1目标更正前后，两个SVM在固定评分测试上的对照。 |
| [manifest.json](outputs/manual_review_audit/manifest.json) | 本轮输入/版本/参数/数据或代码指纹及追溯信息；具体字段随实验阶段不同。 |
| [manual_class_metrics.csv](outputs/manual_review_audit/manual_class_metrics.csv) | 仅人工小样本上的V1逐类指标，非独立泛化成绩。 |
| [manual_prediction_comparison.csv](outputs/manual_review_audit/manual_prediction_comparison.csv) | V1逐条人工判断、旧预测是否符合，以及改善/退步/不变。 |
| [manual_sample_metrics.csv](outputs/manual_review_audit/manual_sample_metrics.csv) | V1人工判断下，主标签/明确标签/允许主次标签三种口径的原预测符合度。 |
| [models/baseline.joblib](outputs/manual_review_audit/models/baseline.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/neutral_focused.joblib](outputs/manual_review_audit/models/neutral_focused.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [normalized_annotations.csv](outputs/manual_review_audit/normalized_annotations.csv) | V1标注快照：原中文判断、主/次标签、边界信息与标签差异。 |
| [report_zh.md](outputs/manual_review_audit/report_zh.md) | 该实验阶段的中文方法、结果、限制和输出说明。 |
| [test_class_metrics.csv](outputs/manual_review_audit/test_class_metrics.csv) | V1重训后两个SVM在固定评分测试的逐类指标。 |
| [test_confusion.csv](outputs/manual_review_audit/test_confusion.csv) | V1重训后的固定评分测试混淆矩阵。 |
| [test_predictions.csv](outputs/manual_review_audit/test_predictions.csv) | 该轮固定测试评论的逐条预测、原评分标签和模型/规则名称。 |

### outputs/annotation_schema_v2

V2方向/强度规范、人工表升级备份及阅读视图；不是训练结果。

| 文件 | 用途 |
|---|---|
| [annotation_guide_zh.md](outputs/annotation_schema_v2/annotation_guide_zh.md) | V2标注规范：方向、强度、mixed/uncertain、字段枚举与不猜测强度的规则。 |
| [manifest.json](outputs/annotation_schema_v2/manifest.json) | V2表结构升级记录、升级前/后文件哈希和条数；不是模型训练记录。 |
| [review_annotations_v2.csv](outputs/annotation_schema_v2/review_annotations_v2.csv) | V2升级时的精简标注快照；主表后续编辑不会自动同步此快照。 |
| [review_samples_before.csv](outputs/annotation_schema_v2/review_samples_before.csv) | 新增V2字段前的人工CSV精确备份，保留原始文件字节。 |
| [review_samples_reading_zh.md](outputs/annotation_schema_v2/review_samples_reading_zh.md) | 最新方向/强度规范化后的24条双语阅读卡片，保留你的原判断与备注。 |
| [summary_zh.md](outputs/annotation_schema_v2/summary_zh.md) | 新增强度字段的完成情况、待确认数量与保留范围。 |

### outputs/retrain_v2

当前最新V2重训模型与完整结果。

| 文件 | 用途 |
|---|---|
| [applied_label_changes.csv](outputs/retrain_v2/applied_label_changes.csv) | V2相对评分标签实际更正的14条记录及前后方向。 |
| [class_metrics.csv](outputs/retrain_v2/class_metrics.csv) | 该轮模型在固定评分标签测试集上的逐类Precision/Recall/F1/support。 |
| [completion.json](outputs/retrain_v2/completion.json) | 本轮完成标记与简要结果元数据。 |
| [confusion.csv](outputs/retrain_v2/confusion.csv) | 该轮模型在固定测试集上的混淆矩阵。 |
| [manifest.json](outputs/retrain_v2/manifest.json) | 本轮输入/版本/参数/数据或代码指纹及追溯信息；具体字段随实验阶段不同。 |
| [models/gru_tuned.joblib](outputs/retrain_v2/models/gru_tuned.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/gru_tuned.pt](outputs/retrain_v2/models/gru_tuned.pt) | 本阶段CNN/GRU最终权重、词表、结构配置与选中轮数；不包含强度分类器。 |
| [models/mlp_tuned.joblib](outputs/retrain_v2/models/mlp_tuned.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/sentiment_selected.joblib](outputs/retrain_v2/models/sentiment_selected.joblib) | 最新V2固定默认入口：中性调整版SVM，含特征器和中性分数规则，不是按本轮测试分数挑选。 |
| [models/svm_baseline.joblib](outputs/retrain_v2/models/svm_baseline.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/svm_neutral_adjusted.joblib](outputs/retrain_v2/models/svm_neutral_adjusted.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/textcnn_tuned.joblib](outputs/retrain_v2/models/textcnn_tuned.joblib) | 本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/textcnn_tuned.pt](outputs/retrain_v2/models/textcnn_tuned.pt) | 本阶段CNN/GRU最终权重、词表、结构配置与选中轮数；不包含强度分类器。 |
| [report_zh.md](outputs/retrain_v2/report_zh.md) | 该实验阶段的中文方法、结果、限制和输出说明。 |
| [test_comparison.csv](outputs/retrain_v2/test_comparison.csv) | 该轮与历史参照在同一评分标签测试集上的指标对照。 |
| [test_predictions.csv](outputs/retrain_v2/test_predictions.csv) | 该轮固定测试评论的逐条预测、原评分标签和模型/规则名称。 |
| [training_history.csv](outputs/retrain_v2/training_history.csv) | V2重训MLP/CNN/GRU的逐轮损失与学习率记录。 |
| [training_label_provenance.csv](outputs/retrain_v2/training_label_provenance.csv) | 27913条最终训练目标、来源（评分弱标签/人工V2）与人工强度元数据。 |
| [v2_annotations_used.csv](outputs/retrain_v2/v2_annotations_used.csv) | V2重训读取的24条标注快照，含22条采用项、2条剔除项与原因。 |
| [v2_test_metrics.csv](outputs/retrain_v2/v2_test_metrics.csv) | 最新5个V2重训模型的固定评分测试指标，含中性P/R/F1。 |

### outputs/retrain_v2_preliminary

未剔除2条待定评论的预备运行，已被最终retrain_v2替代，不作最终结论。

| 文件 | 用途 |
|---|---|
| [PRELIMINARY.txt](outputs/retrain_v2_preliminary/PRELIMINARY.txt) | 【预备运行，非最终结果】预备运行说明；这里的结果不用于最终V2结论。 |
| [applied_label_changes.csv](outputs/retrain_v2_preliminary/applied_label_changes.csv) | 【预备运行，非最终结果】V2相对评分标签实际更正的14条记录及前后方向。 |
| [class_metrics.csv](outputs/retrain_v2_preliminary/class_metrics.csv) | 【预备运行，非最终结果】该轮模型在固定评分标签测试集上的逐类Precision/Recall/F1/support。 |
| [completion.json](outputs/retrain_v2_preliminary/completion.json) | 【预备运行，非最终结果】本轮完成标记与简要结果元数据。 |
| [confusion.csv](outputs/retrain_v2_preliminary/confusion.csv) | 【预备运行，非最终结果】该轮模型在固定测试集上的混淆矩阵。 |
| [manifest.json](outputs/retrain_v2_preliminary/manifest.json) | 【预备运行，非最终结果】本轮输入/版本/参数/数据或代码指纹及追溯信息；具体字段随实验阶段不同。 |
| [models/gru_tuned.joblib](outputs/retrain_v2_preliminary/models/gru_tuned.joblib) | 【预备运行，非最终结果】本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/gru_tuned.pt](outputs/retrain_v2_preliminary/models/gru_tuned.pt) | 【预备运行，非最终结果】本阶段CNN/GRU最终权重、词表、结构配置与选中轮数；不包含强度分类器。 |
| [models/mlp_tuned.joblib](outputs/retrain_v2_preliminary/models/mlp_tuned.joblib) | 【预备运行，非最终结果】本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/sentiment_selected.joblib](outputs/retrain_v2_preliminary/models/sentiment_selected.joblib) | 【预备运行，非最终结果】预备运行的固定入口：中性调整版SVM，含特征器和中性分数规则，不是按本轮测试分数挑选。 |
| [models/svm_baseline.joblib](outputs/retrain_v2_preliminary/models/svm_baseline.joblib) | 【预备运行，非最终结果】本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/svm_neutral_adjusted.joblib](outputs/retrain_v2_preliminary/models/svm_neutral_adjusted.joblib) | 【预备运行，非最终结果】本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/textcnn_tuned.joblib](outputs/retrain_v2_preliminary/models/textcnn_tuned.joblib) | 【预备运行，非最终结果】本阶段对应文件名的模型推理包；joblib保存特征器/分类器，部分SVM还含中性决策规则，应使用统一推理函数。 |
| [models/textcnn_tuned.pt](outputs/retrain_v2_preliminary/models/textcnn_tuned.pt) | 【预备运行，非最终结果】本阶段CNN/GRU最终权重、词表、结构配置与选中轮数；不包含强度分类器。 |
| [report_zh.md](outputs/retrain_v2_preliminary/report_zh.md) | 【预备运行，非最终结果】该实验阶段的中文方法、结果、限制和输出说明。 |
| [test_comparison.csv](outputs/retrain_v2_preliminary/test_comparison.csv) | 【预备运行，非最终结果】该轮与历史参照在同一评分标签测试集上的指标对照。 |
| [test_predictions.csv](outputs/retrain_v2_preliminary/test_predictions.csv) | 【预备运行，非最终结果】该轮固定测试评论的逐条预测、原评分标签和模型/规则名称。 |
| [training_history.csv](outputs/retrain_v2_preliminary/training_history.csv) | 【预备运行，非最终结果】V2重训MLP/CNN/GRU的逐轮损失与学习率记录。 |
| [training_label_provenance.csv](outputs/retrain_v2_preliminary/training_label_provenance.csv) | 【预备运行，非最终结果】27915条预备训练目标（未剔除2条待定项）、来源（评分弱标签/人工V2）与人工强度元数据。 |
| [v2_annotations_used.csv](outputs/retrain_v2_preliminary/v2_annotations_used.csv) | 【预备运行，非最终结果】V2重训读取的24条标注快照，含22条采用项、2条剔除项与原因。 |
| [v2_test_metrics.csv](outputs/retrain_v2_preliminary/v2_test_metrics.csv) | 【预备运行，非最终结果】预备5个V2重训模型的固定评分测试指标，含中性P/R/F1。 |

## 环境与缓存怎么理解

- `.venv/`包含安装的NumPy、Pandas、Scikit-learn、PyTorch等依赖及其运行文件，不逐个作为项目分析文件解释。
- `__pycache__/`和`.pyc`是Python自动缓存；`.DS_Store`是macOS文件夹显示信息。
- `.gitignore`配置不提交这些环境/缓存及大数据输出；不是删除文件的脚本。

## 版本与使用注意

- 人工主表可以继续编辑；实验目录中的标注、指标、模型是当次快照，不会随主表编辑自动更新。
- `.joblib`一般是完整推理包，`.pt`是神经网络权重/词表/配置。不同目录代表不同版本。
- 统一推理请使用`olist_analysis.sentiment.predict_sentiment_bundle`，它会处理TF-IDF、序列模型及SVM中性分数规则。
- 新的V2默认情感包是`outputs/retrain_v2/models/sentiment_selected.joblib`；它是冻结的中性调整SVM入口，不依据本轮测试分数重新选模。
- `run_analysis.py`只复现基础阶段，不会自动执行全部后续专项脚本。保护标注/实验的脚本有防覆盖或版本指纹检查；如需重跑新版本，按下文命令指定新的输出目录。
- 以下保留各阶段的运行说明与方法记录，其中“新增”“当前”等措辞对应当时阶段；最终状态以上方导航和最新V2目录为准。

<!-- CURRENT_PROJECT_MAP_END -->

---

## 既有运行与方法说明（含历史阶段）
# Olist 传统 Python 数据分析

这里保存项目的数据准备、统计分析、RFM、配送满意度、评论分类、异常检测和轻量销售预测。无需 Ollama、CrewAI、API key 或 GPU。

## 运行

在此文件夹打开终端：

```bash
python3.11 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_analysis.py
```

如果当前 Python 已有依赖，也可以直接 `python3 run_analysis.py`。模型比较需要 requirements.txt 中全部依赖，包含 scikit-learn 和 XGBoost。

数据来源：[Olist 官方 Kaggle 页面](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)。将以下8个CSV直接放入 `data/raw/`，不要改名：

- olist_orders_dataset.csv
- olist_order_items_dataset.csv
- olist_customers_dataset.csv
- olist_products_dataset.csv
- olist_sellers_dataset.csv
- olist_order_payments_dataset.csv
- olist_order_reviews_dataset.csv
- product_category_name_translation.csv

也可指定位置：

```bash
python3 run_analysis.py --raw-dir /path/to/csv --output-dir outputs
python3 -m unittest discover -s tests -v
```

## 结构与阅读顺序

- `01_data_preparation.ipynb`：原始数据检查、数据字典、表连接与统计粒度。
- `02_business_analysis.ipynb`：销售、产品、地区、客户RFM、配送和评价。
- `03_advanced_analysis.ipynb`：异常检测、月度预测基线与情感分析结果。
- `04_model_comparison.ipynb`：SVM/MLP/TextCNN/GRU情感分类，以及随机森林/XGBoost日销售预测的验证与比较。
- `olist_analysis/data.py`：读取、检查、清洗与构建订单/商品两种粒度。
- `olist_analysis/analysis.py`：可复用的传统分析函数。
- `olist_analysis/sentiment.py`：TF-IDF + 逻辑回归/线性SVM/MLP，以及词序列TextCNN/GRU；以评分生成弱标签。
- `olist_analysis/textcnn.py`：CPU TextCNN、共享序列训练流程、验证集早停、检查点与推理。
- `olist_analysis/textrnn.py`：小型GRU（RNN变体），使用有效长度排除填充词的影响。
- `olist_analysis/forecasting.py`：日销售特征、7天递归预测、验证与测试模型比较。
- `olist_analysis/pipeline.py`：CSV、图表与中文结果报告。
- `run_analysis.py`：统一入口，运行目录不限。
- `outputs/report_zh.md`：运行后生成的中文报告。

Notebook 默认从本目录或项目根目录运行，不依赖之前执行的其他 Notebook。

## 指标口径

金额单位为巴西雷亚尔 BRL。销售指标只统计已送达、购买日期有效、商品价格和运费完整且非负的订单。商品销售额为订单商品 `price` 之和，不含运费；平均订单金额为商品销售额/有效订单数。支付金额独立汇总。数据不提供完整成本，不计算利润或价格弹性。

订单表一行一订单；商品表一行一订单商品。支付先按订单聚合；同一订单多条评价按最新记录取一条。原表的完全重复行删除；主键存在冲突时停止，不静默丢弃。连接缺失、无归属订单记录、无效日期和排除数量写入质量报告。

配送延误按实际送达日与预计送达日比较，预计送达当日不算延误。配送统计只使用已送达且日期有效的订单。差评定义为1～2分；缺失评分不进入评分或差评率分母。类别评价按“订单-类别”去重；一个订单涉及多个类别时可分别计入，不能跨类别相加为总订单数。低样本类别应谨慎解读。

RFM 以 `customer_unique_id` 统计；观察日为全部订单最后购买日的次日。R为距最近购买天数，F为有效订单数，M为累计商品金额。近期复购：90天内且至少2单；近期一次购买：90天内且仅1单；不活跃：超过180天；其他为剩余客户。不活跃是规则分组，不是经过训练的流失概率。另输出首单配送/评分与90天复购率的描述性关联，仅纳入有完整90天观察期的客户；不可解释为因果效应。

时期比较使用含首尾的日历日期，同时输出时期天数和日均销售额。自动比较最近两个非边界月份；也可调用 `compare_periods` 指定日期。

## 高级方法及局限

- 异常：用前6个月中位数和MAD计算稳健分数，绝对值超过3.5标记。历史不足或MAD为零时不评分。
- 预测：比较上月值、最近3个月均值、线性趋势，以最后3个月逐月向前验证，报告MAE、RMSE和WAPE。未来默认固定用最近3个月均值预测3个月，不用测试集选择模型。这个月度实验保留作为基线；新增日级随机森林/XGBoost实验，见下文。暂未生成预测区间。
- 时间覆盖：默认建模窗口为2017-01至2018-07（可用 `--model-start` / `--model-end` 修改），排除2016年稀疏启动期及2018年尾部；已送达销售首尾月份及其外侧月份也排除。完整历史仍保留，`monthly_series.csv` 的 `model_excluded` 标记哪些月份不参与建模。内部空月补零但必须检查是否缺失数据。已送达销售口径存在尾部截尾风险，即使排除边界月份也应人工检查。
- 情感：按评分生成负面（1～2分）、中性（3分）、正面（4～5分）标签；按评论提交日期（缺失时回退至购买日期）约60%/20%/20%切分，完整日不跨集合。先去除重复文本。验证阶段仅在前60%拟合词表和模型，以验证集宏平均F1选择模型；再用前80%重新拟合词表和全部模型，最后在相同后20%测试集评估。逻辑回归、线性SVM和MLP使用相同TF-IDF特征上限（10,000）与平衡类别样本权重。MLP为32单元隐藏层，最多60轮，关闭内部随机验证切分，记录是否收敛。报告宏平均F1、准确率、平衡准确率、混淆矩阵及多数类基线。它衡量弱标签预测，不等于真实人工情感标注，也不是对葡萄牙语讽刺等语言现象的充分验证。
- 关系分析是观察性分析，不能把配送与评分的关联直接解释成因果。

本阶段不含价格情景模拟、可靠的客户流失预测、CrewAI、MCP或聊天界面。这些可在数据结论确认后扩展。数据来源和许可应在课程报告中按原页面注明。

当前已从官方 Kaggle 接口下载8张原始表，并在本地虚拟环境完成依赖安装。直接运行 `.venv/bin/python run_analysis.py` 即可。

## 新增：随机森林与 XGBoost 预测

原月度建模窗口只有19个观测值，不适合直接作为树模型的充分训练集。因此保留月度基线，另外将同一窗口内订单按购买日期聚合为日销售额，构建独立日级比较实验。无销售日补零，仍需确认数据覆盖完整。

- 特征：销售额滞后1/7/14/28天，之前7/28天均值，之前7天标准差，星期、周末、月份正弦/余弦和时间趋势。全部销量特征先shift，再计算滚动统计；不使用当天或未来实际销售。
- 模型：7天季节朴素基线、最近28天均值、RandomForestRegressor、XGBRegressor。
- 划分：末尾56天为测试，其前28天为验证，之前为初始训练。
- 验证方式：每7天扩展训练窗口并重训，递归预测随后7天；块内只追加模型预测，不使用该块真实值。下一个预测原点可以使用截至当时已发生的真实历史。
- 模型选择：固定参数，按验证集WAPE选模型；选定后才读取测试指标。测试结束后用整个建模窗口重训，导出全部模型的28天预测，并标记验证集选中的模型。以窗口末日为预测起点，不代表对今天的真实销售预测。
- 输出：`ml_forecast_metrics.csv`、`ml_forecast_backtest.csv`、`ml_forecast.csv`、特征重要性、配置和图表。
- 日级MAE/RMSE不能与月度实验直接比较；复杂模型不一定优于简单基线。特征重要性不代表因果关系。未进行大规模超参数搜索。

选中的情感模型与预测模型分别保存在 `outputs/models/sentiment_selected.joblib` 和 `outputs/models/forecast_selected.joblib`。

## Intel Mac 的 XGBoost 依赖

项目固定使用 XGBoost 2.1.4。当前电脑已配置完成。如果重建虚拟环境后遇到缺少 `libomp.dylib`，可运行：

```bash
.venv/bin/python setup_xgboost_macos.py
```

脚本只在 Intel macOS 的项目虚拟环境中工作，将 XGBoost 的运行库路径指向 scikit-learn 已附带的兼容 OpenMP 库，并先备份原 XGBoost 动态库。不需要源码编译或改动系统库。其他平台无需运行。

模型参数参考：[scikit-learn MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)、[XGBoost 官方安装说明](https://xgboost.readthedocs.io/en/stable/install.html)。

新版文本实验使用评论提交日期划分数据，与旧版按购买日期划分得到的准确率不可直接比较。预测是基于最终订单状态的回溯实验，没有重建当时的数据可用快照。

## 新增：小型 TextCNN

TextCNN 使用按原有词序排列的评论，与原有三个 TF-IDF 模型使用完全相同的训练、验证、测试记录。分词时统一大小写、去除重音；词表只从当前训练集合建立，最多10,000项（含PAD/UNK），只保留至少出现两次的词。未登录词映射到UNK。每条文本最多64词，超长截断，短文本补零。

结构：32维可训练词向量 → 三组宽度3/4/5、各16通道的一维卷积 → ReLU → 屏蔽纯填充窗口后的最大池化 → Dropout(0.3) → 三分类。词向量从随机初始化训练，不下载预训练模型。CPU线程数为2，批大小128，使用类别平衡的交叉熵损失和Adam。

最多训练10轮，在验证集宏平均F1连续2轮没有至少0.0001提升时停止，保留最佳轮。然后重新建立前80%数据的词表，从头训练相同轮数，再评估独立测试集；测试集不参与早停或轮数选择。`converged`对CNN不适用，表中留空，实际轮数见`epochs`。这是一次固定配置实验，不能据此断言某类网络普遍更好。

- `outputs/sentiment_textcnn_history.csv`：逐轮损失、验证F1、训练阶段与用时。
- `outputs/sentiment_textcnn_config.csv`：模型参数、词表大小、选中轮数与参数数量。
- `outputs/models/sentiment_textcnn.pt`：无论是否胜出，都会保存TextCNN的权重、词表和配置。
- `outputs/figures/sentiment_textcnn_training.png`：训练过程图。

加载CNN及预测示例（在此目录、使用项目虚拟环境）：

```python
from olist_analysis.textcnn import TextCNNClassifier
cnn = TextCNNClassifier.load('outputs/models/sentiment_textcnn.pt')
print(cnn.predict(['produto excelente', 'produto ruim']))
```

对于自动选中模型的joblib包，可使用 `olist_analysis.sentiment.predict_sentiment_bundle(bundle, texts)` 统一处理TF-IDF和序列输入。

此Intel Mac使用Python 3.11、PyTorch 2.2.2和NumPy 1.26.4，依赖固定在项目虚拟环境中；系统Python的NumPy不受影响。其他平台按requirements.txt的环境标记安装PyTorch。

## 新增：GRU（RNN 家族）

加入单层、单向GRU：32维可训练词向量 → 32维GRU隐藏状态 → Dropout(0.3) → 三分类。使用最后一个有效词的隐藏状态，并用打包序列排除填充词；不将填充位置当作评论内容。

与TextCNN使用相同的词表规则、最大64词、批大小128、类别平衡损失、CPU两线程以及约60%/20%/20%的按日期划分。训练最多10轮、验证F1连续2轮无提升早停；选中轮数后在前80%从头重训，然后评估独立测试集。没有用测试集选择训练轮数。它是一个固定配置的小型GRU实验，不等于测试了所有RNN/LSTM配置。

- `outputs/sentiment_gru_history.csv`：验证与重训阶段的逐轮记录。
- `outputs/sentiment_gru_config.csv`：网络配置、词表大小、选中轮数与参数数量。
- `outputs/models/sentiment_gru.pt`：GRU权重、词表和配置。
- `outputs/figures/sentiment_gru_training.png`：训练损失与验证F1曲线。

```python
from olist_analysis.textrnn import GRUClassifier
rnn = GRUClassifier.load('outputs/models/sentiment_gru.pt')
print(rnn.predict(['produto excelente', 'produto ruim']))
```

所有模型的比较、混淆矩阵与逐条预测仍使用同一组 `sentiment_*.csv`，并展示于 `04_model_comparison.ipynb`。默认模型继续由验证集宏平均F1选择，不因增加神经网络而自动替换。

## 初始化与学习率调参

新的调参实验独立于原基线，原来的结果和模型保持在 `outputs/`，调参结果保存到 `outputs/tuning/`：

```bash
.venv/bin/python run_sentiment_tuning.py
# 中断后续跑；会检查数据、代码、依赖版本与搜索计划是否一致
.venv/bin/python run_sentiment_tuning.py --resume
```

搜索计划在运行前固定为18组配置：

- TextCNN/GRU：两种初始化 × 三个初始学习率（0.0003、0.001、0.003），各6组。保留32维词向量、原网络宽度、Dropout及类别平衡处理。默认初始化与自定义初始化比较；自定义将词向量标准差缩小到0.05，卷积使用Kaiming，输出层使用Xavier，GRU输入门使用Xavier、循环门使用正交初始化，更新门输入偏置为1。
- CNN/GRU训练最多12轮，早停耐心3轮；验证F1停滞时学习率乘0.5。记录逐轮学习率，在前80%数据重训时回放最佳轮之前的同一学习率路径，不再次使用测试数据调度。
- MLP：两个随机状态（42/137）× 三个初始学习率，各训练最多100轮，按验证F1早停、耐心8轮；同一随机状态会影响初始化和批次顺序。隐藏层32单元、alpha=0.01不变，使用partial_fit逐轮训练及类别平衡样本权重。MLP初始化算法沿用sklearn默认方法。

仅在训练/验证集搜索，锁定每个模型的配置、轮数和整体选中模型后才评估测试集。参数选择目标为宏平均F1，不保证准确率和每个类别的分数同时上升。此前已查看过的历史测试集不再是全新的盲测，报告中会明确这一限制。

`05_sentiment_tuning.ipynb` 展示完整过程。主要输出：

- `manifest.json`：计划、划分与数据/代码/依赖版本指纹。
- `trials.csv`、`trial_history.csv`：18次验证实验及逐轮记录，每次完成后保存，可断点续跑。
- `selected_configs.json`：最终选择与学习率回放路径（读取测试特征前保存）。
- `validation_summary.csv`、`test_comparison.csv`：验证结果与原基线/调参后的测试比较。
- `class_metrics.csv`、`confusion.csv`、`test_predictions.csv`：各类指标、混淆矩阵及逐条预测。
- `models/`：最终重训模型，`sentiment_selected.joblib`为验证集选出的整体模型。
- `report_zh.md`、`figures/`：中文报告和图表。

使用调优后的整体模型：

```python
import joblib
from olist_analysis.sentiment import predict_sentiment_bundle
bundle = joblib.load('outputs/tuning/models/sentiment_selected.joblib')
print(predict_sentiment_bundle(bundle, ['produto excelente', 'produto ruim']))
```

`run_analysis.py`仍复现最初的基线实验；调优版本由上述独立命令运行，避免覆盖原结果或重复整个销售分析。

## SVM 系统调参与宽松早停对照

```bash
.venv/bin/python run_svm_earlystop.py
# 续跑；已经完成的同版本实验会直接复用
.venv/bin/python run_svm_earlystop.py --resume
```

结果独立保存到 `outputs/svm_earlystop/`，不覆盖之前的基线和调参结果。该实验依赖上一轮已完成的 `outputs/tuning/`，并核对数据指纹。

- 线性SVM：词级TF-IDF（1～2gram，最多10,000维）、字符边界TF-IDF（3～5gram，最多30,000维）、两者组合（再做L2归一化），各比较C=0.01/0.1/1/10，以及无权重/类别平衡，共24组。所有词表只在当前训练集拟合。未运行昂贵的RBF核。
- CNN/GRU：固定上一轮各自最佳的初始化、初始学习率和32维网络，最多40轮、至少观察10轮，早停耐心10轮；学习率减半后至少继续观察5轮，调度器冷却期5轮。验证集最佳检查点可出现在10轮之前；观察轮数与最终重训轮数会分别报告。
- 这是训练策略整体对照：耐心、恢复期和调度器冷却期都发生改变，不能把效果全部归因于单个早停参数。
- 同时纳入上一轮固定的MLP模型与逻辑回归基线。全部配置、学习率回放路径及整体选择在测试集特征转换前锁定。之前已查看的测试集仅作复评，不等于新的盲测。

`06_svm_earlystop.ipynb` 展示验证网格、完整训练曲线、测试对比、分类指标与混淆矩阵。主要文件：`svm_trials.csv`、`neural_validation.csv`、`neural_history.csv`、`selected_configs.json`、`test_comparison.csv`、`report_zh.md`。最终模型位于其 `models/` 子目录，可沿用 `predict_sentiment_bundle` 推理。

宽松早停中的40轮是硬上限；学习率恢复期规则用于阻止提前早停，不会突破总训练预算。

## 中性类边界调优与评论复核

```bash
.venv/bin/python run_neutral_review.py
# 补充阅读译文后刷新样本页，不重新训练，不覆盖人工标签
.venv/bin/python run_neutral_review.py --render-only
```

结果位于 `outputs/neutral_review/`。为保护人工标注，已有实验目录不允许直接重跑覆盖；新实验请指定新的 `--output-dir`。

固定上一轮词+字符TF-IDF、C=0.1，仅比较中性类平衡权重乘数0.5/1/1.5/2/3和中性分数补偿值-0.4/-0.2/0/0.2/0.4/0.6/0.8，共35组。SVM分数不是概率；正补偿值更容易预测中性。仅用验证集选规则，以原SVM为参照，要求验证宏F1下降不超过0.01、准确率下降不超过0.03。在可接受配置内同时保留整体宏F1优先与中性F1优先版本。主模型为中性F1优先，旧SVM保持不变。

- `neutral_samples_zh.md`：24条分组验证样本的中文阅读页。
- `review_samples.csv`：原文、星级弱标签、原/新预测、中文参考译文和人工标注栏。
- `review_translations_zh.json`：以order_id索引的阅读译文；补译时只更新译文，不覆盖manual_label/reviewer_note。
- `all_three_star_reviews.csv`：实验数据中全部3星评论，明确标记train/validation/test。
- `validation_neutral_cases.csv`：验证集中弱标签为中性或原/新模型判为中性的记录，预测模型只用前60%训练。
- `validation_grid.csv`、`selected_rules.json`：全部验证搜索和测试前锁定的规则。
- `test_comparison.csv`、`class_metrics.csv`、`confusion.csv`：原SVM、整体均衡版、中性优先版的同一历史测试集复评。
- `models/`：三种规则的模型包，可用`predict_sentiment_bundle`推理，包含中性决策规则。

人工标签留空，允许填写positive/neutral/negative/mixed/unsure。译文只作阅读辅助，不是情感真值；当前没有改动任何训练标签或用人工复核重训。抽样按组及8～240字符的长度过滤，不能用于估计整体标签噪声率。请勿把测试评论人工标注后直接加入训练，再继续报告原测试得分。

`07_neutral_review.ipynb`可查看双语样本、模型对比与完整报告。

## 融合你的人工判断并核对提升

```bash
.venv/bin/python run_manual_audit.py
# 后续继续修改标注时，请指定新目录以保留实验版本
.venv/bin/python run_manual_audit.py --output-dir outputs/manual_review_audit_v2
```

读取`outputs/neutral_review/review_samples.csv`的manual_label与reviewer_note；用户CSV只读，不会改写。中文“中性但偏负面”按主标签中性统计，同时保留负面次标签；“偏负面”“负面，但估计买家人好”按负面统计。空项不补猜，未识别的标签会停止并要求核对。

输出`outputs/manual_review_audit/`：

- `normalized_annotations.csv`：你的原判断、主/次标签、是否边界项、与原星级标签是否不同。
- `manual_sample_metrics.csv`：原SVM和中性调整版在你的主标签、仅明确标签、允许主/次标签三种口径下的符合程度。
- `manual_prediction_comparison.csv`：逐条改善、退步或不变，以及你的原文判断。
- `applied_label_changes.csv`：实际应用到派生训练表的目标更正；不更改原review_score。
- `fixed_test_comparison.csv`：固定SVM表示/C/分数偏置，加入人工主标签前后在原6988条评分标签测试上的复评。
- `models/`：融合人工主标签后的两个模型，旧模型保留。
- `report_zh.md`与`08_manual_review_audit.ipynb`：核对过程、限制和结论。

审计样本是此前按误判类型和长度抽出的验证集，已被用于边界选择，不是独立随机测试。用于重训后不能再用这些样本自己的训练命中率证明提升。固定大测试集仍使用评分弱标签，也不能据此直接衡量人工情感真值的泛化性能。

## 本部分收尾：情感方向与强度 v2

最终人工标注规范见 `outputs/annotation_schema_v2/annotation_guide_zh.md`。方向、强度、混合/不确定分别保存；弱负面归negative+weak，弱正面归positive+weak，中性为neutral+none。未说明强度的记录记unspecified，不能从星级或模型置信度推断。

新版字段已加入 `outputs/neutral_review/review_samples.csv`，全部原判断、备注和原字段保留。更新前CSV的完整备份在 `outputs/annotation_schema_v2/review_samples_before.csv`，简化表在 `review_annotations_v2.csv`，中文阅读版在 `review_samples_reading_zh.md`。

本次8条明确“情绪不大、偏负面”结构化为负面/弱，7条中性/无明显情绪，7条强度待确认，2条未标注。`07_neutral_review.ipynb`已显示新字段。已有三分类模型不预测强度，本次没有重训或重算历史指标。

`08_manual_review_audit.ipynb`及早期报告保留当时v1口径，不属于v2规范的评估。后续若要采用v2训练，需要显式使用manual_polarity_v2并另立实验。当前这一部分分析到此收尾。

## 按V2方向重新训练

```bash
.venv/bin/python run_retrain_v2.py
# 继续补充V2标注后，请用新的实验目录保存下一版
.venv/bin/python run_retrain_v2.py --output-dir outputs/retrain_v2_next
```

读取`review_samples.csv`的结构化manual_polarity_v2，不再把“中性但偏负面”按V1主标签归为中性。方向明确但强度unspecified的记录仍可参与方向训练；mixed/uncertain和方向空白跳过。强度只作元数据保留，当前缺少medium/strong标注，没有另训强度分类器。

重训两个固定SVM分支、调优MLP、TextCNN和GRU，沿用之前已选的C、特征、初始化、轮数和学习率回放路径。仅将原训练/验证范围的有效V2人工标签覆盖到派生训练目标；原数据、人工CSV和测试标签均不修改。

结果在`outputs/retrain_v2/`，`09_retrain_v2.ipynb`展示V2标注、实际更正明细、训练来源、原固定测试的各版本对比。模型在`models/`，统一用`predict_sentiment_bundle`推理。`sentiment_selected.joblib`仍是上一轮固定的中性调整版SVM，没有根据本轮测试分数改选模型。

本次只有22条V2人工方向，其余训练记录仍是评分弱标签；固定测试集也不是全量V2人工真值测试。不能将这次复评分数称为全量V2情感识别准确率。

V2重训会直接从训练表剔除人工复核中混合/不确定或方向空白的记录，不回退使用这些记录的评分弱标签；训练来源表与manifest记录剔除项。
