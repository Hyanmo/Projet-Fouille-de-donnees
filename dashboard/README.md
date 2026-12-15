# 交互式销售看板

本目录只放Streamlit界面、主题、启动脚本与界面依赖。传统分析代码、原始数据和分析结果在 `../traditional_analysis`，Agent代码与诊断报告在 `../agent_system`。

## 启动

macOS双击 `start_dashboard.command`。或从本目录运行：

```bash
.venv/bin/python -m streamlit run app.py --server.address=127.0.0.1
```

从项目根目录也可以运行：

```bash
dashboard/.venv/bin/python -m streamlit run dashboard/app.py --server.address=127.0.0.1
```

访问 http://127.0.0.1:8501/ ，终端按Ctrl+C停止。建议从本目录启动以加载 `.streamlit/config.toml` 的完整主题配置；启动脚本自动切换工作目录。服务只监听本机。

## 创建环境

以下命令从项目根目录执行：

```bash
traditional_analysis/.venv/bin/python -m venv --system-site-packages dashboard/.venv
dashboard/.venv/bin/python -m pip install -r dashboard/requirements.txt
```

## 中法语言切换

左侧栏 **语言 / Langue** 可选中文或 Français；底层筛选值、角色 ID 与证据字段不变。法语问题示例、词典维护、历史报告范围及验证步骤见 [中法语言文档](../docs/zh_fr_language_switch.md)。

## 功能与数据

- BI 首页：4 项核心指标、销售趋势、品类／地区排名和筛选。专题分析留在侧栏。右上角 **AI 助手** 打开全高右侧抽屉，桌面默认宽 760px，可拖动调整。对话滚动区和底部输入分开，BI 首页默认不显示对话。默认跟随系统的深浅主题。
- 商品与地区排名、客户RFM、复购与活跃分组、配送和满意度。
- 全局历史预测、异常和提交版 TF-IDF 文本情感模型结果。
- 价格/销量假设情景、阶段评估。
- 项目完成度的“传统分析补强结果”：全局离线证据、30/60/90天队列曲线、州/品类异常、满意度区间和预测诊断表下载；用 `traditional_analysis/run_supplement.py` 生成，不重新训练模型。
- 客户分析：在当前窗口RFM之后展示全局首购队列，选择30/60/90天随访，查看Wilson95%误差线、完整队列样本和明细导出。主图仅展示至少30名完整随访客户的月份；小样本月份另列表标注人数和复购率，完整明细保留展示说明，顶部汇总仍包含全部完整队列。项目完成度的汇总曲线使用相同门槛。
- 配送与满意度：增加全局总体/州/品类与配送分层，比较差评率或延误率的区间，查看缺评量、两类分母和小样本提示。
- 预测与异常：增加跨度/月份/星期误差、1–7天预测区间、测试覆盖与宽度、逐日测试、日历覆盖和州/品类异常筛查。
- AI 对话：使用本地 MCP 做中法月度比较与追问，默认沿用 BI 的州、品类和筛选结束月，可在弹层中另选月份。可展开查看证据调用。
- 六角色分析保留在命令行，见 [Agent 运行说明](../agent_system/README.md)，不再作为看板页面。

统计计算来自 `traditional_analysis/olist_analysis/business_metrics.py`，无UI依赖。输入文件固定读取 `traditional_analysis/outputs`，不依赖启动时所在目录。缺少清洗表时页面提示；CSV修改时间变化会刷新缓存。看板不重新训练模型。

销售额不含运费、不等于利润；M表示百万BRL。品类金额只累计匹配商品行，订单去重。评分、配送与复购的分母见页面说明。全局离线实验页面明确不随业务筛选变化。

下单日期范围仅控制普通业务页面；右上角 AI 比较自然月，初始使用筛选范围的结束月，也可手动选月；沿用州和品类。默认不执行语言模型推理。若机器已配置 Colab CLI，可勾选 GPU 追问；每次符合范围的指标追问启动一个临时 T4，需等待运行时启动和模型下载。GPU 只读取受限提问和选项，不读取真实证据数值；运行失败时页面明确说明，不会把规则答复当成 GPU 结果。可通过 `OLIST_COLAB_CLI` 指定本机 CLI 的绝对路径。

客户、配送页面保留随顶部条件变化的业务统计；新增补强区块为已保存的全局离线结果，单独显示来源时间窗，区块内控件仅筛选该离线结果。顶部条件无订单时，仍可查看这两个页面的全局补强区块。

真实 GPU 验收（可选，不计入普通测试）：先准备本地 Olist 数据和 Colab CLI，再从项目根目录执行 `.venv/bin/python -m dashboard.tests.gpu_acceptance`。测试通过 Streamlit 分别跑中法对话，会启动两次临时 T4；仅发送受限提问和指标选项，验证本地 MCP、真实 GPU 和拒答记录，不把本地规则当 GPU 验收。

## MCP 能读写什么

本地 [客户端](../agent_system/mcp_client.py) 通过标准输入输出启动只读 [服务](../agent_system/mcp_server.py)，按角色开放工具，不接受任意文件路径。

- 月度对话读取 `traditional_analysis/outputs/orders_prepared.csv` 和 `items_prepared.csv`，仅返回聚合指标及覆盖信息。
- 其他角色读取同一输出目录中固定的预测与日销售表，以及 `supplement/evidence.json` 和九张补强统计表；白名单见 [analysis_tools.py](../agent_system/analysis_tools.py) 和 [supplement.py](../traditional_analysis/olist_analysis/supplement.py)。
- MCP 不提供原始评论、本机任意文件、Notebook 或密钥的读取工具，也不能写文件。命令行保存报告属于应用自己的步骤，不是 MCP 权限。
