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
- AI 对话：默认由 Colab T4 上的 Qwen2.5-7B-Instruct 理解中法自然语言并生成回答。可追问、要求简化解释，或直接指定月份、州和品类；临时范围显示在回答顶部，不修改 BI 筛选。支持月度销售、客户、评分配送和州/品类变化贡献，可展开查看 MCP 证据。规则基线留在选项中。
- 六角色分析保留在命令行，见 [Agent 运行说明](../agent_system/README.md)，不再作为看板页面。

统计计算来自 `traditional_analysis/olist_analysis/business_metrics.py`，无UI依赖。输入文件固定读取 `traditional_analysis/outputs`，不依赖启动时所在目录。缺少清洗表时页面提示；CSV修改时间变化会刷新缓存。看板不重新训练模型。

销售额不含运费、不等于利润；M表示百万BRL。品类金额只累计匹配商品行，订单去重。评分、配送与复购的分母见页面说明。全局离线实验页面明确不随业务筛选变化。

下单日期范围控制普通业务页面；AI 初始使用筛选结束月与上月比较，并沿用州和品类。模型先输出受限的范围计划，经目录验证后由本地 MCP 取证；模型再生成定性解释，Python 从证据直接构建带指标标签的数值表。模型不负责给数值指定标签。非法范围或模型自行报数不会作为成功分析显示，格式错误最多自动修正一次。模型解释的语义仍需评估，不把算术分解当因果。

模型部署为 Colab 常驻 API：`model_service.py` 启动一次专用 T4、上传通用服务、加载一次模型，并建立加密 SSH 转发。本地 `chat_backend.ModelClient` 只向 `http://127.0.0.1:8011/v1/chat/completions` 发 HTTP 请求，不调用 Colab CLI、不创建运行时、不重新加载模型。按要求保持服务运行；切换页面、关闭对话或运行测试不会停止模型。

从项目根目录执行（需已认证的 Colab CLI，可用 `OLIST_COLAB_CLI` 指定路径）：

```bash
dashboard/.venv/bin/python -m agent_system.model_service start
dashboard/.venv/bin/python -m agent_system.model_service status
# 仅恢复本地转发，不重启模型：
dashboard/.venv/bin/python -m agent_system.model_service tunnel
# 明确停止常驻服务、释放 GPU：
dashboard/.venv/bin/python -m agent_system.model_service stop
```

健康状态区分 `loading`、`ready` 和 `error`；模型服务监听 Colab 的 `127.0.0.1:8000`，经一条持久 SSH 连接转发到本地，仅本机可访问，要求随机 Bearer 口令。口令保存在 Git 忽略的 `agent_system/outputs/chat_service/connection.json`，权限为 0600，不显示在界面或日志中。也可用环境变量 `OLIST_CHAT_BASE_URL`、`OLIST_CHAT_API_KEY`、`OLIST_CHAT_MODEL` 配置兼容 API。Colab 运行时结束后需重新启动服务；本地转发断开时可单独重连。

权重使用 [Unsloth 发布的 Qwen2.5-7B-Instruct NF4 预量化版本](https://huggingface.co/unsloth/Qwen2.5-7B-Instruct-bnb-4bit)，仅加载 safetensors，不执行远程模型代码。T4 使用 FP16 计算，模型全部放在 GPU。问题、最多六轮近期对话、州/品类目录及聚合统计会发给 API；原始订单、客户标识和评论不发送。切换 BI 范围或对话方式会重开对话。API 失败时明确显示状态，不静默切换规则。

## 本地会话保存与恢复

单一 AI 入口提供「新建对话 / Nouvelle conversation」和「恢复上次对话 / Reprendre la dernière conversation」。每次提问后自动保存最近二十轮消息、对话范围和已核验的聚合证据；重开看板后点击恢复即可继续追问。恢复采用对话自己的范围，界面显示月份、州和品类，不修改 BI 筛选。仅打开助手不会覆盖已有保存记录；新建对话、切换 BI 范围或对话方式会替换保存记录并清空旧证据。只有一个最近会话，没有历史会话列表。

保存位置为已被 Git 忽略的 `dashboard/outputs/chat/last.json`，采用原子替换、0600 权限和大小限制。仅保存允许的消息与聚合证据字段，不序列化后端客户端、连接配置或原始 Olist 记录；已配置 API 密钥、Bearer 口令及常见凭据格式会脱敏。问题仍应避免输入秘密或原始记录。无账号、云端记忆或额外上传。文件损坏或范围不在当前目录时明确拒绝恢复；数据文件变化后保留历史消息供回看，继续分析时重新核验证据。

本地验收：`dashboard/.venv/bin/python -m unittest dashboard.tests.test_chat_store dashboard.tests.test_monthly_chat`。新增持久化验收使用合成聚合证据和模型替身，经过真实 Streamlit AI 入口验证中法恢复、追问、新会话隔离及明确换月；不属于 GPU 验收。

客户、配送页面保留随顶部条件变化的业务统计；新增补强区块为已保存的全局离线结果，单独显示来源时间窗，区块内控件仅筛选该离线结果。顶部条件无订单时，仍可查看这两个页面的全局补强区块。

真实 GPU 验收（可选，不计入普通测试）：先准备本地 Olist 数据，并确认常驻模型 API 状态为 ready，再执行 `dashboard/.venv/bin/python -m dashboard.tests.gpu_acceptance`。测试从 Streamlit 实际入口运行问候、中文口语取证、上下文追问、法语换州及利润边界，使用同一个常驻 T4，核对验收前后模型加载次数不变；不会启停服务。记录保存到 `outputs/validation/conversational-model.json`；普通测试用模型替身验证接口与真实 MCP，不冒充 GPU 验收。

## 阶段性已知问题

输入明确的单月销售环比问题，例如「2018-10的销售额与上月对比」，如果所问月份或上月不在订单记录覆盖期内（包括首尾残月），看板会直接说明覆盖范围，不请求模型、不会把缺数据当作零销售。对明确且有数据的月份，模型计划若改用其他月份或要求再选月份，会触发一次修正。一般对话不应要求月份，已更新提示；真实 GPU 上的自然语言表现仍待扩大验收。

## MCP 能读写什么

本地 [客户端](../agent_system/mcp_client.py) 通过标准输入输出启动只读 [服务](../agent_system/mcp_server.py)，按角色开放工具，不接受任意文件路径。

- 月度对话读取 `traditional_analysis/outputs/orders_prepared.csv` 和 `items_prepared.csv`，仅返回聚合指标及覆盖信息。
- 其他角色读取同一输出目录中固定的预测与日销售表，以及 `supplement/evidence.json` 和九张补强统计表；白名单见 [analysis_tools.py](../agent_system/analysis_tools.py) 和 [supplement.py](../traditional_analysis/olist_analysis/supplement.py)。
- MCP 不提供原始评论、本机任意文件、Notebook 或密钥的读取工具，也不能写文件。命令行保存报告属于应用自己的步骤，不是 MCP 权限。


### 同一对话中的深度分析

在现有 BI → AI 助手的模型对话中明确请求「深度分析九月销售变化和建议」或「Analyse approfondie des ventes de septembre et des actions」，在现有月份/州/品类契约内运行原 CrewAI 六角色。普通月度问答沿用原路径。每项任务开始时，适配器明确供给本轮绑定、角色限定的证据；轨迹将应用供给与模型请求读取分别记录。数据工程师检查后，主管输出严格的短决策 JSON（monthly_coverage 或 none）；只有本次合法的模型决策才能触发一次同范围本地 MCP 补查，应用核验后将有限回执交给后续任务。证据未供给、范围不符、必要补查缺失或失败，在当场边界停止；任务失败或最终结论编号不属于本轮许可目录也不发布分析。回答保留覆盖限制，下方默认收起的中法处理轨迹仅展示真实事件，不展示角色原始回答、提示或原始数据。

模型仍使用 `ModelClient` 和现有模型服务连接；不会启动 GPU。当前运行看板的 Python 需要同时具备看板依赖与 `agent_system/requirements.txt` 中现有 CrewAI 依赖（例如在项目根目录执行 `dashboard/.venv/bin/python -m pip install -r agent_system/requirements.txt`）。安装前按自己的环境管理方式检查依赖兼容性；本阶段开发未修改已有环境。缺 CrewAI 时显示未完成提示，正常月度问答仍可使用。

本地合成验证：在项目外隔离 checkout 的联合依赖环境执行 `python -m unittest dashboard.tests.test_deep_chat`。该入口测试复制原看板入口脚本到临时目录，并在临时目录生成合成 CSV，不覆盖项目数据。模型使用显式替身，CrewAI 和本地 MCP 真实执行；不代表真实模型效果或全部课程功能已验收。
