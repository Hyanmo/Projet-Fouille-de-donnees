# 六角色证据分析与月度销售诊断

当前提供主管规则分派、固定顺序对照、月度局部诊断和看板自然对话。看板默认由 `conversation.py` 调用 Colab Qwen2.5-7B-Instruct，先理解问题并选择受限范围，再通过本地 MCP 取证并生成解释；`chat_backend.py` 仅请求常驻 HTTP API；`model_service.py` 单独管理服务启停和 SSH 转发，`model_api_server.py` 在 Colab 常驻，`colab_chat_runtime.py` 加载一次模型并负责推理。问题、近期对话和聚合证据会发送到 Colab。规则工作流默认仍不调用模型；六角色 CrewAI 与该对话后端的联合验收尚未完成。

命令均从项目根目录执行。传统分析输入位于 `traditional_analysis/outputs`；本目录负责工作流、模型配置和运行产物。

## 主管按问题分派：无大模型规则路由

六角色规则分析保留在命令行；看板 AI 使用上方独立的自然对话路径。规则主管命令示例：

```bash
agent_system/.venv/bin/python -m agent_system.cli --workflow supervised --question '30天客户复购率如何？'
agent_system/.venv/bin/python -m agent_system.cli --workflow supervised --question '销售预测准确吗，有什么建议？'
agent_system/.venv/bin/python -m agent_system.cli --workflow supervised --question '为什么销售下降？请给建议'
```

`supervised_workflow.py` 的 `SupervisorManager` 管理以下规则：

- 主管和数据工程师承担范围确认、来源/口径检查与最终审查，是必需步骤；分析师按主题选择，不再强制全部执行。
- 复购/队列问题派客户分析师，可限定30/60/90天；配送/差评问题派满意度分析师；异常或预测派销售分析师，但仅开放本次主题需要的工具。复购置信区间不会误派预测工具，销售预测问题也不会顺带运行异常检测。
- 用户明确要求建议、改善或提高时，才追加策略角色；策略只读取本次已选分析师的结果，缺少的角色事实不会被补造。明确排除的主题不参与分派或背景补查。
- 询问销售下降原因/调查时，主管查看异常角色返回的候选；有候选才追加最多两个尚未调用的客户/满意度背景核对，每个分析师至多执行一次。它们是全局背景，不证明某个候选的因果机制；没有候选则停止补查。
- 任务依赖按本次计划构建，策略等待实际选中的分析师，最终审查只检查实际执行任务。分派、完成、跳过、补查和停止均记录原因。
- 未识别主题时要求澄清，不默认全跑；明确月份/州/品类局部条件或现有工具不支持的利润、现实未来等指标会返回范围/证据限制，不用全局结果冒充答案。源文件或统计检查失败时停止后续角色并保存失败记录。

这是有界的关键词/证据条件路由，不是大模型的自然语言理解；当前只支持现有全局离线证据，也没有跨轮会话记忆。相同问题和相同证据下，角色选择可复现。问题过于含糊或超出现有规则时应明确主题。

运行结果保存在 `agent_system/outputs/supervised_workflow/<UTC时间>_<唯一ID>/`，沿用 `report.md`、`evidence.json`、`run.json` 格式，并记录问题、命中规则、已选/跳过角色、主管决策、动态依赖及工具轨迹。状态包括 `completed`、`needs_clarification`、`unsupported_scope`、`unsupported_evidence` 和 `failed`；非完成状态CLI返回非零退出码。看板更换问题/模式后隐藏旧答案，输入文件变化后也要求重跑。

## 固定顺序全局分析：保留对照

该对照只保留在命令行，不占用看板入口：

```bash
agent_system/.venv/bin/python -m agent_system.cli --workflow analysis
# 等价的显式后端：
agent_system/.venv/bin/python -m agent_system.cli --workflow analysis --mode rules
```

依赖传统分析已生成的九张补强CSV及 `supplement/evidence.json`，不读取 `report_zh.md`。缺少结果时先运行 `traditional_analysis/.venv/bin/python traditional_analysis/run_supplement.py`。此路径不加载 `.env`、不导入/启动CrewAI、不训练模型、不访问网络。六个 `RuleAgent` 与CrewAI路径共享 `roles.py` 中的角色定义，采用显式条件规则策略，执行真实工具调用；不声称有语言模型推理。

固定顺序：主管确认范围 → 数据工程师核验 → 销售分析师 → 客户分析师 → 满意度分析师 → 商业策略师 → 主管审查，共六角色七任务。依赖由代码固定，不启用主管自主选择子Agent。

| 角色 | 实际调用的工具 | 结果 |
|---|---|---|
| 主管 | `scope`；最终 `upstream`、`audit` | 全局窗口、固定调查步骤、最终报告与审查结果 |
| 数据工程师 | `validate_sources`、`calendar` | 八份传统来源/九张补强表的哈希、行数、口径和统计检查；日历覆盖 |
| 销售分析师 | `anomalies`两种维度、`forecast`、`intervals` | 州/品类下降候选、选定模型跨度/时间误差、区间覆盖与宽度 |
| 客户分析师 | `cohorts`的30/60/90天 | 完整随访复购率、分母与小样本提示；不混为流失预测 |
| 满意度分析师 | `satisfaction`的总体/州/品类 | 评分/配送分母、差评率区间、延误关联及分层排序 |
| 商业策略师 | `upstream` | 根据上游事实及显式条件生成建议，含目标指标、假设、风险和验证计划 |

`analysis_tools.py`只允许命名分析和有限参数，不接受任意文件路径、代码或SQL。数据工程师校验成功前，其他角色不能读取分析结果；校验后冻结为内存快照。工具权限按角色区分，每次调用记录角色、任务、参数、状态、事实ID及耗时。来源变化、表哈希不符、金额/分母不一致、无效证据引用或建议缺字段时停止链路，保存失败记录，不发布最终建议。

使用的是**全局历史快照**（当前业务窗口2017-01-01至2018-07-31，队列识别从2016-09-15开始），不接受 `--month/--state/--category`，也不跟随看板顶部筛选。不同队列跨度的人群可能不同，不用总体比例差直接推断人群改善；异常候选不是当月销售下降的已证实原因。选定预测模型来自原验证集，不根据测试集重选。

每次运行独立保存到 `agent_system/outputs/analysis_workflow/<UTC时间>_<唯一ID>/`：

- `report.md`：工具证据上的规则发现与待验证建议；不是已有报告的复述。
- `evidence.json`：事实值、定义、窗口、表来源/哈希、原始来源哈希及清单哈希。
- `run.json`：六角色七任务的各自输出、依赖、工具轨迹、最终结构化报告、状态与 `llm_calls: 0`。失败运行也保存，CLI以非零状态结束。

看板分别展示综合报告、各角色执行结果、实际工具轨迹与证据。输入文件变化后不继续展示旧报告，要求重新运行。建议仅供复核和试验设计，不执行营销、调价、库存或外部消息动作。

主管规则分派已在上方独立入口实现，保留此完整顺序路径作对照；后续可在相同工具权限、证据合同和任务输出上替换策略后端。当前CrewAI的实时模型路径仍只支持下方月度诊断，未扩展为全局模型推理。

## 当前就能用

启动已有看板，左上角展开菜单选择“销售变化诊断”，或在“销售总览”点击“解释这个月的销售变化”。选择月份、州与品类，点击运行。诊断以选定自然月为本期、上个自然月为上期，不以电脑当前年月替代历史月份。顶部日期范围被该月选择覆盖，州和品类筛选继续有效。

```bash
agent_system/.venv/bin/python -m agent_system.cli --month 2018-06
agent_system/.venv/bin/python -m agent_system.cli --month 2018-06 --state SP --category health_beauty
```

输出保存在 `agent_system/outputs/sales_diagnosis/<UTC时间>_<唯一ID>/`：

- `evidence.json`：范围、事实ID、完整分组贡献、分母、来源SHA-256、数据覆盖警告及金额校验。
- `report.md`：确定性计算生成的可读报告，明确没有模型参与。
- `run.json`：执行模式、用时、计算步骤、模型调用数。真实Crew执行后额外保存结构化解释、各任务输出和框架用量。

每次运行独立保存；改变看板条件后不展示旧范围结论。证据只输出聚合数据，不输出客户ID、订单ID或评论原文。

## 计算口径

1. 销售额：继承 `valid_sales` 规则，品类金额只计算匹配商品行；订单去重。
2. 比较两个自然月，分别给出月份天数和日均金额，避免把少一天全部解释为经营变化。
3. 首先判定是否确实下降。实际增长时明确纠正问题前提。
4. 订单量贡献 = 订单数差 × 两期客单价均值；客单价贡献 = 客单价差 × 两期订单数均值。二者之和严格等于销售差额。它是对称算术分解，不是因果效应。
5. 品类和客户州分组保留新增/消失分组；分别核验变化额之和等于全局变化。
6. 购买客户及窗口内复购率按各自月份计算，不能称为客户留存队列或流失概率。
7. 评分均值只用有评分订单；配送延误率只用有效配送订单。保留样本量，同期相关不证明销售变化原因。
8. 不足覆盖、销售首尾月份和零订单月份给出警告，不把空尾部当作经营崩跌。

## 六角色和七个任务

| 任务 | 角色 | 输入/工具范围 | 输出 |
|---|---|---|---|
| 确认问题 | 主管 | 本次绑定证据 | 范围、下降前提、调查步骤 |
| 数据检查 | 数据工程师 | 来源、口径、覆盖、校验 | 数据解释边界 |
| 销售解释 | 销售分析师 | 销售指标、分解、品类/州贡献 | 金额变化构成 |
| 客户对照 | 客户分析师 | 客户数与窗口内复购 | 客户结构观察与局限 |
| 满意度对照 | 满意度分析师 | 评分、延误率与分母 | 描述性关联与局限 |
| 建议整理 | 商业策略师 | 前三个分析师输出与证据 | 带依据、假设和验证方向的建议 |
| 最终审阅 | 主管 | 所有任务输出与完整事实 | `FinalSelection` 论断 ID；本地输出表述和引用 |

采用 `Process.sequential`，通过显式 `Task.context` 传递依赖。六个角色使用相同显式模型，不启用自主委派。月度入口首先通过真实的本地 MCP 标准输入输出连接取得同一份经核验的月度快照。六个角色再通过 `get_bound_evidence` 读取按角色切分的只读证据；模型不能改月份、筛选条件、角色、数据路径或工具权限。`run.json` 分别记录真正的 MCP 调用 `mcp_trace` 与 CrewAI 角色取数 `tool_trace`。

每个角色最多4轮，执行时间上限90秒，错误重试1次；最终guardrail最多修正1次。网络模型单次请求timeout60秒。这些是框架/请求限制，不能保证所有底层异常都在精确墙钟时间内结束。

最终检查：方向必须和确定性结果一致；每条发现/建议必须引用有效事实ID；解释文字不重写阿拉伯数字，实际数值由应用从事实渲染；结构化结果不合法就报错，不降级成声称成功的假回答。引用与格式校验不能证明自然语言解释在语义上完全正确，模型接入后仍要开展真实问题评审。

## 后续接模型

独立环境使用项目Python3.11，避免系统默认Python3.14不被当前CrewAI支持，也避免更改已有Torch/NumPy分析环境。

```bash
traditional_analysis/.venv/bin/python -m venv --system-site-packages agent_system/.venv
agent_system/.venv/bin/python -m pip install -r agent_system/requirements.txt
cp agent_system/.env.example agent_system/.env
```

在本地编辑 `agent_system/.env`，设置 `CREWAI_MODEL`、`CREWAI_API_KEY`，兼容API按需设置 `CREWAI_BASE_URL`。不要把密钥发到聊天或写入跟踪文件。运行真实模型时，任务上下文和聚合分析证据将发送给所配置模型服务；当前无模型验证不发送这些数据。

```bash
agent_system/.venv/bin/python -m agent_system.cli --month 2018-06 --mode crew --language fr
agent_system/.venv/bin/python -m agent_system.cli --month 2018-06 --mode reference --language zh
```

缺少模型配置时明确停止；不会默认借用当前Codex会话或隐式选择一个提供商。月度诊断接受 `--language zh|fr`，默认中文。真实 Crew 报告包含 Python 参考数值与模型解释两部分。当前不自动替代看板统计结果。

## 验证

```bash
agent_system/.venv/bin/python -m unittest discover -s agent_system/tests -p test_diagnosis.py -v
agent_system/.venv/bin/python -m unittest discover -s agent_system/tests -p test_crew.py -v
agent_system/.venv/bin/python -m unittest discover -s agent_system/tests -p test_analysis_workflow.py -v
agent_system/.venv/bin/python -m unittest discover -s agent_system/tests -p test_supervised_workflow.py -v
```

`test_crew.py` 检查真实 CrewAI 构建和角色权限，并用本地脚本代替模型，执行真实的七项任务及 MCP 取证。此测试不发出模型请求；真实模型的解释质量、耗时及中法双语仍需在 Colab 验证。

`test_analysis_workflow.py`运行真实规则后端，检查顺序、权限、分母、来源变更、表篡改、引用、建议字段、失败保存及禁止网络连接；同时验证证据变化会改变建议，不用固定报告假装执行角色。

实现参考：[Agent](https://docs.crewai.com/en/concepts/agents)、[Task与guardrail](https://docs.crewai.com/en/concepts/tasks)、[自定义工具](https://docs.crewai.com/en/concepts/tools)。

## 全局分析证据导出

运行 `agent_system/.venv/bin/python -m agent_system.export_evidence`，读取9份传统结果表，输出到 `agent_system/outputs/analysis_evidence.json`。该快照包含原始结果、口径与来源校验；结果更新后重新导出。模型窗口改变时同步更新导出脚本中的元信息契约。

月度 CrewAI 运行入口先由本地主管规则核对证据。若有覆盖警告，或月度总额与日均销售额方向不同，会在同一个只读 MCP 会话里追加一次同范围的日历核对。结果区分「源表有记录的日数」与「所选范围有有效销售的日数」，不把零记录直接当作缺失或停业。追加检查只能用同一批源文件，并须和首轮订单数对得上；在 `run.json` 的 `mcp_trace.supervisor_review` 可查触发条件。该触发规则不是模型调用；看板的 Colab GPU 追问与六角色模型路径仍分开运行。

六角色月度模式的终审不发布任意模型文本。主管从本次 MCP 证据支持的论断中选择一到三项 ID，程序拒绝未知、重复或超范围 ID。覆盖警告下只允许选择覆盖限制；数字、证据引用、中法表述和下一步核对建议全部由本地 Python 生成。各角色原始输出仍保存在本地执行记录中，供排查，不当作已核实结论。
