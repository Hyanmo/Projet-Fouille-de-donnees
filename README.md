# Olist 销售分析与智能助手

[课程提交报告与演示](docs/rapport_final.md) · [中法演示步骤](docs/demo.md) · [当前系统架构图](docs/architecture.md)

中文 · [Français](README.fr.md) · [中法语言切换与开发约定](docs/zh_fr_language_switch.md)

看板左侧栏选择 **语言 / Langue → 中文 / Français**。AI 助手默认使用 Colab T4 上的 Qwen2.5-7B-Instruct，支持自然提问、上下文追问和中法回答；规则基线可在选项中切换。月度 CrewAI 命令行也已接入本地 MCP，但看板对话与六角色 CrewAI 仍是独立路径。

仓库只包含源码、Notebook、测试和文档；原始数据、生成结果、虚拟环境、模型权重和密钥不提交。新机器先按 [数据说明](traditional_analysis/data/README.md) 准备数据并运行分析，再启动看板。完整环境安装与复现顺序见 [法语 README](README.fr.md)。

点击右上角 **AI 助手** 即可提问，例如「帮我看看六月圣保罗卖得咋样」，再问「那每单花的钱呢」「说简单一点」。模型理解问题并选择受限的月份、州和品类，本地 MCP 计算并核验证据，再由模型解释；模型生成文字解释，Python 直接从已核验证据生成指标数值表，避免模型把数字放到错误指标上。支持月度销售、订单、客单价、购买客户、月内复购、评分、延误率及分组变化，不支持任意 SQL 或数据访问。Colab 会收到问题、近期对话、范围目录和聚合统计，不发送原始订单、客户资料或评论。模型在 Colab 常驻提供 HTTP API，本地只发送请求；聊天不创建运行时、不下载权重、不启动脚本。服务启动时加载一次，按用户要求保持运行，由管理命令显式停止。启动方式见看板说明。

## 统一入口

从项目根目录执行，需 Python 3.11 和 Make。首次运行用 **make setup** 安装看板与规则基线依赖，不下载大模型。按数据说明放置 Olist CSV 后，用 **make setup-data** 安装分析依赖，再用 **make data** 生成分析证据。已有证据可跳过数据重建。用 **make app** 启动看板，**make test** 验证规则助手和中法界面。固定顺序仅保留为命令行评估对照。

```text
data mining/
├── Projet - Fouille de données.ipynb  # 原始课程要求
├── traditional_analysis/             # 传统Python分析
│   ├── 01–07 连续编号的分析与实验 Notebook         # 数据、模型实验与统计补强
│   ├── olist_analysis/               # 清洗、统计与模型函数
│   │   └── business_metrics.py       # 共享指标计算，无UI或Agent依赖
│   ├── data/                        # 原始数据与来源
│   ├── outputs/                     # 传统分析表、图、模型
│   └── tests/                       # 分析回归测试
├── agent_system/                     # Agent系统
│   ├── crew.py                      # 六角色、七任务、只读工具、输出校验
│   ├── roles.py                     # 规则后端和CrewAI共享六角色定义
│   ├── analysis_workflow.py         # 新增证据的六角色顺序规则分析，无大模型
│   ├── supervised_workflow.py       # 主管按问题/证据选择与管理子Agent，无大模型
│   ├── analysis_tools.py            # 分角色工具、来源校验和事实引用
│   ├── diagnosis.py                 # 工作流证据组装与参考报告
│   ├── cli.py                       # 命令行入口
│   ├── export_evidence.py           # 全局结果的Agent证据导出
│   ├── paths.py                     # 分析输入与运行输出路径
│   ├── .env.example                 # 本地模型配置样例
│   ├── requirements.txt             # Agent环境依赖
│   ├── tests/                       # 工作流与角色工具测试
│   └── outputs/                     # Agent运行记录、证据与报告
├── dashboard/                        # 交互式看板
│   ├── app.py                       # Streamlit界面
│   ├── start_dashboard.command       # macOS双击启动
│   ├── requirements.txt             # 看板环境依赖
│   └── .streamlit/config.toml        # 主题和本机服务配置
└── docs/
    └── analysis_review.md            # 阶段评估与项目要求对照
```

- [传统分析说明](traditional_analysis/README.md)
- [Agent工作流说明](agent_system/README.md)
- [看板启动说明](dashboard/README.md)
- [项目评估](docs/analysis_review.md)

依赖方向：`dashboard → agent_system → traditional_analysis`，看板也直接调用传统指标。传统分析不导入看板或Agent。

原始数据和分析结果的来源位置保持在 `traditional_analysis/data` 和 `traditional_analysis/outputs`。Agent报告保存在 `agent_system/outputs`，不混入传统实验结果。各目录的 `.venv` 是本地运行环境，不是源码。

从项目根目录运行无模型诊断：

```bash
agent_system/.venv/bin/python -m agent_system.cli --month 2018-06
```

双击 `dashboard/start_dashboard.command` 启动看板，访问 http://127.0.0.1:8501/ 。当前CrewAI结构和无模型路径已验证；真实模型推理待本地配置后验证。

六角色规则分析保留在命令行，由主管按规则选择并管理子Agent，按证据决定补查，按用户请求整理建议；此基线模型调用为零：`agent_system/.venv/bin/python -m agent_system.cli --workflow supervised --question '30天客户复购率如何？'`。产物保存在 `agent_system/outputs/supervised_workflow/`，含已选/跳过角色、主管决策、动态依赖和工具轨迹。

原完整顺序流程保留为对照：`agent_system/.venv/bin/python -m agent_system.cli --workflow analysis`；产物保存在 `agent_system/outputs/analysis_workflow/`。目前均使用全局传统分析证据，不接大模型。
