# Olist 销售分析与智能助手

中文 · [Français](README.fr.md) · [中法语言切换与开发约定](docs/zh_fr_language_switch.md)

看板左侧栏选择 **语言 / Langue → 中文 / Français**。界面和当前规则报告支持中法切换，法语业务问题采用有限词汇规则路由；月度 CrewAI 命令行已接入本地 MCP，支持中法输出。Colab 可用于看板中的两类指标追问，尚未接入完整 CrewAI 流程。

仓库只包含源码、Notebook、测试和文档；原始数据、生成结果、虚拟环境、模型权重和密钥不提交。新机器先按 [数据说明](traditional_analysis/data/README.md) 准备数据并运行分析，再启动看板。完整环境安装与复现顺序见 [法语 README](README.fr.md)。

点击看板右上角的 **AI** 图标，可用中法自然语言比较当前筛选月份与上月，再追问订单量或客单价的贡献。本地 MCP 读取已核验证据，默认不使用模型；启用可选的 Colab GPU 后，模型只选订单量或客单价，仍由本地 Python 写出金额，不上传 Olist 数据。看板对话不调用 CrewAI。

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

在看板“六角色分析”输入问题，由主管按规则选择并管理子Agent，按证据决定补查，按用户请求整理建议；模型调用为零。命令行：`agent_system/.venv/bin/python -m agent_system.cli --workflow supervised --question '30天客户复购率如何？'`。运行产物保存在 `agent_system/outputs/supervised_workflow/`，含已选/跳过角色、主管决策、动态依赖和工具轨迹。

原完整顺序流程保留为对照：`agent_system/.venv/bin/python -m agent_system.cli --workflow analysis`；产物保存在 `agent_system/outputs/analysis_workflow/`。目前均使用全局传统分析证据，不接大模型。
