# 架构与验收 / Architecture et recette

课程原文 / Sujet de référence : [Notebook](../Projet%20-%20Fouille%20de%20donn%C3%A9es.ipynb), §4–10.

| 层 / Couche | 保留 / À conserver | 交付检查 / Recette |
|---|---|---|
| 证据 / Données et preuves | Olist 清洗与分析、预测/异常、范围与分母 / Préparation, statistiques, prévision, anomalies, périmètres et dénominateurs | 重跑指标并核对来源 / Recalculer les indicateurs et vérifier les sources |
| 编排 / Orchestration | 六个角色、一条主要 CrewAI 工作流、规则基线只作对照或明确降级 / Six rôles, un parcours CrewAI principal, règles comme référence ou repli explicite | 中法同题核对指标、角色、调用计数及错误 / Vérifier chiffres, rôles, traces et erreurs pour les mêmes questions en chinois et en français |
| 工具 / Outils | MCP 服务端和客户端；有界只读指标 / Serveur et client MCP, outils en lecture seule et paramètres bornés | 握手、发现工具、实际调用、错误/权限测试 / Initialisation, découverte, appels réels, erreurs et permissions |
| 交互 / Interface | 一个 Streamlit 入口，内含对话、图表与历史 / Une interface Streamlit, conversation, graphiques et historique | 双语、追问、会话隔离 / Deux langues, suivi et isolation des sessions |
| 推理 / Inférence | Colab GPU 只负责模型推理，不计算业务数字 / Le GPU Colab exécute le modèle, sans calculer les chiffres métier | GPU 真调用 + 真实数据证据端到端验收 / Appels GPU réels et recette de bout en bout avec preuves |

## 当前系统架构 / Architecture actuelle

![Olist 分层系统架构图：交互、六角色、看板对话、MCP 和 Colab / Architecture Olist : interface, six rôles, dialogue, MCP et Colab](assets/arch.png)

图中的两条模型路径是分开的：当前看板不调用 CrewAI；六角色命令行使用显式配置的模型。/ Les deux parcours sont distincts : Streamlit n’appelle pas CrewAI ; le parcours à six rôles choisit son fournisseur explicitement.

<details>
<summary>可维护的 Mermaid 流程图 / Diagramme Mermaid modifiable</summary>

```mermaid
flowchart TB
    USER["用户 / Utilisateur · 中文 / Français"]
    subgraph MAC["本地 Mac / Poste local"]
        direction TB
        subgraph UI["交互 / Interface Streamlit"]
            BI["BI 首页 · 指标、图表与筛选<br/>Accueil BI · indicateurs, graphiques et filtres"]
            CHAT["AI 抽屉 · 当前会话历史<br/>Assistant IA · historique de session"]
            DIALOG["对话编排 · 校验范围 · 组织解释<br/>Orchestration · validation du périmètre"]
            BASE["显式规则模式 / Mode à règles"]
            OUT["双语回答 · Python 数值表 · 执行证据<br/>Réponse bilingue · tableau Python · traces"]
        end
        subgraph CORE["传统分析与数据边界 / Analyses et frontière des données"]
            RAW[("Olist 原始表 / CSV bruts")]
            ANALYSIS["Notebook 01–07 / Python<br/>数据探查 · BI · 预测 · 情感 V2 · 购物篮<br/>Exploration · BI · prévisions · sentiment · paniers"]
            STORE[("本地已准备表与补充统计<br/>Tables préparées et agrégats locaux")]
            MCP["只读 MCP · stdio · 角色白名单<br/>MCP en lecture seule · outils par rôle"]
        end
        subgraph CREW["独立命令行 / Ligne de commande indépendante"]
            CLI["CrewAI · 六角色 / six rôles · 七任务 / sept tâches"]
            FINAL["终审只选已支持的结论 ID<br/>Sélection des constats autorisés"]
            AUDIT["本地中法报告 · MCP 与角色轨迹<br/>Rapport bilingue · traces MCP et rôles"]
        end
        HTTP["本地 HTTP 客户端 / Client HTTP local"]
        SERVICE["独立服务管理 · 重启、等待、验 API<br/>Gestion du service · redémarrage, attente, test API"]
    end
    subgraph COLAB["Google Colab · GPU T4"]
        API["常驻模型 API / API résidente"]
        LLM["Qwen2.5-7B-Instruct · 4 bits"]
    end
    PROVIDER["独立显式配置的模型提供方<br/>Fournisseur configuré pour CrewAI"]
    USER --> BI
    USER --> CHAT
    RAW --> ANALYSIS --> STORE
    STORE --> BI
    CHAT --> DIALOG
    CHAT -.-> BASE
    DIALOG <-->|月度证据 / preuves mensuelles| MCP
    BASE --> MCP
    BASE --> OUT
    STORE --> MCP
    DIALOG <-->|范围计划与解释 / cadrage et explication| HTTP
    HTTP <-->|SSH 转发 / tunnel SSH| API
    API <--> LLM
    SERVICE -.->|只管理本项目会话 / session du projet| API
    DIALOG --> OUT
    CLI <-->|绑定的只读证据 / preuves bornées| MCP
    CLI <-->|角色推理 / inférence des rôles| PROVIDER
    CLI --> FINAL --> AUDIT
```

</details>

- **BI 与对话 / BI et dialogue.** BI 使用本地分析结果，不依赖 GPU。默认对话用模型理解范围，再用本地 MCP 校验取证；Python 生成指标数值、单位及表格。Le tableau de bord peut fonctionner sans GPU ; les valeurs et unités restent sous le contrôle de Python.
- **传输边界 / Données transmises.** Colab 的对话请求仅包含问题、近期对话、受限范围选项和经核验的观察，不发送原始订单、客户 ID 或评论。MCP 无任意路径或文件写工具。Ni commandes brutes, ni identifiants clients, ni avis ne quittent le poste par ce parcours ; MCP ne propose ni chemin arbitraire ni écriture.
- **启动不等于请求 / Démarrage et requête.** 每轮开发开始前只重启项目 Colab 内核和模型进程，待健康检查 `ready` 后用短请求核验实际设备；若已有 T4 分配，重启不需要释放后重抢。正常聊天只访问已启动的 HTTP 服务，不创建会话或重新加载模型。Le contrôle avant développement vérifie la disponibilité puis une vraie réponse ; les tours de dialogue ne redémarrent rien.
- **状态 / État.** CLI 六角色与看板不共用同一条编排链；真实 GPU 验收分别记录，不能用一次 API 请求代替六角色验收。La vérification de l’API ne vaut pas validation du scénario à six rôles.

入口 / Points d’entrée : [看板 / interface](../dashboard/README.md) · [工作流 / agents](../agent_system/README.md) · [复现演示 / démonstration](demo.md).

下面的旧指标选择测试只发送合成场景，保留作对照；当前看板自然对话的实际 GPU 验收入口为 `dashboard/.venv/bin/python -m dashboard.tests.gpu_acceptance`，记录问候、中文取证与指代追问、法语换州及利润边界。普通自动测试使用模型替身，不计为真实模型验收。
Le test Colab indépendant utilise uniquement des scénarios synthétiques. Le modèle sélectionne un identifiant de preuve ou s’abstient ; Python affiche les termes, les montants et la limite de causalité dans les deux langues. En cas de preuves manquantes ou de périmètre incompatible, le programme s’abstient sans appeler le modèle. Ces refus sont comptés séparément des réponses du modèle. Ce test ne valide ni CrewAI ni Streamlit de bout en bout.

```bash
colab run --gpu T4 --timeout 180 agent_system/grounded_reply.py
```

## 本地 MCP 验证 / Vérification MCP locale

从项目根目录执行；先运行 make setup，准备统计证据。 Depuis la racine, lancez make setup et préparez les résultats d’analyse.

```
.venv/bin/python -m agent_system.mcp_client --role customer
.venv/bin/python -m agent_system.mcp_client --role customer cohorts --args '{"horizon_days":30}'
```

命令启动由应用绑定角色的本地标准输入输出进程，实际发送握手、发现和调用请求；不监听端口、只读取聚合证据并返回引用和真实调用轨迹。路径由本地操作员指定，不是模型工具参数。编排器内部的任务依赖和报告审查仍保留在应用端；看板月度对话也通过此 MCP 获取经核验证据。

La commande démarre un processus local stdio lié à un rôle : initialisation, découverte et appels réels, sans port réseau. Les outils retournent des agrégats vérifiés et des références. Le choix du dossier relève de l’opérateur, pas du modèle. Le dialogue mensuel du tableau de bord utilise aussi ce MCP.
