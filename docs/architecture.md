# 架构与验收 / Architecture et recette

课程原文 / Sujet de référence : [Notebook](../Projet%20-%20Fouille%20de%20donn%C3%A9es.ipynb), §4–10.

| 层 / Couche | 保留 / À conserver | 交付检查 / Recette |
|---|---|---|
| 证据 / Données et preuves | Olist 清洗与分析、预测/异常、范围与分母 / Préparation, statistiques, prévision, anomalies, périmètres et dénominateurs | 重跑指标并核对来源 / Recalculer les indicateurs et vérifier les sources |
| 编排 / Orchestration | 六个角色、一条主要 CrewAI 工作流、规则基线只作对照或明确降级 / Six rôles, un parcours CrewAI principal, règles comme référence ou repli explicite | 中法同题核对指标、角色、调用计数及错误 / Vérifier chiffres, rôles, traces et erreurs pour les mêmes questions en chinois et en français |
| 工具 / Outils | MCP 服务端和客户端；有界只读指标 / Serveur et client MCP, outils en lecture seule et paramètres bornés | 握手、发现工具、实际调用、错误/权限测试 / Initialisation, découverte, appels réels, erreurs et permissions |
| 交互 / Interface | 一个 Streamlit 入口，内含对话、图表与历史 / Une interface Streamlit, conversation, graphiques et historique | 双语、追问、会话隔离 / Deux langues, suivi et isolation des sessions |
| 推理 / Inférence | Colab GPU 只负责模型推理，不计算业务数字 / Le GPU Colab exécute le modèle, sans calculer les chiffres métier | GPU 真调用 + 真实数据证据端到端验收 / Appels GPU réels et recette de bout en bout avec preuves |

目标数据流 / Flux cible :

```
Streamlit → CrewAI (superviseur + spécialistes) → client MCP → serveur MCP → preuves Python
         ← réponse sourcée, graphique et trace ← modèle sur Colab GPU (interprétation)
```

当前：看板默认采用 `Streamlit → Qwen 范围计划 → 参数目录验证 → 本地 MCP → Qwen 解释 → Python 证据数值表` 的自然对话路径。Qwen2.5-7B-Instruct 在专用 Colab T4 以四位量化运行；模型接收问题、近期对话和聚合事实，不接收原始订单、客户 ID 或评论。模型由 Colab 常驻 HTTP 服务加载一次，本地 `ModelClient` 只调用 API，经持久 SSH 转发连接，不为每轮对话启动 CLI/脚本或下载模型；服务由独立管理命令显式启停。该路径不是六角色 CrewAI；六角色命令行的真实 GPU 联合验收仍未完成。规则主管和固定句式对话保留为显式对照。
État : le dialogue suit `Streamlit → plan Qwen → validation du périmètre → MCP local → explication Qwen → tableau chiffré Python`. Qwen2.5-7B-Instruct, quantifié sur quatre bits, reçoit questions, dialogue récent et agrégats sur un T4 dédié. Le modèle reste chargé dans un serveur HTTP résident ; le client local appelle uniquement son API via un tunnel SSH persistant. Le démarrage et l’arrêt sont gérés séparément du dialogue. Les commandes brutes, identifiants clients et avis ne sont pas transmis. Ce parcours reste distinct de CrewAI à six rôles, dont la validation GPU reste à réaliser.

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
