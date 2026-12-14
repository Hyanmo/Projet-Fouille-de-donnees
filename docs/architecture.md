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

当前：规则主管与统计看板可运行；月度 CrewAI 命令行已接通真实 MCP，由应用先读取一份一致的快照，再向各角色分发只读证据；自由对话和 GPU 端到端验收尚未完成。
État : tableau de bord et superviseur à règles exécutables ; le diagnostic mensuel CrewAI en ligne de commande lit un instantané cohérent via MCP puis distribue les preuves en lecture seule. La conversation libre et la validation GPU de bout en bout restent à livrer.

独立 Colab GPU 测试只发送合成场景。模型从可用证据代号中选一项或拒答，程序负责中法术语、金额和非因果限制。缺失证据或范围不符时程序直接拒答，不调用模型。测试单独记录模型通过率，程序拒答不算作模型通过。这不是 CrewAI 或看板 GPU 端到端验收。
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

命令启动由应用绑定角色的本地标准输入输出进程，实际发送握手、发现和调用请求；不监听端口、只读取聚合证据并返回引用和真实调用轨迹。路径由本地操作员指定，不是模型工具参数。编排器内部的任务依赖和报告审查仍保留在应用端。中法看板目前继续使用原有规则路径，不声称已使用 MCP。

La commande démarre un processus local stdio lié à un rôle : initialisation, découverte et appel réels, sans port réseau. Les outils ne retournent que des agrégats vérifiés et des références. Le choix du dossier relève de l’opérateur local, pas du modèle. La coordination des tâches et la validation du rapport restent dans l’application. Le tableau de bord utilise encore son parcours de référence.
