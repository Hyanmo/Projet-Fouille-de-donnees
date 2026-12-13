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

当前：规则主管与统计看板可运行；MCP、自由对话和 CrewAI 全链路 GPU 验收尚未完成。
État : tableau de bord et superviseur à règles exécutables ; MCP, conversation libre et validation GPU de bout en bout avec CrewAI restent à livrer.

本机 CLI 的独立 GPU 测试使用合成题，无 Olist 数据或凭据。测试成功不代表整套系统完成。
Le test GPU CLI utilise des questions synthétiques, sans données Olist ni secrets ; il ne valide pas l’application complète.

```bash
colab run --gpu T4 --timeout 180 agent_system/colab_smoke.py
```
