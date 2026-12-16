# Démonstration reproductible · 可复现演示

## Préparer le projet · 准备项目

Depuis la racine d'un nouveau clone / 在干净克隆的项目根目录执行（Python 3.11）：

1. Placez les CSV Olist dans `traditional_analysis/data/raw/` / 按[数据说明](../traditional_analysis/data/README.md)放入原始 CSV。
2. `make setup-data && make data`：再生成清洗表、预测与补强证据 / régénère les tables, les prévisions et les preuves. Sur Mac Intel, si XGBoost ne trouve pas OpenMP, cette installation configure la bibliothèque uniquement dans l’environnement virtuel du projet. / Intel Mac 缺 OpenMP 时只修复项目虚拟环境，不安装系统库。
3. `make setup-agents && make test-agents`：单独安装并实际测试 CrewAI / installe et teste CrewAI, sans modèle externe.
4. `make app` → `http://127.0.0.1:8501`. Les chapitres Notebook 01–07 restent la trace d'exploration, de sélection de modèles et de réentraînement / Notebook 保留分析与调参过程。要重建情感 V2 必须另行准备本地人工标注（见[传统分析说明](../traditional_analysis/README.md)）。

## 1. BI et dialogue sans GPU · BI 与无 GPU 对话

Réglez la fin de période au **30/06/2018**, l’État sur **São Paulo (SP)** et les catégories sur **Toutes**. Ouvrez **Assistant IA → Options et accès aux données → Référence · phrases fixes**. / 将结束日期设为 **2018-06-30**，州选 **SP**，品类选全部，在 **AI 助手 → 选项与数据权限** 选 **规则基线**。

| Tour | Français | 中文 | Contrôle |
|---|---|---|---|
| 1 | Comment les ventes ont-elles évolué ? | 本月销售额如何变化？ | Juin / mai : **−84 031,42 BRL** ; graphique et source MCP / 有对比图与 MCP 来源。 |
| 2 | Et le panier moyen ? | 那客单价呢？ | Périmètre réutilisé / 复用本轮范围。 |
| 3 | Quel est le bénéfice ? | 利润是多少？ | Données insuffisantes ; pas de bénéfice inventé / 缺成本，不把销售额当利润。 |

Changez **语言 / Langue** pour rejouer l'exemple dans l'autre langue. Les échanges précédents restent visibles tant que la session et le périmètre restent actifs ; l'historique n'est pas persisté. / 切换语言后可重复演示；对话历史仅保留在当前会话。

## 2. Contrôle du superviseur et piste d’audit · 主管补查与执行记录

```bash
.venv/bin/python -m agent_system.cli --month 2018-09 --state SP --mode reference --language fr
.venv/bin/python -m agent_system.cli --workflow supervised --question '30天客户复购率如何？'
```

Le premier exemple distingue les jours avec vente dans le périmètre des jours avec commande dans la source entière. Le zéro de septembre n’établit pas un effondrement. Le second montre pourquoi le superviseur sélectionne l’analyste clientèle et écarte les rôles non pertinents. / 第一例展示覆盖补查与拒绝把零值当作销售崩跌；第二例展示主管选择角色和跳过原因。

Les sorties du premier parcours sont dans `agent_system/outputs/sales_diagnosis/`, celles du second dans `agent_system/outputs/supervised_workflow/`. Ouvrez `run.json` pour voir les outils et décisions, puis `evidence.json` pour vérifier dates, périmètre et valeurs. / 从运行记录核对工具、分派和证据，而不只看最终文字。

## 3. Modèle optionnel · 可选真实模型

- Interface GPU : lancer l’API Colab avec `.venv/bin/python -m agent_system.model_service start` (CLI Colab authentifiée), attendre `status: ready`, puis choisir le mode **Modèle**. Voir [commandes et données transmises](../dashboard/README.md). Ne laissez pas tourner un GPU démarré uniquement pour la démo : `.venv/bin/python -m agent_system.model_service stop`. / 使用已认证的 Colab CLI 启动，等待就绪后切回大模型；仅为演示启动时，结束后释放。
- CrewAI : après installation et [configuration explicite du fournisseur](../agent_system/README.md#后续接模型), lancer `agent_system/.venv/bin/python -m agent_system.cli --month 2018-06 --mode crew --language fr`. Ce parcours publie uniquement les constats sélectionnés dans le catalogue vérifié ; inspectez séparément `mcp_trace` et `tool_trace`. / 六角色需单独配置，核对本地 MCP 与角色工具两种轨迹。Les tests sans modèle ne valident pas le GPU. / 无模型测试不算 GPU 验收。
