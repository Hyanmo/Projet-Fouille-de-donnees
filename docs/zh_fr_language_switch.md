# 中文 / Français：语言切换与开发约定

## 使用 / Utilisation

在看板左侧栏的 **语言 / Langue** 选择 **中文** 或 **Français**，无需 API、翻译服务或大模型。默认中文，选择保存在当前 Streamlit 会话中；刷新形成新会话后恢复默认。展开左上角菜单可打开侧栏。

Dans la barre latérale, sélectionnez **中文** ou **Français** sous **语言 / Langue**. La traduction est locale, sans API ni LLM. Le choix reste dans la session Streamlit ; une nouvelle session démarre en chinois.

切换语言会重新渲染页面；页面选择、日期、州和品类等筛选保持底层取值。已有分析结果不因语言变化重新运行。看板 AI 默认由 Colab Qwen2.5-7B-Instruct 理解中法自然提问与追问；命令行规则主管和看板规则基线仍使用有限词汇路由。

Le changement relance l’affichage, conserve les filtres et ne réexécute pas les analyses enregistrées. L’assistant utilise par défaut Qwen2.5-7B-Instruct sur Colab pour les questions et relances naturelles. Le superviseur de référence en ligne de commande et le mode de règles du tableau de bord conservent leur vocabulaire limité.

## 覆盖范围 / Périmètre

- 十个模块的导航、控件、说明、统计警告、指标、图表标签和展示表头；CSV 下载随当前语言展示。
- 新生成的月度诊断和六角色规则报告支持法语展示与 Markdown 下载，数字、金额、事实引用保持原值。
- 角色/工具轨迹的自然语言展示可本地化；JSON、代码、文件路径、哈希、字段名、模型名、角色 ID 和事实 ID 保持原始技术形式，便于追溯。
- 项目完成度提供法语现状摘要 `analysis_review_fr.md`。历史 Notebook、训练日志、历史中文研究报告及人工批注保留原文；没有宣称整个研究档案已翻译。传统补强历史报告在法语界面明确标注原文。

Les dix modules traduisent navigation, contrôles, avertissements, indicateurs, graphiques et tableaux. Les exports CSV suivent la langue affichée. Les rapports courants du diagnostic et des workflows de règles disposent d’un affichage et d’un téléchargement français. Valeurs, montants et références restent identiques. JSON, identifiants, schémas, chemins et empreintes conservent leur forme technique. Les archives de recherche restent dans leur langue d’origine.

## 输入示例 / Questions prises en charge

| 中文 | Français |
|---|---|
| 30天客户复购率如何？ | Quel est le taux de réachat des clients à 30 jours ? |
| 销售预测准确吗，有什么建议？ | Les prévisions des ventes sont-elles précises ? Des recommandations ? |
| 延误与差评有什么关系？ | Quel lien entre les retards et les notes faibles ? |
| 为什么销售下降？请给建议 | Pourquoi les ventes baissent-elles ? Donnez des recommandations. |
| 只分析预测，不分析客户 | Analysez les prévisions ; n’analysez pas les clients. |

支持30/60/90天完整随访；利润、现实未来或指定局部范围等不支持问题仍应返回范围/证据限制。法语有重音和无重音形式均可，复杂否定、指代及未收录同义词不保证识别。未识别时应请求澄清，不默认全跑。

Le suivi complet prend en charge 30/60/90 jours. Les demandes hors périmètre restent refusées explicitement. Les accents sont normalisés ; les négations complexes et synonymes inconnus ne sont pas garantis. Un thème inconnu demande une clarification.

## 实现约定 / Conventions techniques

| 文件 / Fichier | 用途 / Fonction |
|---|---|
| `dashboard/i18n.py` | 显式 Streamlit 展示适配、稳定控件 key、图表/表格副本翻译 / adaptation de présentation |
| `dashboard/locales/fr.json` | 中文原文到法语的静态词条 / catalogue de phrases |
| `dashboard/locales/fr_templates.json` | 含动态数字的完整句式，允许调整词序 / modèles de phrases avec valeurs |
| `agent_system/languages.py` | 法语词汇到既有路由主题的规范化 / normalisation lexicale du routage |
| `dashboard/tests/test_i18n.py` | 切换、数据不变、报告和路由验证 / tests de localisation |

新增界面文字时，将中文原文与法语译文按 JSON 键值对加入词典。动态报告句子使用 `{0}`、`{1}` 等位置占位符；译文必须保留全部占位符。不要翻译后再做数值计算、分组、筛选或证据校验。不可直接修改 Streamlit 全局模块；使用现有显式适配器。选项通过 `format_func` 展示法语，返回值仍为原始值，避免破坏分支与筛选。

Ajoutez les nouvelles phrases au JSON et conservez tous les paramètres positionnels des modèles JSON. Ne calculez ni ne validez les preuves sur des données traduites. Les options restent canoniques et leur libellé passe par `format_func` ; le module Streamlit global n’est pas modifié.

命令行规则问题原文保留到 `run.json`，仅路由匹配使用规范化副本。界面翻译不调用模型；AI 对话默认使用 GPU，会向 Colab 发送问题、近期对话及聚合证据，详见看板说明。

La question originale des workflows de règles reste dans `run.json`. La traduction de l’interface est locale ; l’assistant conversationnel utilise le GPU et transmet questions, dialogue récent et preuves agrégées à Colab.

## 验证 / Vérification

从项目根目录执行 / Depuis la racine :

```bash
dashboard/.venv/bin/python -m unittest discover -s dashboard/tests -v
agent_system/.venv/bin/python -m unittest discover -s agent_system/tests -v
```

分别切换十个模块，检查图例、提示、表格和 CSV；在六角色页使用上方中法问题核对选中角色、工具范围与随访天数。数值、来源哈希、事实引用和模型调用数应一致。

Vérifiez les dix modules dans les deux langues, les graphiques et exports. Les questions équivalentes doivent sélectionner les mêmes rôles et horizons. Les valeurs, empreintes, références et nombres d’appels de modèle doivent rester identiques.
