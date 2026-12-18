# 本地分析收藏 / Analyses locales enregistrées

从看板右上角 **AI 助手** 进入，完成带已核验统计的分析，展开 **已保存分析与对照**，点击 **保存本次分析**。重开看板后仍从此处选择两项收藏并列查看；不必恢复旧对话。新建对话或更换月份、州、品类不会删除收藏，也不会把收藏证据注入新对话。

Depuis **Assistant IA**, terminez une analyse avec statistiques vérifiées, ouvrez **Analyses enregistrées et comparaison**, puis **Enregistrer cette analyse**. Après réouverture, choisissez deux favoris au même endroit, sans reprendre l’ancien dialogue. Les favoris ne deviennent jamais les preuves d’une nouvelle conversation.

保存内容是本地核验后的统计快照：月份及其上月、州、品类、五项本月指标（销售额、订单数、客单价、评分、延误率）、分母样本数、保存时的统计口径、覆盖警告标记和已有数据指纹。不保存模型解释、问题文本、原始记录、MCP执行轨迹或连接配置。数据指纹沿用会话已有文件元数据，不为收藏重读数据。收藏不会跟随当前数据更新。

Les favoris contiennent un instantané statistique vérifié : mois et mois précédent, États, catégories, cinq indicateurs du mois (ventes, commandes, panier moyen, note, retard), effectifs des dénominateurs, définitions sauvegardées, avertissement de couverture et empreinte déjà disponible. Ils ne contiennent ni texte du modèle, ni questions, données brutes, traces MCP ou configuration de connexion. Ils ne se mettent pas à jour avec les sources.

## 比较边界 / Limites de comparaison

- 两次结果只并列展示，不计算收藏之间的差额、增长率或环比。每列分别显示自己的月份、州、品类和单位；JSON 明细保留各自的统计口径及数据指纹。
- 范围、币种、口径、数据指纹不一致或缺失，以及覆盖警告，均触发明确提示。保存同范围的不同月份也只并列展示；不把两次分析自动当作相邻月份。
- 缺失值、非有限值、无金额样本、零或缺失分母显示 `—`；实际观察到的零订单数仍可显示为零。货币字段编码为 BRL，遇到其他币种不改标签、不换算，金额显示 `—`。未知评分或延误分母也显示 `—`。
- 保存与对照只访问本地收藏和内存证据，不请求模型、MCP、原始数据或密钥。AI 入口原有健康检查与普通对话行为保持原样。

Affichage côte à côte uniquement, sans différence ni taux entre favoris. Les mois, périmètres et unités restent distincts. Les différences de devise, définition, périmètre ou empreinte et les avertissements sont signalés. Donnée manquante, absence d’échantillon monétaire, dénominateur nul/inconnu ou devise non prise en charge : `—`, sans conversion. L’enregistrement et la comparaison ne demandent ni modèle, MCP, sources ni secrets ; le comportement existant du dialogue reste inchangé.

## 存储与限制 / Stockage et limites

文件为 Git 已忽略的 `dashboard/outputs/chat/analyses.json`，最多20项、2 MB，临时文件原子替换并设为0600。完全相同的快照去重；满额时拒绝新增并保留原收藏，不自动淘汰。损坏文件拒绝读取/覆盖。摘要用于检测意外损坏，不是防篡改签名。无账号、云端存储、跨机器同步或历史管理页面；当前没有删除收藏按钮。本地同一项目用户共享该收藏文件。

Fichier local ignoré par Git : `dashboard/outputs/chat/analyses.json`, 20 favoris et 2 Mo maximum, remplacement atomique et droits 0600. Doublons ignorés, fichier plein ou endommagé conservé. La somme de contrôle détecte les altérations accidentelles, sans signature d’authenticité. Aucun compte, stockage distant, synchronisation ou bouton de suppression ; les utilisateurs du même projet local partagent le fichier.

## 增量与基线依赖

本轮新增 `dashboard/analysis_history.py`、`dashboard/analysis_history_view.py`、`dashboard/tests/test_analysis_history.py` 和本文档。既有 `dashboard/monthly_chat_view.py` 仅末尾追加两行调用。

依赖上一轮尚未提交的 `dashboard/chat_store.py` 和 `monthly_chat_view.py` 会话恢复增量；它们不是 main `04db6ae` 的已有代码。若只暂存本轮文件，必须先准备该基线，或按本轮 `outputs/validation/analysis-history/incremental.patch` 应用到含该基线的工作树。不要把本轮可暂存清单当作可直接基于 main 独立合并的完整补丁。

本轮验证为合成数据驱动的 Streamlit AppTest，直接执行 `dashboard/app.py` 并点击真实 `bi_assistant` 入口。命令：

```sh
dashboard/.venv/bin/python -m unittest dashboard.tests.test_analysis_history
```

覆盖中法保存、重开、双选对照、币种/分母差异、缺样本、损坏文件、收藏与会话隔离。模型与MCP使用替身，BI加载器也替换为合成数据，并禁止 `pandas.read_csv`。未执行真实 GPU 或真人浏览器视觉验收。
