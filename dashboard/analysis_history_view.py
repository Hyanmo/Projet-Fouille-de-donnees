"""Small bilingual history panel inside the existing AI entry point."""
import streamlit as st
from dashboard import analysis_history as store


def analysis_history_view(session, fr=False):
    def t(zh, french):
        return french if fr else zh

    with st.expander(t("已保存分析与对照", "Analyses enregistrées et comparaison")):
        st.caption(t("仅本机，最多20项；新建对话不删除收藏。保存和对照不调用模型、不读取数据源。仅并列展示，不计算两次分析间的环比。",
                     "Sur cet ordinateur, 20 analyses maximum ; une nouvelle conversation conserve les favoris. Aucun appel au modèle ni lecture des sources pour enregistrer ou comparer. Présentation côte à côte, sans taux de variation entre analyses."))
        try:
            store.candidate(session)
            ready = True
        except (ValueError, KeyError, TypeError):
            ready = False
        if st.button(t("保存本次分析", "Enregistrer cette analyse"), key="save_analysis", disabled=not ready):
            try:
                added = store.save(session)
                st.success(t("分析已保存。" if added else "此快照已保存。",
                             "Analyse enregistrée." if added else "Cet instantané est déjà enregistré."))
            except (OSError, ValueError, KeyError, TypeError):
                st.warning(t("保存失败（文件损坏、已满或不可写）；原收藏保留。",
                             "Échec (fichier endommagé, plein ou inaccessible) ; les favoris sont conservés."))
        if not ready:
            st.caption(t("先完成一次具有已核验统计的分析，再保存。", "Terminez une analyse avec statistiques vérifiées avant de l’enregistrer."))
        try:
            entries = store.load()
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            st.warning(t("本地分析收藏无法读取；文件未被覆盖。", "Favoris locaux illisibles ; le fichier reste intact."))
            return
        if not entries:
            st.info(t("尚无已保存分析。", "Aucune analyse enregistrée."))
            return

        def label(identifier):
            entry = next(e for e in entries if e["id"] == identifier)
            r = entry["request"]
            return f'{r["month"]} · {", ".join(r["states"]) or t("全部州", "tous les États")} · {", ".join(r["categories"]) or t("全部品类", "toutes les catégories")} · {entry["saved_at"]} · {identifier[:8]}'

        ids = [e["id"] for e in entries]
        selected = st.multiselect(t("选择两个已保存分析", "Choisir deux analyses enregistrées"), ids,
                                  format_func=label, max_selections=2, key="compare_analyses")
        if len(selected) != 2:
            st.caption(t("请选择两项以并列查看。", "Sélectionnez deux analyses pour les afficher côte à côte."))
            return
        left, right = [next(e for e in entries if e["id"] == identifier) for identifier in selected]
        if not store.same_basis(left, right):
            st.warning(t("范围、币种、统计口径或数据指纹不一致/缺失，或有覆盖警告：仅并列查看，不能当作同口径环比。",
                         "Périmètres, devises, définitions ou empreintes de données différents/absents, ou couverture incertaine : lecture côte à côte uniquement, aucune variation à périmètre constant."))
        else:
            st.caption(t("州、品类和统计口径一致；月份分别标注，仍只并列展示历史快照。",
                         "États, catégories et définitions identiques ; les mois restent distincts. Instantanés historiques présentés côte à côte."))
        st.caption(t("标准口径：有效销售、所选商品行金额（不含运费）、订单去重；客单价分母为订单数，评分分母为有评分订单，延误率分母为有效配送订单。实际保存口径见各列。缺证据、无金额样本或币种/分母不支持时显示 —，不换算。",
                     "Définitions standard : ventes admissibles, lignes choisies hors livraison, commandes distinctes ; panier par commande, note par commande notée, retard par livraison admissible. Définitions réellement sauvegardées dans chaque colonne. Preuve ou échantillon absent, devise/dénominateur non pris en charge : —, sans conversion."))
        for column, entry in zip(st.columns(2), (left, right)):
            with column:
                st.text(label(entry["id"]))
                st.caption(t("保存时间为 UTC；统计月份与页面筛选独立。", "Horodatage UTC ; mois indépendant des filtres BI."))
                if entry["warnings"]:
                    st.warning(t("此快照带数据覆盖或样本警告，不能据此判断完整月变化。",
                                 "Cet instantané comporte un avertissement de couverture ou d’échantillon ; il ne permet pas de conclure sur un mois complet."))
                for metric in store.METRICS:
                    key, zh, french, unit, denominator = metric
                    number = store.value(entry, metric)
                    shown = "—" if number is None else f'{number * (100 if unit == "%" else 1):,.2f}'
                    display_unit = t("单", "commandes") if unit == "orders" else unit
                    if unit == "BRL/order":
                        display_unit = t("BRL/单", "BRL/commande")
                    st.metric(f'{french if fr else zh} ({display_unit})', shown)
                    if denominator:
                        count = entry["facts"].get(denominator)
                        st.caption(t("分母样本数：", "Effectif du dénominateur : ") + (str(count) if store.number(count) else "—"))
                st.json(dict(periods=entry["periods"], scope=entry["scope"], data_revision=entry.get("data_revision")), expanded=False)
