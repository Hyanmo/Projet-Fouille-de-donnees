"""Streamlit entry point for the scoped MCP conversation."""
import pandas as pd
import plotly.express as px
import streamlit as st

from agent_system.colab_selector import ColabSelector, executable
from agent_system.monthly_chat import reply, request_key
from dashboard.i18n import language


def monthly_chat_view(outputs, request, chart):
    fr = language() == "fr"

    def t(zh, french):
        return french if fr else zh

    with st.expander(t("选项与数据权限", "Options et accès aux données")):
        st.caption(t("MCP 只读取本地预处理数据和统计表，不写入文件。Colab 只接收限定问题，不接收 Olist 数据。",
                     "Le MCP lit les données préparées et les statistiques locales, sans écriture. Colab ne reçoit que des questions limitées, sans données Olist."))
        colab = executable()
        use_gpu = st.checkbox(t("用 Colab GPU 处理追问", "Utiliser le GPU Colab pour les relances"),
                              key="monthly_chat_gpu", disabled=not colab)
        if not colab:
            st.caption(t("未找到 Colab CLI，可继续使用本地模式。",
                         "CLI Colab introuvable ; le mode local reste disponible."))
    states = ", ".join(request.states) or t("全部", "tous")
    categories = ", ".join(request.categories) or t("全部", "toutes")
    st.caption(t(f"月份 {request.month}（对比上月） · 州 {states} · 品类 {categories}",
                 f"Mois {request.month} (contre le mois précédent) · États : {states} · Catégories : {categories}"))
    key = request_key(request)
    session = st.session_state.get("monthly_chat")
    if session is None or session["key"] != key:
        if session is not None:
            st.caption(t("筛选已更改，开始新对话。", "La sélection a changé : nouvelle conversation."))
        session = dict(key=key, turns=[], snapshot=None)
    if session["turns"] and st.button(t("清空对话", "Effacer le dialogue"), key="clear_monthly_chat"):
        session = dict(key=key, turns=[], snapshot=None)
    history = st.container(height=420, autoscroll=True, key="assistant_history", border=False)
    question = st.chat_input(t("询问当前范围的销售变化", "Posez une question sur les ventes"), key="monthly_chat_question", max_chars=500)
    if question and question.strip():
        with st.spinner(t("正在核对本地证据…", "Vérification des preuves locales…")):
            selector = ColabSelector(colab) if use_gpu and colab else None
            answer, session["snapshot"] = reply(
                question, request, outputs, language(), session["snapshot"], selector=selector
            )
        session["turns"] = (session["turns"] + [(question, answer)])[-20:]
    st.session_state["monthly_chat"] = session
    labels = {
        "mcp": t("已核验本地 MCP", "MCP local vérifié"),
        "snapshot": t("复用本对话的已核验证据", "Preuves vérifiées du dialogue"),
        "guard": t("证据边界检查", "Contrôle du périmètre des preuves"),
        "gpu": t("Colab GPU 选择指标", "Indicateur sélectionné par le GPU Colab"),
        "gpu_abstained": t("GPU 弃答或选择不匹配", "Abstention ou choix GPU incohérent"),
        "gpu_unavailable": t("未取得可验证的 GPU 结果", "Résultat GPU non vérifié"),
    }
    with history:
        if not session["turns"]:
            st.subheader(t("想了解这个月的哪些变化？", "Que voulez-vous savoir sur ce mois ?"))
            st.caption(t("试试「比较这个月的销售额」，再问「那客单价呢？」",
                         "Essayez « Compare les ventes de ce mois », puis « Et le panier moyen ? »."))
        for i, (prompt, answer) in enumerate(session["turns"]):
            with st.chat_message("user"):
                st.text(prompt)
            with st.chat_message("assistant"):
                st.markdown(answer["text"])
                calls = answer["model_calls"]
                call_label = (t("模型调用：未确认", "Appels au modèle : non confirmés") if calls is None
                              else t(f"模型调用：{calls}", f"Appels au modèle : {calls}"))
                st.caption(f'{labels[answer["source"]]} · {call_label}')
                if answer.get("gpu"):
                    st.caption(f'{answer["gpu"]["device"]} · {answer["gpu"]["model"]}')
                if answer["chart"]:
                    date = t("月份", "Mois")
                    sales = t("商品销售额 BRL", "Ventes de marchandises (BRL)")
                    frame = pd.DataFrame(answer["chart"], columns=[date, sales])
                    chart(px.bar(frame, x=date, y=sales), f"monthly_chat_chart_{i}")
                if answer.get("facts") or answer.get("mcp"):
                    with st.expander(t("证据与执行记录", "Preuves et journal d’exécution")):
                        st.code(", ".join(answer.get("facts", [])))
                        if answer.get("mcp"):
                            st.json(answer["mcp"])
