"""Streamlit entry point for the scoped MCP conversation."""
import pandas as pd
import plotly.express as px
import streamlit as st

from agent_system.chat_backend import ModelClient, connection
from agent_system.conversation import reply_model
from agent_system.model_service import health
from agent_system.monthly_chat import reply, request_key
from dashboard.i18n import language
from dashboard import chat_store


def monthly_chat_view(outputs, request, chart, catalog):
    fr = language() == "fr"

    def t(zh, french):
        return french if fr else zh

    key = request_key(request)
    restored = False
    dirty = False
    new, resume = st.columns(2)
    if new.button(t("新建对话", "Nouvelle conversation"), key="new_monthly_chat"):
        st.session_state["monthly_chat"] = chat_store.new_session(
            request, st.session_state.get("assistant_backend", "model"))
        dirty = True
    if resume.button(t("恢复上次对话", "Reprendre la dernière conversation"), key="restore_monthly_chat"):
        try:
            saved = chat_store.load_session(outputs, catalog)
            if saved is not None:
                # The explicit restore restores the dialogue's own scope. BI filters stay separate.
                saved["key"] = key
                st.session_state["monthly_chat"] = saved
                st.session_state["assistant_backend"] = saved["mode"]
                restored = True
            else:
                st.info(t("尚无本地对话。", "Aucune conversation locale enregistrée."))
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            st.warning(t("本地对话无法恢复，请新建对话。", "Impossible de reprendre le dialogue local ; créez une conversation."))
    st.caption(t("仅在本机保存最近对话（最多二十轮）、范围和聚合证据。请勿在问题中输入秘密或原始记录。新建对话会替换保存记录。",
                 "Le dernier dialogue (vingt échanges au maximum), son périmètre et ses preuves agrégées restent sur cet ordinateur. Ne saisissez ni secrets ni données brutes. Une nouvelle conversation remplace la sauvegarde."))

    with st.expander(t("选项与数据权限", "Options et accès aux données")):
        mode = st.selectbox(t("对话方式", "Mode de dialogue"), ["model", "rules"], key="assistant_backend",
                            format_func=lambda value: t("大模型 · 自然对话", "Modèle · conversation libre")
                            if value == "model" else t("规则基线 · 固定句式", "Référence · phrases fixes"))
        st.caption(t("大模型通过 Colab GPU 理解问题和生成回答，会接收问题、最近对话及聚合统计；不发送原始订单、客户资料或评论。MCP 只读本地数据。",
                     "Le modèle sur GPU Colab reçoit les questions, le dialogue récent et les statistiques agrégées, sans commandes brutes, données clients ni avis. Le MCP est en lecture seule."))
        st.caption(t("模型常驻 Colab，本地通过 API 请求；聊天不会重启 GPU 或重新下载模型。",
                     "Le modèle reste actif sur Colab ; le dialogue utilise son API sans redémarrage ni téléchargement."))
        if not connection().get("base_url"):
            st.caption(t("模型 API 尚未配置，请先启动常驻服务。", "API non configurée ; démarrez le service résident."))
        backend = st.session_state.get("chat_model_backend")
        if backend is not None and getattr(backend, "transport", None) != "http":
            if backend.__class__.__name__ == "ColabChat":
                backend.close()
            backend = None
            st.session_state.pop("chat_model_backend", None)
    if mode == "model":
        status = health().get("status")
        st.caption({"ready": t("模型 API：已就绪 · Colab 常驻", "API prête · modèle résident Colab"),
                    "loading": t("模型 API：正在加载模型", "API : chargement du modèle"),
                    "error": t("模型 API：加载失败，请检查服务日志", "API : chargement échoué, vérifiez le journal")}.get(
                        status, t("模型 API：暂不可达", "API du modèle inaccessible")))
    session = st.session_state.get("monthly_chat")
    if session is None or session["key"] != key or session.get("mode") != mode:
        if session is not None:
            st.caption(t("筛选已更改，开始新对话。", "La sélection a changé : nouvelle conversation."))
            dirty = True
        session = chat_store.new_session(request, mode)
    active_request = chat_store.scope_request(chat_store.active_scope(session))
    scope_caption = st.empty()
    if restored:
        st.success(t("已恢复上次对话；追问沿用显示的对话范围，页面筛选不变。",
                     "Dialogue repris ; les relances utilisent ce périmètre, sans modifier les filtres BI."))
    history = st.container(height=420, autoscroll=True, key="assistant_history", border=False)
    question = st.chat_input(t("直接说你想了解什么，也可以接着追问", "Posez votre question ou poursuivez le dialogue"), key="monthly_chat_question", max_chars=1000)
    if question and question.strip():
        dirty = True
        with st.spinner(t("正在请求模型并核对证据…" if mode == "model" else "正在核对本地证据…",
                          "Appel au modèle et vérification…" if mode == "model" else "Vérification des preuves locales…")):
            if mode == "model":
                if backend is None:
                    backend = ModelClient()
                    st.session_state["chat_model_backend"] = backend
                answer, session["snapshot"] = reply_model(
                    question, active_request, outputs, language(), session["snapshot"],
                    backend=backend, history=session["turns"], catalog=catalog)
            else:
                answer, session["snapshot"] = reply(question, active_request, outputs, language(), session["snapshot"])
        session["turns"] = (session["turns"] + [(question, answer)])[-20:]
    st.session_state["monthly_chat"] = session
    scope = chat_store.scope_request(chat_store.active_scope(session))
    states = ", ".join(scope.states) or t("全部", "tous")
    categories = ", ".join(scope.categories) or t("全部", "toutes")
    scope_caption.caption(t(f"对话范围：月份 {scope.month}（对比上月） · 州 {states} · 品类 {categories}",
                            f"Périmètre du dialogue : mois {scope.month} (contre le mois précédent) · États : {states} · Catégories : {categories}"))
    if dirty:
        try:
            chat_store.save_session(session, outputs)
        except (OSError, ValueError, TypeError):
            st.warning(t("本地保存失败，本次对话仍可继续。", "Échec de la sauvegarde locale ; le dialogue peut continuer."))
    labels = {
        "mcp": t("已核验本地 MCP", "MCP local vérifié"),
        "snapshot": t("复用本对话的已核验证据", "Preuves vérifiées du dialogue"),
        "guard": t("证据边界检查", "Contrôle du périmètre des preuves"),
        "gpu": t("Colab GPU 选择指标", "Indicateur sélectionné par le GPU Colab"),
        "gpu_abstained": t("GPU 弃答或选择不匹配", "Abstention ou choix GPU incohérent"),
        "gpu_unavailable": t("未取得可验证的 GPU 结果", "Résultat GPU non vérifié"),
        "model": t("大模型自然对话", "Conversation avec le modèle"),
        "model_error": t("大模型或证据核验未完成", "Modèle ou vérification indisponible"),
    }
    with history:
        if not session["turns"]:
            st.subheader(t("有什么想了解的？", "Que souhaitez-vous savoir ?"))
            st.caption(t("试试「帮我看看销售为什么变差了」「换成圣保罗六月呢？」「说得简单点」。对话中改范围不会修改 BI 筛选。",
                         "Essayez « Qu’est-ce qui a changé ? », « Et São Paulo en juin ? », « Explique plus simplement ». Le dialogue ne modifie pas les filtres BI."))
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
                if answer.get("processing_trace"):
                    from agent_system.crew_chat import trace_lines
                    with st.expander(t("本次处理轨迹", "Déroulement de cet échange")):
                        for line in trace_lines(answer['processing_trace'], language()):
                            st.text(line)
                if not answer.get("processing_trace") and (answer.get("facts") or answer.get("mcp")):
                    with st.expander(t("证据与执行记录", "Preuves et journal d’exécution")):
                        st.code(", ".join(answer.get("facts", [])))
                        if answer.get("mcp"):
                            st.json(answer["mcp"])
    from dashboard.analysis_history_view import analysis_history_view
    analysis_history_view(session, fr)
