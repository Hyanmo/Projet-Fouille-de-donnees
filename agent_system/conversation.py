"""Model-led, multi-turn monthly investigation with validated MCP evidence."""
import asyncio
from calendar import monthrange
from dataclasses import asdict
from datetime import date, timedelta
import json
import math
from pathlib import Path
import re

from .chat_backend import ChatUnavailable
from .diagnosis import DiagnosisRequest, validate_evidence
from .crew_findings import check_selection, review_catalog
from .grounded_reply import format_number
from .mcp_client import EvidenceMCPError, monthly_evidence
from .monthly_chat import request_key


def json_object(raw):
    raw = raw.strip()
    # Accept a JSON object in a Markdown fence or after a short model preface.
    # Only the object is used; surrounding text cannot become a tool command.
    start = raw.find("{")
    if start < 0:
        raise ValueError("Missing JSON object")
    result, end = json.JSONDecoder().raw_decode(raw[start:])
    if "{" in raw[start + end:]:
        raise ValueError("Ambiguous multiple JSON objects")
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


def history_messages(turns):
    messages = []
    for question, answer in turns[-6:]:
        # Scope is supplied separately. Do not feed stale numeric tables back
        # as assistant prose or encourage the model to copy their style.
        explanation = re.sub(r"^\*\*[^\n]+\*\*\n\n", "", answer["text"])
        explanation = explanation.split("\n\n|", 1)[0]
        messages.extend([{"role": "user", "content": question[:1000]},
                         {"role": "assistant", "content": explanation[:1800]}])
    return messages


def validate_plan(plan, request, catalog):
    if plan.get("action") in {"chat", "clarify"}:
        if not isinstance(plan.get("message"), str) or not plan["message"].strip():
            raise ValueError("Missing conversational response")
        return None
    if plan.get("action") != "monthly":
        raise ValueError("Unsupported model action")
    scope = plan.get("scope")
    if not isinstance(scope, dict) or set(scope) - {"month", "states", "categories"}:
        raise ValueError("Invalid scope schema")
    # Omitted fields mean unchanged, never an invented broader scope.
    scope = {**asdict(request), **scope}
    for key in ("states", "categories"):
        if key not in plan["scope"]:
            scope[key] = list(scope[key])
    if scope["month"] not in catalog["months"]:
        raise ValueError("Month outside data coverage")
    for key in ("states", "categories"):
        values = scope[key]
        if (not isinstance(values, list) or len(values) > len(catalog[key])
                or any(not isinstance(value, str) or value not in catalog[key] for value in values)
                or len(set(values)) != len(values)):
            raise ValueError("Invalid scope selection")
    return DiagnosisRequest(scope["month"], tuple(scope["states"]), tuple(scope["categories"]))


def atomic_facts(evidence):
    """Retain scalar facts and top contributors, exclude full tables and provenance paths."""
    result = {}

    def flatten(prefix, value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key != "all_groups":
                    flatten(f"{prefix}.{key}", child)
        elif isinstance(value, list):
            for i, child in enumerate(value[:5]):
                flatten(f"{prefix}.{i}", child)
        elif value is None or isinstance(value, (str, bool, int, float)):
            if not isinstance(value, float) or math.isfinite(value):
                result[prefix] = value

    for key, value in evidence["facts"].items():
        flatten(key, value)
    flatten("periods", evidence["periods"])
    f = evidence["facts"]
    for metric, old, new in (("sales.aov_change_brl", "sales.previous_aov_brl", "sales.current_aov_brl"),
                             ("sales.order_count_change", "sales.previous_orders", "sales.current_orders")):
        if all(isinstance(f.get(key), (int, float)) for key in (old, new)):
            result[metric] = f[new] - f[old]
    return result


def validate_narrative(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing explanation")
    if re.search(r"\d|\[\[|百分之|[一二三四五六七八九十百千万半]+(?:倍|成|元|个百分点)", text):
        raise ValueError("Numeric claims belong in the verified data table")
    return text.strip()


def business_view(evidence, topics, language):
    """Python owns numeric labels and values; the model cannot rebind them."""
    fr = language == "fr"
    f = atomic_facts(evidence)
    selected = set(topics) & {"overview", "orders", "aov", "customers", "satisfaction", "categories", "regions"}
    selected = selected or {"overview"}
    fields = []
    if "overview" in selected:
        fields.extend([("销售额 BRL", "Ventes BRL", "sales.previous_brl", "sales.current_brl", False),
                       ("订单数", "Commandes", "sales.previous_orders", "sales.current_orders", False),
                       ("客单价 BRL", "Panier moyen BRL", "sales.previous_aov_brl", "sales.current_aov_brl", False)])
    if "orders" in selected and "overview" not in selected:
        fields.append(("订单数", "Commandes", "sales.previous_orders", "sales.current_orders", False))
    if "aov" in selected and "overview" not in selected:
        fields.append(("客单价 BRL", "Panier moyen BRL", "sales.previous_aov_brl", "sales.current_aov_brl", False))
    if "customers" in selected:
        fields.extend([("购买客户数", "Clients acheteurs", "customers.previous", "customers.current", False),
                       ("月内复购率", "Réachat dans le mois", "customers.previous_repeat_rate", "customers.current_repeat_rate", True)])
    if "satisfaction" in selected:
        fields.extend([("平均评分", "Note moyenne", "satisfaction.previous_rating", "satisfaction.current_rating", False),
                       ("有效评分订单", "Commandes notées", "satisfaction.previous_reviewed_orders", "satisfaction.current_reviewed_orders", False),
                       ("配送延误率", "Taux de retard", "satisfaction.previous_late_rate", "satisfaction.current_late_rate", True),
                       ("有效配送订单", "Livraisons admissibles", "satisfaction.previous_valid_delivery_orders", "satisfaction.current_valid_delivery_orders", False)])
    observations, rows, refs = [], [], []
    def display(value, rate=False):
        if value is None:
            return "不可用" if not fr else "indisponible"
        if rate:
            return format_number(value * 100, language) + "%"
        if type(value) is int:
            return f"{value:,}".replace(",", "\u202f") if fr else f"{value:,}"
        return format_number(value, language)
    for zh, french, previous, current, rate in fields:
        old, new = f.get(previous), f.get(current)
        delta = new - old if old is not None and new is not None else None
        direction = "unknown" if delta is None else "decline" if delta < -.000001 else "increase" if delta > .000001 else "unchanged"
        label = french if fr else zh
        change = display(delta * 100 if rate and delta is not None else delta)
        if rate and delta is not None:
            change += " pp" if fr else " 个百分点"
        rows.append([label, display(old, rate), display(new, rate), change])
        observations.append(dict(metric=label, direction=direction, previous=old, current=new, change=delta))
        refs.extend([previous, current])
        if current == "sales.current_brl":
            refs.append("sales.change_brl")
    for topic, key, zh, french in [
        ("orders", "sales.order_count_effect_brl", "订单量对销售额的贡献 BRL", "Contribution du volume aux ventes BRL"),
        ("aov", "sales.aov_effect_brl", "客单价对销售额的贡献 BRL", "Contribution du panier aux ventes BRL")]:
        if (topic in selected or "overview" in selected) and key in f:
            value = f[key]
            rows.append([french if fr else zh, "—", "—", display(value)])
            observations.append(dict(metric=french if fr else zh, value=value,
                                     definition=("Contribution arithmétique à la variation des ventes ; ni variation du montant par commande, ni effet causal."
                                                 if fr else "销售额变动的算术贡献，不是每单金额变化或因果效应")))
            refs.append(key)
    header = ["Indicateur", "Mois précédent", "Mois courant", "Variation"] if fr else ["指标", "上月", "本月", "变化"]
    table = ["| " + " | ".join(header) + " |", "| --- | ---: | ---: | ---: |"] if rows else []
    table.extend("| " + " | ".join(row) + " |" for row in rows)
    for topic, dimension, zh, french in [("categories", "category", "品类变化", "Variation par catégorie"),
                                        ("regions", "customer_state", "地区变化", "Variation par État")]:
        if topic not in selected and not (topic == "categories" and "overview" in selected):
            continue
        groups = evidence["facts"][f"breakdown.{dimension}"]
        declines = groups["largest_declines"][:3]
        increases = groups["largest_increases"][:3] if topic in selected else []
        if declines or increases:
            observations.append(dict(dimension=dimension, largest_declines=declines, largest_increases=increases))
            refs.append(f"breakdown.{dimension}")
            table.extend(["", "**" + (french if fr else zh) + "**", "",
                          "| Groupe | Variation BRL |" if fr else "| 分组 | 变化额 BRL |", "| --- | ---: |"])
            for row in declines + increases:
                group = str(row[dimension]).replace("_", "\\_")
                table.append(f"| {group} | {display(row['变化额'])} |")
    if any(key in refs for key in ("sales.order_count_effect_brl", "sales.aov_effect_brl")):
        table.extend(["", "Les contributions sont une décomposition arithmétique, sans preuve de causalité. Les ventes excluent la livraison."
                      if fr else "贡献是销售额变化的算术分解，不证明因果关系。商品销售额不含运费。"])
    return observations, "\n".join(table), list(dict.fromkeys(refs))


def conclusion_catalog(evidence, topics, language):
    """License statements from this snapshot; never trust a model's qualitative claim."""
    validate_evidence(evidence)
    fr = language == "fr"
    f = evidence["facts"]
    change = f["sales.current_brl"] - f["sales.previous_brl"]
    direction = "decline" if change < -.005 else "increase" if change > .005 else "unchanged"
    if not math.isfinite(change) or evidence["direction"] != direction:
        raise ValueError("Inconsistent sales direction")
    base = review_catalog(evidence, language)
    if evidence["warnings"]:
        return {"coverage_limit": base["coverage_limit"]}
    observations, _, refs = business_view(evidence, topics, language)
    catalog = {}
    if "overview" in topics:
        catalog["sales_total"] = base["sales_total"]
    labels = {"decline": ("下降", "en baisse"), "increase": ("上升", "en hausse"),
              "unchanged": ("保持不变", "stable"), "unknown": ("缺少可比较证据", "non comparable faute de données")}
    for i, row in enumerate(observations):
        if "direction" in row:
            state = row["direction"]
            text = (f"{row['metric']} : {labels[state][1]}." if fr else
                    f"{row['metric']}{labels[state][0]}。")
            catalog[f"metric_{i}_{state}"] = dict(text=text, evidence_refs=refs)
        elif "dimension" in row:
            # Rankings and amounts stay in the Python table; no inferred mechanism.
            catalog["groups_descriptive"] = dict(
                text=("Les variations par groupe sont présentées ci-dessous ; elles ne prouvent pas de mécanisme causal."
                      if fr else "分组变化见下表；这些变化不能证明因果机制。"), evidence_refs=refs)

    d = evidence.get("decomposition")
    if d:
        # Cross-check the semantic binding, not just a stored residual field.
        keys = ("sales.previous_orders", "sales.current_orders", "sales.previous_aov_brl", "sales.current_aov_brl")
        values = [f.get(key) for key in keys]
        if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
            raise ValueError("Invalid decomposition inputs")
        old_n, new_n, old_a, new_a = values
        expected = ((new_n-old_n)*(new_a+old_a)/2, (new_a-old_a)*(new_n+old_n)/2)
        for (topic, field, zh, french), value in zip([
            ("orders", "order_count_effect_brl", "订单量", "volume de commandes"),
            ("aov", "aov_effect_brl", "客单价", "panier moyen")], expected):
            observed = f.get("sales." + field)
            if (type(observed) not in (int, float) or not math.isfinite(observed)
                    or not math.isclose(observed, value, abs_tol=1e-8, rel_tol=1e-12)
                    or d.get(field) != observed):
                raise ValueError("Inconsistent component evidence")
            if topic not in topics and "overview" not in topics:
                continue
            sign = "negative" if value < 0 else "positive" if value > 0 else "zero"
            amount = format_number(observed, language, signed=True)
            if value == 0:
                text = (f"La contribution arithmétique du {french} à la variation des ventes est nulle ({amount} BRL) ; il n’a pas contribué à cette variation."
                        if fr else f"{zh}对销售额变化的算术贡献为零（{amount} BRL），该项未贡献于销售额变化。")
            else:
                label = ("négative" if value < 0 else "positive") if fr else ("负向" if value < 0 else "正向")
                text = (f"La contribution arithmétique du {french} est {label} ({amount} BRL), sans preuve de causalité."
                        if fr else f"{zh}的算术贡献为{label}（{amount} BRL），不证明因果关系。")
            catalog[f"{topic}_{sign}"] = dict(text=text, evidence_refs=["sales." + field])
    if not catalog:
        raise ValueError("No licensed conclusions")
    return catalog


def qualitative_view(observations):
    """Give the narrator directions and ranking, while keeping numeric bindings local."""
    result = []
    for observation in observations:
        if "dimension" in observation:
            dimension = observation["dimension"]
            result.append({"dimension": dimension,
                           "largest_declines": [row[dimension] for row in observation["largest_declines"]],
                           "largest_increases": [row[dimension] for row in observation["largest_increases"]]})
        else:
            direction = observation.get("direction")
            if direction is None:
                value = observation.get("value")
                direction = "unknown" if value is None else "decline" if value < 0 else "increase" if value > 0 else "unchanged"
            row = {"metric": observation["metric"], "direction": direction}
            if "definition" in observation:
                row["definition"] = observation["definition"]
            result.append(row)
    return result


def explicit_sales_month(question, language):
    """Recognize only a single month and a previous-month sales comparison."""
    normalized = question.strip().rstrip("？?。.!！").strip().casefold()
    date = r"(?P<year>[0-9]{4})(?:-(?P<iso>0[1-9]|1[0-2])|年(?P<zh>0?[1-9]|1[0-2])月)"
    zh = rf"{date}\s*(?:的)?(?:商品)?销售额\s*(?:与|和|跟)\s*(?:上月|上个月)\s*(?:对比|比较)(?:一下)?"
    fr = rf"comparez? (?:les ventes|le chiffre d[’']affaires) de {date} (?:avec|au|par rapport au) mois précédent"
    match = re.fullmatch(fr if language == "fr" else zh, normalized)
    if match is None:
        return None
    return f"{match['year']}-{int(match['iso'] or match['zh']):02d}"


def answer_requirements(question):
    """Bound explicit answer obligations, without choosing facts or changing scope.

    A place/category in a sales comparison is a filter. Only explicit group
    comparison wording licenses a ranking instead of the monthly total.
    Ambiguous questions remain with the model's existing topic classifier.
    """
    q = question.casefold()
    groups = bool(re.search(
        r"排名|排行|哪个(?:州|地区|品类)|各(?:州|地区|品类)|(?:地区|州|品类)(?:间|之间|比较|对比)|"
        r"(?:比较|对比)(?:地区|各州|品类)|classement|classer|par (?:état|région|catégorie)|"
        r"entre .+ et |comparer? (?:les |des )?(?:états|régions|catégories)", q))
    monthly_sales = (not groups and bool(re.search(r"销售|ventes|chiffre d[’']affaires", q))
                     and bool(re.search(r"上(?:个)?月|月环比|mois précédent|mois dernier", q)))
    contribution = bool(re.search(r"贡献|影响|contribu|contribution|effet|impact", q))
    components = []
    if contribution:
        if re.search(r"订单(?:量|数|数量)|(?:volume|nombre) (?:de |des )?commandes", q):
            components.append("orders")
        if re.search(r"客单价|每单|panier moyen", q):
            components.append("aov")
    topic = ("overview" if monthly_sales or len(components) > 1 else components[0] if components else None)
    return dict(topic=topic, sales_total=monthly_sales, components=components)


def required_conclusions(conclusions, requirements):
    # Coverage limitations take precedence over a requested unsupported claim.
    if "coverage_limit" in conclusions:
        return ["coverage_limit"]
    required = ["sales_total"] if requirements["sales_total"] else []
    for component in requirements["components"]:
        matches = [key for key in conclusions if key in
                   {component + "_zero", component + "_negative", component + "_positive"}]
        if len(matches) != 1:
            raise ValueError("Requested contribution lacks verified evidence")
        required.extend(matches)
    if any(key not in conclusions for key in required):
        raise ValueError("Requested answer lacks verified evidence")
    return required


def reply_model(question, request, outputs, language, snapshot=None, *, backend, history=(), catalog):
    """The model chooses a bounded scope, then interprets locally verified facts."""
    fr = language == "fr"
    requirements = answer_requirements(question)
    calls = 0
    trace = None
    topics = []
    processing_trace = None
    resolved = (DiagnosisRequest(snapshot["evidence"]["request"]["month"],
                                 tuple(snapshot["evidence"]["request"]["states"]),
                                 tuple(snapshot["evidence"]["request"]["categories"]))
                if snapshot else request)

    if history and history[-1][1].get("scope"):
        previous_scope = history[-1][1]["scope"]
        resolved = DiagnosisRequest(previous_scope["month"], tuple(previous_scope["states"]), tuple(previous_scope["categories"]))

    def finish(text, *, reason=None, refs=(), source=None):
        return dict(text=text, source=source or ("model" if reason is None else "model_error"),
                    reason=reason, model_calls=None if reason == "unavailable" else calls, mcp=trace, chart=None,
                    facts=list(refs), gpu=backend.trace if calls else None,
                    scope=asdict(resolved), topics=topics, **({"processing_trace": processing_trace} if processing_trace else {})), snapshot

    requested_month = explicit_sales_month(question, language)
    months = catalog["months"]
    if requested_month and months:
        bounds = catalog.get("order_date_bounds")
        outside = requested_month not in months
        incomplete = False
        if not outside and bounds:
            first, last = map(date.fromisoformat, bounds)
            current = date.fromisoformat(requested_month + "-01")
            prior_start = (current - timedelta(days=1)).replace(day=1)
            current_end = current.replace(day=monthrange(current.year, current.month)[1])
            incomplete = prior_start < first or current_end > last
        if outside or incomplete:
            start, end = bounds or (min(months), max(months))
            text = (
                f"Impossible de comparer {requested_month} et le mois précédent : les dates de commande observées "
                f"vont de {start} à {end} et ne couvrent pas les deux mois complets. "
                "Une absence de données ne signifie pas des ventes nulles."
                if fr else
                f"无法比较 {requested_month} 与上月的完整月销售额：Olist 的订单记录覆盖 {start} 至 {end}，"
                "未覆盖这两个完整月份。缺数据不代表销售额为零。"
            )
            return finish(text, reason="month_outside_data" if outside else "month_incomplete", source="guard")

    try:
        prior_scope = asdict(resolved)
        chat_example = json.dumps(dict(action="chat", message="Bonjour ! Je peux analyser les ventes, les clients et les livraisons." if fr else "你好！我可以帮你分析销售、客户和配送。"), ensure_ascii=False)
        clarify_example = json.dumps(dict(action="clarify", message="Quel indicateur souhaitez-vous analyser ?" if fr else "你想先比较哪个指标？"), ensure_ascii=False)
        planner = (
            "你是 Olist 数据助手，先理解用户意图。支持中文和法语，理解口语、同义词、上下文指代。"
            "只输出 JSON，不输出代码。可执行的工具只有相邻自然月比较，含销售、订单、客单价、购买客户、"
            "月内复购、评分、延误率及州/品类变化贡献。用户询问这些指标、变化原因、排名或建议时 action=monthly。"
            "利润没有成本数据，单独询问利润/毛利时用 chat 直接解释缺少成本，不取满意度或销售数据替代利润。因果和未来预测也不能编造。"
            "只允许三个 action：monthly、chat、clarify。问候、一般概念、能力介绍、写作或对话用 chat，"
            "如果用户要求重述、简化或解释上一轮的数据分析，仍应 monthly，用同一范围的事实重新组织解释。"
            "message 直接自然回答，不要反复要求固定句式，不要让用户每次重说背景。"
            f"chat 的完整格式是 {chat_example}。"
            f"clarify 的完整格式是 {clarify_example}。"
            "message 必须放在 JSON 对象内部，不能放在 JSON 外面。所有 action 都必须只输出一个完整 JSON 对象。"
            "不清楚所指且上下文无法恢复才 clarify，message 问一个具体问题。chat 不能给出未取证的 Olist 统计。"
            'monthly 格式：{"action":"monthly","scope":{"month":"YYYY-MM","states":[],"categories":[]}}。'
            "month 是本期，与上月比较。states/categories 只用目录中的原始值，空列表表示全部。"
            '例如「二零一八年六月圣保罗卖得咋样」输出 {"action":"monthly","scope":{"month":"2018-06","states":["SP"],"categories":[]}}。'
            "没指定品类时保留上一轮品类，首轮通常为 []；绝对不要用 unknown 代替全部品类。"
            "未指定范围时沿用上一轮范围（首轮用页面范围），不要追问月份。问候、一般对话、概念解释不需要月份。明确换月/州/品类只改指定字段。"
            "圣保罗/ São Paulo=SP，里约/Rio de Janeiro=RJ。中文品类翻译映射到目录的英语键。"
            "用户选择不支持的时间段（季度、全年、自定义两月）、跨月趋势、指标或未知品类，应 clarify 说明工具边界，"
            "不能擅自替换为单月或其他品类。追问上月则 month 减一。"
            f"\n回答语言：{'法语' if fr else '中文'}。"
            f"\n页面范围：{json.dumps(asdict(request), ensure_ascii=False)}"
            f"\n上一轮范围：{json.dumps(prior_scope, ensure_ascii=False)}"
            f"\n可用目录：{json.dumps(catalog, ensure_ascii=False)}")
        plan_question = ("Question : " + question + '\nRépondez uniquement par un objet JSON. Pour monthly : scope obligatoire. Pour chat/clarify : message exclusivement en français.'
                         if fr else "用户问题：" + question + '\n只输出一个完整 JSON。monthly 包含 scope；chat/clarify 包含 message。')
        messages = [{"role": "system", "content": planner}, *history_messages(history),
                    {"role": "user", "content": plan_question}]
        for attempt in range(2):
            calls += 1
            raw = backend.generate(messages, max_tokens=450)
            try:
                plan = json_object(raw)
                if fr and plan.get("action") in {"chat", "clarify"} and re.search(r"[\u4e00-\u9fff]", str(plan.get("message", ""))):
                    raise ValueError("Le champ message doit être exclusivement en français")
                selected = validate_plan(plan, resolved, catalog)
                if requested_month and (selected is None or selected.month != requested_month):
                    raise ValueError(f"Use the explicit comparison month {requested_month} in the monthly plan")
                break
            except (ValueError, TypeError, KeyError) as exc:
                if attempt:
                    raise
                messages.extend([{"role": "assistant", "content": raw},
                                 {"role": "user", "content": ('Corrigez le JSON. Pour monthly, fournissez scope ; sinon un message uniquement en français. Erreur : ' if fr else
                                                               'JSON 校验失败。chat/clarify 必须有 message，monthly 必须有有效 scope。错误：') + str(exc)}])
        if selected is None:
            return finish(plan["message"])
        resolved = selected
        from .crew_chat import wants_deep_analysis
        if wants_deep_analysis(question):
            try:
                from .crew_chat import shared_llm
                from .crew import run_monthly_crew
            except ImportError as exc:
                raise ChatUnavailable('crew_runtime') from exc
            llm = shared_llm(backend)
            try:
                result = run_monthly_crew(resolved, outputs, llm=llm, language=language, question=question)
            finally:
                calls += llm.calls
            evidence, trace = result['evidence'], result['mcp_trace']
            stamp = tuple((name, (Path(outputs) / name).stat().st_mtime_ns, (Path(outputs) / name).stat().st_size)
                          for name in ('orders_prepared.csv', 'items_prepared.csv'))
            snapshot = dict(key=request_key(resolved), evidence=evidence, mcp=trace, stamp=stamp)
            processing_trace = result['events']
            refs = list(dict.fromkeys(ref for row in result['structured_report']['findings'] for ref in row['evidence_refs']))
            topics = ['overview']
            return finish(result['report'], refs=refs)
        previous_topic = history[-1][1].get("topics", []) if history else []
        previous_question = history[-1][0] if history else ""
        topic_prompt = (
            "Classify the CURRENT question. Return exactly one English label, no explanation. "
            "overview = overall sales/revenue, 卖得咋样, 销售变化, ventes, chiffre d'affaires, or comparing several metrics. "
            "orders = order count/订单数量/nombre de commandes. "
            "aov = spending per order/每单花的钱/客单价/panier moyen. "
            "customers = clients/repeat purchase/客户复购. satisfaction = ratings or delivery/评分配送. "
            "categories = explicit product category rankings. regions = explicit state rankings or comparisons BETWEEN states. "
            "A location/category filter is not a request for group rankings. Monthly sales comparisons at a location are overview. "
            "Comparez les ventes de 2018-06 à São Paulo, catégorie A, au mois précédent -> overview. "
            "Comparez les ventes entre São Paulo et Rio -> regions. "
            "profit = a question only about profit, margin, bénéfices, 利润, 毛利. "
            "Choose by the CURRENT question; use the previous question only for vague follow-ups. "
            "Examples: '每单花的钱呢' -> aov; 'Compare les ventes à Rio' -> overview; 'Et les bénéfices ?' -> profit. "
            f"Previous topic: {previous_topic}. Previous question: {previous_question[:300]}.")
        topic_messages = [{"role": "system", "content": topic_prompt +
                           " Explicit answer obligations: " + json.dumps(requirements)},
                          {"role": "user", "content": question}]
        for attempt in range(2):
            calls += 1
            topic_raw = backend.generate(topic_messages, max_tokens=16)
            labels = re.findall(r"\b(?:overview|orders|aov|customers|satisfaction|categories|regions|profit)\b", topic_raw.lower())
            topic = labels[0] if labels else "overview"
            if requirements["topic"] and topic != requirements["topic"]:
                if attempt:
                    raise ValueError("Topic does not answer the explicit question")
                topic_messages.extend([{"role": "assistant", "content": topic_raw},
                                       {"role": "user", "content":
                                        "This label does not answer the explicit question. Required topic: " + requirements["topic"]}])
                continue
            topics = [topic]
            break
        if topics == ["profit"]:
            limit_system = ("Répondez exclusivement en français. Les données Olist n’incluent pas les coûts complets : impossible de calculer les bénéfices ou la marge. "
                            "Expliquez cette limite brièvement sans chiffres et sans parler de satisfaction ou donner d’autres statistiques."
                            if fr else "Olist 缺少完整成本，不能计算利润或毛利。用中文简洁解释这个限制，不要报告其他指标或任何数字，不用表格。")
            calls += 1
            text = backend.generate([{"role": "system", "content": limit_system}, {"role": "user", "content": question}], max_tokens=200)
            text = validate_narrative(text)
            if fr and re.search(r"[\u4e00-\u9fff]", text):
                raise ValueError("Réponse non française")
            return finish(text)
        stamp = tuple((name, (Path(outputs) / name).stat().st_mtime_ns,
                       (Path(outputs) / name).stat().st_size)
                      for name in ("orders_prepared.csv", "items_prepared.csv")
                      if (Path(outputs) / name).exists())
        if snapshot is None or snapshot["key"] != request_key(resolved) or snapshot.get("stamp") != stamp:
            evidence, trace = asyncio.run(monthly_evidence(resolved, outputs, supervisor_review=True))
            snapshot = dict(key=request_key(resolved), evidence=evidence, mcp=trace, stamp=stamp)
        evidence = snapshot["evidence"]
        observations, table, refs = business_view(evidence, topics, language)
        conclusions = conclusion_catalog(evidence, topics, language)
        required = required_conclusions(conclusions, requirements)
        system = (
            'Select the conclusions that answer the current question from the allowed catalog. '
            'Return only a JSON object in this exact schema: {"finding_ids":["allowed_id"]}. '
            'Choose one to three distinct IDs. Do not invent IDs, add prose, text fields or statistics. '
            'Each ID is licensed only for the current evidence and scope. '
            'History is context for the question, never current statistical evidence. '
            'Every required_finding_id must be selected. A metric trend alone does not answer a contribution question.'
        )
        selection_question = json.dumps({"question": question, "scope": asdict(resolved),
                                         "allowed_conclusions": conclusions, "required_finding_ids": required}, ensure_ascii=False)
        messages = [{"role": "system", "content": system}, *history_messages(history),
                    {"role": "user", "content": selection_question}]
        for attempt in range(2):
            calls += 1
            raw = backend.generate(messages, max_tokens=500)
            try:
                # Parse the whole response: surrounding prose must not bypass the ID-only contract.
                selection = check_selection(json.loads(raw), conclusions)
                if not set(required).issubset(selection.finding_ids):
                    raise ValueError("Selection must directly answer the question; required IDs: " + ", ".join(required))
                text = " ".join(conclusions[key]["text"] for key in selection.finding_ids)
                prefix = (f"**{resolved.month} · {', '.join(resolved.states) or ('全部地区' if not fr else 'Tous les États')}"
                          f" · {', '.join(resolved.categories) or ('全部品类' if not fr else 'Toutes catégories')}**\n\n")
                if evidence["warnings"]:
                    prefix += ("注意：该范围存在数据覆盖或样本警告，表中数值不能直接代表完整月份的经营变化。\n\n" if not fr else
                               "Attention : la couverture ou les effectifs sont incomplets ; ces chiffres ne décrivent pas nécessairement des mois complets.\n\n")
                return finish(prefix + text + ("\n\n" + table if table else ""), refs=refs)
            except (ValueError, TypeError) as exc:
                if attempt:
                    raise
                messages.extend([{"role": "assistant", "content": raw},
                                 {"role": "user", "content":
                                  "Invalid selection: " + str(exc) +
                                  '. Return only {"finding_ids":["allowed_id"]} using the current allowed catalog.'}])
    except (EvidenceMCPError, OSError):
        return finish("无法核验本地统计证据，请检查分析数据后重试。" if not fr else
                      "Impossible de vérifier les preuves locales. Vérifiez les données puis réessayez.", reason="mcp")
    except ChatUnavailable as exc:
        if str(exc) == 'crew_runtime':
            return finish('深度分析需要在当前看板环境安装现有 CrewAI 依赖，请按看板说明配置后重试。' if not fr else
                          'L’analyse approfondie nécessite les dépendances CrewAI dans cet environnement. Suivez le guide du tableau de bord.', reason='unavailable')
        if str(exc) == "loading":
            return finish("Colab 模型服务正在加载，请等状态显示「已就绪」后再提问。" if not fr else
                          "Le modèle se charge sur Colab. Attendez l’état « prêt » avant de réessayer.", reason="unavailable")
        if str(exc) == "busy":
            return finish("模型正在处理其他请求，请稍后重试。" if not fr else
                          "Le modèle traite une autre requête. Réessayez dans un instant.", reason="unavailable")
        return finish("模型 API 暂不可用。请检查 Colab 常驻服务的状态；本地没有重新启动或下载模型。" if not fr else
                      "API du modèle indisponible. Vérifiez le service résident Colab ; aucun modèle n’a été redémarré localement.", reason="unavailable")
    except (ValueError, TypeError, KeyError, RuntimeError):
        return finish("模型返回的范围或证据引用未通过核验，本次没有显示未经核实的分析。请换个说法重试。" if not fr else
                      "Le périmètre ou les références du modèle ne sont pas valides. Reformulez votre question.", reason="invalid_response")
