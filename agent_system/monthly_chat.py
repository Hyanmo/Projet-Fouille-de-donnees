"""Conservative bilingual dialogue over a verified monthly MCP snapshot."""
import asyncio
import re
import unicodedata

from .colab_selector import SelectorUnavailable
from .grounded_reply import answer_component, available_choices, format_number, render_choice, sales_summary
from .mcp_client import EvidenceMCPError, monthly_evidence


PATTERNS = {
    "summary": (
        r"(?:请)?(?:解释|比较|看看|分析)(?:一下)?(?:这个月|本月|当月)?(?:的)?销售(?:额)?(?:变化|环比|表现)?",
        r"(?:为什么)?(?:本月|这个月)?(?:的)?销售(?:额)?(?:如何变化|变了多少|为什么下降|下降)",
        r"(?:pourquoi les ventes (?:ont-elles baisse|baissent-elles)|"
        r"(?:compare|comparez|analyse|analysez) les ventes(?: de ce mois)?|"
        r"comment les ventes ont-elles evolue(?: ce mois-ci)?)",
    ),
    "A": (
        r"(?:销售变动中,?\s*|那|那么|再看看)?(?:订单量|订单笔数|订单数量)(?:这一项)?(?:的)?(?:如何|贡献(?:了多少|是多少)?|呢|变化)?",
        r"(?:et )?(?:le volume|le nombre) de commandes",
        r"quelle est la contribution du (?:volume|nombre) de commandes",
    ),
    "B": (
        r"(?:那|那么|再看看)?(?:客单价|平均每单金额)(?:这一项)?(?:的)?(?:如何|贡献(?:了多少|是多少)?|呢|变化)?",
        r"(?:et )?(?:le panier moyen|le montant moyen par commande)",
        r"quelle est la contribution du (?:panier moyen|montant moyen par commande)",
    ),
}
LIMITS = {
    "profit": ("没有完整的成本数据，不能从销售额推算利润。",
               "Les coûts complets ne sont pas disponibles ; impossible de déduire le bénéfice des ventes."),
    "causality": ("这些观察数据只能做描述性比较，不能确认因果关系。",
                  "Ces observations permettent une comparaison descriptive, pas une conclusion causale."),
    "scope": ("请用页面筛选设置月份、州和品类。当前对话只回答所选范围内的月度销售变化、订单量和客单价贡献。",
              "Utilisez les filtres pour définir le mois, l’État et la catégorie. Le dialogue couvre uniquement les ventes mensuelles et les contributions du volume et du panier moyen dans cette sélection."),
    "missing": ("此范围缺少完整月份或有效订单，无法可靠比较。请改选完整月份或扩大筛选。",
                "Il manque des mois complets ou des commandes valides dans ce périmètre. Choisissez des mois complets ou élargissez la sélection."),
    "gpu_unavailable": ("未取得可验证的 Colab 推理结果。可关闭 GPU 选项后重新提问。",
                        "Aucun résultat Colab vérifiable. Désactivez le GPU puis reposez la question."),
    "gpu_abstained": ("GPU 未能选中题目要求的指标，未显示金额。",
                      "Le GPU n’a pas retenu l’indicateur demandé ; aucun montant n’a été affiché."),
    "mcp": ("未能通过本地 MCP 取得已校验的证据；没有使用旧证据作答。请检查预处理结果后重试。",
            "Le MCP local n’a pas fourni de preuves validées. Aucune ancienne donnée n’a été utilisée. Vérifiez le prétraitement puis réessayez."),
}


def normalize(question):
    normalized = unicodedata.normalize("NFKD", question.casefold())
    normalized = re.sub(r"[\u0300-\u036f]", "", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip(" ?!.。！？")
    return normalized


def route(question):
    normalized = normalize(question)
    if re.search(r"利润|毛利|净利|\b(?:benefices?|marges?|profits?)\b", normalized):
        return "profit"
    if re.search(r"导致|因果|\b(?:cause[sn]?|causal\w*|provoqu\w*)\b", normalized):
        return "causality"
    # Match the entire utterance: a supported phrase plus a new scope or
    # another unsupported question must not silently reuse the current scope.
    return next((intent for intent, choices in PATTERNS.items()
                 if any(re.fullmatch(pattern, normalized) for pattern in choices)), "scope")


def request_key(request):
    return request.month, request.states, request.categories


def reply(question, request, outputs, language, snapshot=None, *, selector=None):
    """Return one turn and reusable evidence for the same selected scope."""
    def stop(reason, trace=None, *, source="guard", model_calls=0, gpu=None):
        return dict(text=LIMITS[reason][language == "fr"], source=source,
                    reason=reason, model_calls=model_calls, mcp=trace, chart=None, gpu=gpu)

    intent = route(question)
    if intent in {"profit", "causality", "scope"}:
        return stop(intent), snapshot
    trace = None
    if snapshot is None or snapshot["key"] != request_key(request):
        try:
            evidence, trace = asyncio.run(monthly_evidence(request, outputs, supervisor_review=True))
        except EvidenceMCPError:
            return stop("mcp"), None
        snapshot = dict(key=request_key(request), evidence=evidence, mcp=trace)
    evidence = snapshot["evidence"]
    facts = evidence["facts"]
    coverage = facts.get("quality.monthly_coverage")
    coverage_text = ""
    if coverage:
        days = " · ".join(f"{r['month']}: {r['scoped_sales_days']}/{r['calendar_days']}, "
                          f"{r['source_record_days']}/{r['calendar_days']}"
                          for r in (coverage["previous"], coverage["current"]))
        coverage_text = ("\n\n补查（日数：范围内有有效销售／日历天数，源表有记录／日历天数）："
                         if language == "zh" else
                         "\n\nContrôle (jours : ventes admissibles / calendrier, commandes source / calendrier) : ") + days
    if evidence["warnings"] or not evidence["decomposition"]:
        turn = stop("missing", trace)
        turn["text"] += coverage_text
        if coverage:
            turn["facts"] = ["quality.monthly_coverage"]
        return turn, snapshot
    model_calls, gpu = 0, None
    source = "mcp" if trace else "snapshot"
    if intent == "summary":
        text = "\n\n".join(sales_summary(evidence, language))
        text += ("\n\n可继续追问订单量或客单价的贡献，但算术分解不证明因果。商品销售额不含运费。"
                 if language == "zh" else
                 "\n\nVous pouvez demander la contribution du volume ou du panier moyen, sans en déduire une causalité. Les ventes de marchandises excluent les frais de livraison.")
        if coverage:
            text += ("\n\n总销售额与日均变化方向不同，应分别看。"
                     if language == "zh" else
                     "\n\nLe total et la moyenne quotidienne évoluent différemment.")
            old, new = facts["sales.previous_daily_brl"], facts["sales.current_daily_brl"]
            arrows = f"{format_number(old, language)} → {format_number(new, language)} BRL"
            text += (" 日均销售额：" if language == "zh" else " Ventes par jour : ") + arrows + coverage_text
        chart = [(evidence["periods"][period], facts[f"sales.{period}_brl"])
                 for period in ("previous", "current")]
        refs = ["sales.previous_brl", "sales.current_brl", "sales.change_brl", "sales.change_rate"]
        if coverage:
            refs.extend(["sales.previous_daily_brl", "sales.current_daily_brl", "quality.monthly_coverage"])
    else:
        if intent not in available_choices(evidence["decomposition"]):
            return stop("missing", trace), snapshot
        if selector is None:
            text = render_choice(intent, evidence["decomposition"], language)
        else:
            # Only full grammar matches reach here: no arbitrary chat text,
            # scope, dates, numbers, rows, or evidence values leave the host.
            try:
                result = answer_component(normalize(question), evidence["decomposition"],
                                          language, selector, scope_matches=True)
            except SelectorUnavailable:
                return stop("gpu_unavailable", trace, source="gpu_unavailable",
                            model_calls=None), snapshot
            gpu = selector.trace
            model_calls = result["model_calls"]
            if result["source"] != "model" or result["choice"] != intent or not gpu:
                return stop("gpu_abstained", trace, source="gpu_abstained",
                            model_calls=model_calls, gpu=gpu), snapshot
            text = result["rendered"]
            source = "gpu"
        chart = None
        refs = ["sales.order_count_effect_brl" if intent == "A" else "sales.aov_effect_brl"]
    return dict(text=text, source=source, model_calls=model_calls,
                mcp=trace, facts=refs, chart=chart, gpu=gpu), snapshot
