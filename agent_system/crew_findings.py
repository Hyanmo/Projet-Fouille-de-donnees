"""Supervisor output: choose from propositions that verified evidence actually supports."""
from math import isfinite

from pydantic import BaseModel, ConfigDict, Field

from .grounded_reply import format_number, sales_summary


class FinalSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    finding_ids: list[str] = Field(min_length=1, max_length=3)


def review_catalog(evidence, language):
    facts = evidence["facts"]
    fr = language == "fr"
    options = {}

    def add(key, zh, french, refs):
        options[key] = {"text": french if fr else zh, "evidence_refs": list(refs)}

    def numbers(*keys):
        return all(type(facts.get(key)) in (int, float) and isfinite(facts[key])
                   for key in keys)

    def format_fact(key, *, signed=False, digits=2):
        return format_number(facts[key], language, digits=digits, signed=signed)

    if evidence["warnings"]:
        refs = ["quality.monthly_coverage"] if "quality.monthly_coverage" in facts else []
        add("coverage_limit",
            "月份覆盖或有效订单不足，不能把观察值当成完整月份的经营结果。",
            "La couverture ou les commandes admissibles sont insuffisantes ; ne pas assimiler ces valeurs à des résultats sur des mois complets.",
            refs)
        return options

    sales_refs = ("sales.previous_brl", "sales.current_brl", "sales.change_brl", "sales.change_rate")
    summary = " ".join(sales_summary(evidence, language))
    add("sales_total", summary, summary, sales_refs)
    contrib = ("sales.order_count_effect_brl", "sales.aov_effect_brl")
    if evidence["decomposition"] and numbers(*contrib):
        values = [format_fact(key, signed=True) for key in contrib]
        add("sales_components",
            f"算术分解：订单量贡献 {values[0]} BRL，客单价贡献 {values[1]} BRL。",
            f"Décomposition arithmétique : volume {values[0]} BRL, panier moyen {values[1]} BRL.",
            contrib)
    repeat = ("customers.previous_repeat_rate", "customers.current_repeat_rate")
    if numbers(*repeat):
        values = [format_number(facts[key]*100, language) for key in repeat]
        add("repeat_descriptive",
            f"两月各自的月内复购率为 {values[0]}% 和 {values[1]}%；不衡量客户留存。",
            f"Taux de réachat dans chaque mois : {values[0]} % puis {values[1]} % ; ce n’est pas une mesure de rétention.",
            repeat)
    daily = ("sales.previous_daily_brl", "sales.current_daily_brl")
    if numbers(*daily):
        values = [format_fact(key) for key in daily]
        add("daily_sales", f"按日历天数计算的日均销售额为 {values[0]} → {values[1]} BRL。",
            f"Ventes moyennes par jour calendaire : {values[0]} → {values[1]} BRL.", daily)
    reviews = ("satisfaction.previous_reviewed_orders", "satisfaction.current_reviewed_orders",
               "satisfaction.previous_rating", "satisfaction.current_rating")
    if numbers(*reviews) and all(facts[key] > 0 for key in reviews[:2]):
        add("ratings_descriptive",
            f"平均评分为 {format_fact(reviews[2])} → {format_fact(reviews[3])}；"
            f"有评分订单为 {format_fact(reviews[0],digits=0)} → {format_fact(reviews[1],digits=0)}。",
            f"Note moyenne : {format_fact(reviews[2])} → {format_fact(reviews[3])} ; "
            f"commandes notées : {format_fact(reviews[0],digits=0)} → {format_fact(reviews[1],digits=0)}.",
            reviews)
    return options


def check_selection(output, catalog):
    packet = FinalSelection.model_validate(output)
    if len(set(packet.finding_ids)) != len(packet.finding_ids):
        raise ValueError("Duplicate finding ID")
    if any(key not in catalog for key in packet.finding_ids):
        raise ValueError("Finding ID not supported by this run")
    return packet


NEXT_CHECKS = {
    "coverage_limit": ("先核对缺记录的日期和有效销售过滤条件，再重跑比较。",
                       "Vérifier les jours sans enregistrement et les critères de vente avant de refaire la comparaison."),
    "sales_total": ("核对日均销售额和相邻月份，判断月度差额是否持续。",
                    "Examiner les ventes quotidiennes et les mois voisins pour vérifier si l’écart persiste."),
    "sales_components": ("按品类复核订单量与单均商品金额，再确定优先调查对象。",
                         "Vérifier le volume et le montant par commande par catégorie avant de prioriser les investigations."),
    "repeat_descriptive": ("用等长后续观察期的首购队列验证复购，不把月内复购当留存。",
                           "Vérifier le réachat par cohorte de premier achat avec un suivi de même durée."),
    "daily_sales": ("检查工作日与周末的构成，避免天数差异掩盖趋势。",
                    "Comparer la composition en jours ouvrés et en week-ends pour éclairer la tendance."),
    "ratings_descriptive": ("先核对评论覆盖率和样本量，再按配送状态对比评分。",
                            "Vérifier les effectifs et la couverture des avis avant de comparer les notes par état de livraison."),
}


def render_selection(selection, evidence, language):
    catalog = review_catalog(evidence, language)
    keys = check_selection(selection, catalog).finding_ids
    return {
        "direction": evidence["direction"], "finding_ids": keys,
        "findings": [catalog[key] for key in keys],
        "recommendations": [
            {"text": NEXT_CHECKS[key][language == "fr"], "evidence_refs": catalog[key]["evidence_refs"]}
            for key in keys
        ],
        "limitations": [
            "这些是描述性统计，不证明因果关系；销售额不等于利润。" if language == "zh" else
            "Ces résultats descriptifs n’établissent aucun lien causal ; les ventes ne mesurent pas le bénéfice."
        ],
    }
