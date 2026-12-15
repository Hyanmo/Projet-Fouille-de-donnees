"""Deterministic evidence for one calendar-month sales-change investigation."""
from dataclasses import dataclass, field, asdict
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import time
import uuid
import numpy as np
import pandas as pd
from traditional_analysis.olist_analysis.business_metrics import load_dashboard_data, select_data, kpis, rankings, compare_groups
from .grounded_reply import format_number, sales_summary


@dataclass(frozen=True)
class DiagnosisRequest:
    month: str
    states: tuple = field(default_factory=tuple)
    categories: tuple = field(default_factory=tuple)

    def __post_init__(self):
        import re
        if not re.fullmatch(r'\d{4}-(0[1-9]|1[0-2])', self.month):
            raise ValueError('月份必须为YYYY-MM，例如2018-06')
        if any(not isinstance(x, str) or not x for x in (*self.states, *self.categories)):
            raise ValueError('州和品类必须为非空字符串')


def clean_json(value):
    return json.loads(json.dumps(value, ensure_ascii=False, default=lambda x: None if x is pd.NA or x is pd.NaT else (x.item() if isinstance(x, np.generic) else str(x))),
                      parse_constant=lambda _: None)


def table_records(frame):
    return json.loads(frame.to_json(orient='records', force_ascii=False))


def build_evidence(orders, items, request):
    month = pd.Period(request.month, freq='M')
    previous_month = month - 1
    spans = [(previous_month.start_time, previous_month.end_time.normalize()),
             (month.start_time, month.end_time.normalize())]
    for selected, available, label in [(request.states, orders.customer_state.dropna().unique(), '州'),
                                       (request.categories, items.category.dropna().unique(), '品类')]:
        unknown = set(selected) - set(available)
        if unknown:
            raise ValueError(f'未知{label}：{sorted(unknown)}')
    p, pi = select_data(orders, items, *spans[0], request.states, request.categories)
    c, ci = select_data(orders, items, *spans[1], request.states, request.categories)
    pk, ck = kpis(p), kpis(c)
    change = float(ck['sales'] - pk['sales'])
    direction = 'decline' if change < -.005 else ('increase' if change > .005 else 'unchanged')
    warnings = []
    first, last = orders.purchase_date.min(), orders.purchase_date.max()
    if spans[0][0] < first or spans[1][1] > last:
        warnings.append('比较月份超出订单日期覆盖，结果不足以判断完整月销售变化。')
    valid_dates = orders.loc[orders.valid_sales.fillna(False), 'purchase_date']
    if len(valid_dates) and (previous_month <= valid_dates.min().to_period('M') or month >= valid_dates.max().to_period('M')):
        warnings.append('涉及有效销售首尾月份，存在启动期稀疏或已送达口径的截尾偏差，不能把尾部零值解释为业务崩跌。')
    if p.empty or c.empty:
        warnings.append('至少一个时期无有效订单；客单价分解或增长率可能不可计算，零记录不能证明数据覆盖完整。')
    days_previous, days_current = previous_month.days_in_month, month.days_in_month
    decomposition = None
    if len(p) and len(c):
        # Symmetric (Shapley) decomposition is exact and independent of factor order.
        volume = (ck['orders']-pk['orders']) * (ck['aov']+pk['aov'])/2
        basket = (ck['aov']-pk['aov']) * (ck['orders']+pk['orders'])/2
        decomposition = {'order_count_effect_brl': volume, 'aov_effect_brl': basket,
                         'residual_brl': change-volume-basket,
                         'definition': '订单量效应=订单差×两期平均客单价；客单价效应=客单价差×两期平均订单数。算术分解，不是因果效应。'}
    dimensions = {}
    for dimension in ['category', 'customer_state']:
        comp = compare_groups(rankings(c, ci, dimension), rankings(p, pi, dimension), dimension)
        dimensions[dimension] = {'all_groups': table_records(comp),
            'largest_declines': table_records(comp.loc[comp['变化额'] < 0].head(5)),
            'largest_increases': table_records(comp.loc[comp['变化额'] > 0].sort_values('变化额', ascending=False).head(5))}
    facts = {
        'sales.current_brl': float(ck['sales']), 'sales.previous_brl': float(pk['sales']),
        'sales.change_brl': change,
        'sales.change_rate': change/pk['sales'] if pk['sales'] else None,
        'sales.current_daily_brl': ck['sales']/days_current,
        'sales.previous_daily_brl': pk['sales']/days_previous,
        'sales.current_orders': ck['orders'], 'sales.previous_orders': pk['orders'],
        'sales.current_aov_brl': ck['aov'], 'sales.previous_aov_brl': pk['aov'],
        'customers.current': ck['customers'], 'customers.previous': pk['customers'],
        'customers.current_repeat_rate': ck['repeat_rate'], 'customers.previous_repeat_rate': pk['repeat_rate'],
        'satisfaction.current_rating': ck['rating'], 'satisfaction.previous_rating': pk['rating'],
        'satisfaction.current_late_rate': ck['late_rate'], 'satisfaction.previous_late_rate': pk['late_rate'],
        'satisfaction.current_reviewed_orders': ck['reviewed'], 'satisfaction.previous_reviewed_orders': pk['reviewed'],
        'satisfaction.current_valid_delivery_orders': ck['delivery_orders'],
        'satisfaction.previous_valid_delivery_orders': pk['delivery_orders'],
    }
    if decomposition:
        facts.update({'sales.order_count_effect_brl': decomposition['order_count_effect_brl'],
                      'sales.aov_effect_brl': decomposition['aov_effect_brl']})
    for dimension, result in dimensions.items():
        facts[f'breakdown.{dimension}'] = result
    facts = clean_json(facts)
    return {'schema_version': '1.0', 'request': clean_json(asdict(request)),
        'question': '为什么这个月销售下降？', 'direction': direction,
        'periods': {'current': request.month, 'previous': str(previous_month),
            'current_days': days_current, 'previous_days': days_previous,
            'comparison': '相邻自然月，另列日均金额以区分天数影响'},
        'scope': {'valid_sales_only': True, 'currency': 'BRL',
            'revenue': '所选品类商品行金额，不含运费；订单按order_id去重',
            'customer_repeat_rate': '各自月份所选范围内客户购买两次及以上的比例，不等于留存率',
            'rating_denominator': '有评分订单', 'late_rate_denominator': 'valid_delivery订单'},
        'facts': facts, 'decomposition': clean_json(decomposition), 'warnings': warnings,
        'limits': ['分解与分组比较是描述性统计，不证明下降原因。',
            '配送或评分变化不能直接证明导致当月销售变化；需额外时序和混杂因素分析。',
            '没有获客、流量、营销、库存、竞争和完整成本数据，不能解释未观察机制或计算利润。',
            '未执行文本情感推理，评分均值不代表文本情感。']}


def validate_evidence(evidence):
    f = evidence['facts']
    if abs(f['sales.current_brl']-f['sales.previous_brl']-f['sales.change_brl']) >= .01:
        raise ValueError('销售差额不一致')
    for dimension in ['category', 'customer_state']:
        total = sum(row['变化额'] for row in f[f'breakdown.{dimension}']['all_groups'])
        if abs(total-f['sales.change_brl']) >= .01:
            raise ValueError(f'{dimension}变化额不守恒')
    decomposition = evidence['decomposition']
    if decomposition:
        if abs(decomposition['residual_brl']) >= .01:
            raise ValueError('分解金额不守恒')
    return {'passed': True, 'checks': ['销售差额一致', '品类变化额守恒', '地区变化额守恒', '可计算时订单量与客单价分解守恒']}


def render_reference_report(e, language="zh", *, modeled=False):
    f = e['facts']
    if language == "fr":
        return _render_french(e, modeled)
    filters = e['request']
    states = ', '.join(filters['states']) or '不限'
    categories = ', '.join(filters['categories']) or '不限'
    lines = ['# 月度销售变化诊断（确定性统计，无模型）' if not modeled
             else '# 月度销售变化诊断（Python参考统计）',
             *sales_summary(e, 'zh'),
             f'范围：州 {states}；品类 {categories}。销售额不含运费。',
        f"订单数：{f['sales.previous_orders']:,} → {f['sales.current_orders']:,}。",
        f"日均销售额：R$ {f['sales.previous_daily_brl']:,.2f} → R$ {f['sales.current_daily_brl']:,.2f}。"]
    if e['direction'] != 'decline':
        lines.append('当前范围不支持“销售下降”的前提，不能编造下降原因。')
    if e['decomposition']:
        d=e['decomposition']
        lines += [f"算术分解：订单量贡献 R$ {d['order_count_effect_brl']:+,.2f}；客单价贡献 R$ {d['aov_effect_brl']:+,.2f}。", '分解说明金额变化构成，不证明因果。']
    for dim, name in [('category','品类'),('customer_state','客户州')]:
        rows = f[f'breakdown.{dim}']['largest_declines']
        lines.append(f'\n## {name}下降贡献')
        lines.extend([f"- {r[dim]}：R$ {r['变化额']:+,.2f}" for r in rows] or ['没有下降分组。'])
    def fmt(value, percent=False):
        if value is None:
            return '无可用样本'
        return f'{value:.2%}' if percent else f'{value:,.2f}'
    lines += ['\n## 客户与满意度对照',
        f"购买客户数：{f['customers.previous']:,} → {f['customers.current']:,}；窗口内复购率：{fmt(f['customers.previous_repeat_rate'],True)} → {fmt(f['customers.current_repeat_rate'],True)}。",
        f"平均评分：{fmt(f['satisfaction.previous_rating'])} → {fmt(f['satisfaction.current_rating'])}；有评分订单：{f['satisfaction.previous_reviewed_orders']:,} → {f['satisfaction.current_reviewed_orders']:,}。",
        f"延误率：{fmt(f['satisfaction.previous_late_rate'],True)} → {fmt(f['satisfaction.current_late_rate'],True)}；有效配送订单：{f['satisfaction.previous_valid_delivery_orders']:,} → {f['satisfaction.current_valid_delivery_orders']:,}。",
        '这些同期指标供交叉检查，不能直接归因为销售变化的原因。']
    lines += ['\n## 解释边界'] + ['- '+x for x in e['warnings']+e['limits']]
    lines += ['\n依据：随报告保存的evidence.json，facts字段；原始来源为orders_prepared.csv与items_prepared.csv。',
              '以上为确定性统计，以下为 CrewAI 模型解释。' if modeled
              else '本报告由确定性代码生成，没有调用语言模型，也没有执行CrewAI推理。']
    return '\n\n'.join(lines)


FR_WARNINGS = {
    '比较月份超出订单日期覆盖，结果不足以判断完整月销售变化。':
        'La comparaison déborde de la période couverte ; elle ne permet pas de juger deux mois complets.',
    '涉及有效销售首尾月份，存在启动期稀疏或已送达口径的截尾偏差，不能把尾部零值解释为业务崩跌。':
        'Les mois aux limites de la période sont incomplets ; une valeur nulle en fin de fenêtre ne prouve pas un effondrement.',
    '至少一个时期无有效订单；客单价分解或增长率可能不可计算，零记录不能证明数据覆盖完整。':
        'Au moins un mois n’a pas de commande admissible ; le panier ou le taux de variation peut être indisponible.',
}


def _render_french(e, modeled):
    f = e['facts']
    def format_fact(value, digits=2, signed=False, percent=False):
        if value is None:
            return 'non disponible'
        result = format_number(value * 100 if percent else value, 'fr', digits, signed=signed)
        return result + ('\u00a0%' if percent else '')

    def comparison(key, suffix='', **kwargs):
        return ' → '.join(format_fact(f[f'{key}.{period}{suffix}'], **kwargs)
                          for period in ('previous', 'current'))

    filters = e['request']
    states = ', '.join(filters['states']) or 'tous'
    categories = ', '.join(filters['categories']) or 'toutes'
    lines = ['# Diagnostic mensuel des ventes (statistiques Python'
             + (')' if modeled else ', sans modèle)'),
             *sales_summary(e, 'fr'),
             f"Périmètre : États {states} ; catégories {categories}. Montants hors livraison.",
             f"Commandes : {comparison('sales', '_orders', digits=0)}.",
             f"Ventes moyennes quotidiennes : {comparison('sales', '_daily_brl')} BRL."]
    if e['direction'] != 'decline':
        lines.append('Le périmètre analysé ne confirme pas une baisse des ventes.')
    if e['decomposition']:
        d = e['decomposition']
        lines.append(f"Décomposition : volume {format_fact(d['order_count_effect_brl'], signed=True)} BRL "
                     f"et panier moyen {format_fact(d['aov_effect_brl'], signed=True)} BRL. "
                     "Cette décomposition n’établit pas de causalité.")
    for key, label in [('category', 'Catégories'), ('customer_state', 'États des clients')]:
        lines.append(f'## {label} : principales contributions à la baisse')
        rows = f[f'breakdown.{key}']['largest_declines']
        lines.extend([f"- {r[key]} : {format_fact(r['变化额'], signed=True)} BRL" for r in rows]
                     or ['Aucun groupe en baisse.'])
    lines.extend([
        '## Clients et satisfaction',
        f"Clients : {comparison('customers', digits=0)} ; taux de réachat dans le mois : "
        f"{comparison('customers', '_repeat_rate', percent=True)}. Ce taux ne mesure pas la rétention.",
        f"Note moyenne : {comparison('satisfaction', '_rating')} ; commandes notées : "
        f"{comparison('satisfaction', '_reviewed_orders', digits=0)}.",
        f"Taux de retard : {comparison('satisfaction', '_late_rate', percent=True)} ; "
        f"commandes admissibles pour la livraison : {comparison('satisfaction', '_valid_delivery_orders', digits=0)}.",
        '## Limites',
        *(f"- {FR_WARNINGS.get(warning, 'Avertissement de qualité : voir evidence.json.')}" for warning in e['warnings']),
        '- Ces comparaisons sont descriptives. Notes et retards ne prouvent pas la cause du changement.',
        '- Sans données de trafic, de marketing, de concurrence, de stocks et de coûts, impossible d’expliquer ces mécanismes ou de calculer le bénéfice.',
        '- Aucune analyse des textes des avis : une note ne mesure pas le sentiment du texte.',
        'Sources : evidence.json, issu de orders_prepared.csv et items_prepared.csv.',
        'Les explications CrewAI suivent les statistiques vérifiées.' if modeled
        else 'Ce diagnostic a été calculé sans appel à un modèle de langage.',
    ])
    return '\n\n'.join(lines)


def _verified_inputs(outputs):
    names = ('orders_prepared.csv', 'items_prepared.csv')
    def fingerprints():
        return [{'file': name, 'sha256': hashlib.sha256((Path(outputs)/name).read_bytes()).hexdigest()}
                for name in names]
    sources = fingerprints()
    orders, items = load_dashboard_data(outputs)
    if sources != fingerprints():
        raise ValueError('读取期间月度分析来源文件发生变化，请重试')
    return orders, items, sources


def monthly_coverage(outputs, request):
    """Count calendar days with observations, separately from qualifying sales."""
    orders, items, sources = _verified_inputs(outputs)
    current = pd.Period(request.month, freq='M')
    rows = {}
    for key, period in (('previous', current - 1), ('current', current)):
        start, end = period.start_time, period.end_time.normalize()
        all_rows = orders.loc[orders.purchase_date.between(start, end)]
        qualified, _ = select_data(orders, items, start, end, request.states, request.categories)
        rows[key] = dict(month=str(period), calendar_days=period.days_in_month,
                         source_record_days=int(all_rows.purchase_date.dt.normalize().nunique()),
                         scoped_sales_days=int(qualified.purchase_date.dt.normalize().nunique()),
                         scoped_orders=len(qualified))
    return dict(fact_id='quality.monthly_coverage', request=clean_json(asdict(request)),
                sources=sources, periods=rows)


def run_reference(outputs, request, language="zh"):
    started=time.perf_counter()
    trace=[]
    stamp=time.perf_counter()
    orders, items, sources = _verified_inputs(outputs)
    trace.append({'step':'load_dashboard_data','status':'passed','seconds':time.perf_counter()-stamp})
    stamp=time.perf_counter()
    evidence=build_evidence(orders,items,request)
    trace.append({'step':'build_evidence','status':'passed','seconds':time.perf_counter()-stamp})
    stamp=time.perf_counter()
    evidence['validation']=validate_evidence(evidence)
    trace.append({'step':'validate_evidence','status':'passed','seconds':time.perf_counter()-stamp})
    evidence['sources']=sources
    return {'mode':'reference_no_llm','llm_calls':0,'trace':trace,'evidence':evidence,
            'report':render_reference_report(evidence, language),
            'elapsed_seconds':time.perf_counter()-started}


def save_run(result, directory):
    target=Path(directory)/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
    target.mkdir(parents=True,exist_ok=False)
    (target/'evidence.json').write_text(json.dumps(result['evidence'],ensure_ascii=False,indent=2,allow_nan=False))
    (target/'report.md').write_text(result['report'])
    metadata={k:v for k,v in result.items() if k not in ['evidence','report']}
    metadata['created_at']=datetime.now(timezone.utc).isoformat()
    (target/'run.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False))
    return target
