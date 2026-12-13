"""Six rule-based workers, seven sequential tasks, no LLM or CrewAI kickoff.

Policies explicitly call role-scoped tools. This is the runnable offline backend,
not a claim that model agents made autonomous decisions.
"""
from dataclasses import dataclass
import time

from .analysis_tools import AnalysisTools, DEPENDENCIES
from .roles import ROLES


LIMITS = [
    '固定顺序、固定规则后端；模型调用为零，尚无主管自主分派或语言模型推理。',
    '使用全局离线快照；不同观察窗口不可直接混为同一人群或当月原因。',
    '异常筛查、金额分解和配送评分关联不证明因果；未完成误报评估。',
    '销售额不是利润；没有完整成本、库存、流量与营销信息，不承诺收益。',
    '情感独立人工金标准仍待建立；本流程不读取评论原文、不运行情感模型。',
]


def finding(text, *facts):
    return {'text': text, 'evidence_refs': [fact['fact_id'] for fact in facts]}


def recommendation(action, refs, target, hypothesis, risk, validation):
    return {'action': action, 'evidence_refs': refs, 'target_metric': target,
            'hypothesis': hypothesis, 'risk': risk, 'validation_plan': validation,
            'status': 'proposed_not_executed'}


def supervisor_policy(tools, task_id):
    scope = tools.call('scope')
    if task_id == 'plan':
        return {'scope': scope, 'findings': [], 'recommendations': [],
                'plan': ['核验九张结果表及其传统分析来源', '分别检查异常、预测、队列及满意度',
                         '汇总带证据的待验证建议', '审查引用、依赖和指标边界'],
                'limitations': ['调查顺序预先配置，不是主管动态规划。']}
    upstream = tools.call('upstream')
    audit = tools.call('audit')
    analysts = [output for output in upstream if output['role'] in ('data', 'sales', 'customer', 'satisfaction')]
    strategies = [output for output in upstream if output['role'] == 'strategy']
    return {'scope': scope, 'audit': audit,
            'findings': [entry for output in analysts for entry in output['findings']],
            'recommendations': [entry for output in strategies for entry in output['recommendations']],
            'limitations': LIMITS+[audit['limitation']]}


def data_policy(tools, task_id):
    integrity = tools.call('validate_sources')
    calendar = tools.call('calendar')
    values = calendar['values']
    return {'findings': [
        finding('九张补强表及其来源校验通过，后续角色读取同一份已验证内存快照。', integrity),
        finding(f"日历覆盖{values['months']}个月、{values['calendar_days']}天，其中零销售日{values['zero_sales_days']}天、无订单日{values['days_without_any_order']}天；缺记录不能直接解释为业务停业。", calendar),
    ], 'recommendations': [], 'limitations': ['检查覆盖和口径，不能证明原始采集没有遗漏。']}


def sales_policy(tools, task_id):
    findings = []
    if tools.enabled('anomalies'):
        for dimension, name in [('category', '品类'), ('customer_state', '客户州')]:
            fact = tools.call('anomalies', dimension=dimension)
            values = fact['values']
            findings.append(finding(f"{name}共{values['group_months']}个分组月份，销售额可评分{values['sales_scorable_months']}个，下降候选{values['decline_candidates']}个；未评分不代表正常。", fact))
            for row in values['largest_declines'][:3]:
                findings.append(finding(f"{name}{row['group']}在{row['month']}的销售额环比变化为R$ {row['sales_change_brl']:+,.2f}，属于优先复核候选；分解只表示金额变化构成。", fact))
    if not tools.enabled('forecast'):
        return {'findings': findings, 'recommendations': [], 'limitations': ['异常是历史筛查，不证明经营原因。']}
    errors = tools.call('forecast')
    v = errors['values']
    findings.append(finding(f"沿用验证集选定的{v['selected_model']}，{v['test_days']}个历史测试日的WAPE为{v['test_wape']:.2%}；不根据测试成绩更换模型。", errors))
    horizons = [row for row in v['by_horizon'] if row['split'] == 'test' and row.get('wape') is not None]
    if horizons:
        worst = max(horizons, key=lambda row: row['wape'])
        findings.append(finding(f"当前测试中，{worst['horizon_day']}天跨度的WAPE最高，为{worst['wape']:.2%}，样本为{worst['days']}天；这是误差定位，不应据此反复调参。", errors))
    months = [row for row in v['by_period'] if row['dimension'] == 'month' and row.get('wape') is not None]
    if months:
        worst = max(months, key=lambda row: row['wape'])
        findings.append(finding(f"测试月份中，{worst['period']}的WAPE最高，为{worst['wape']:.2%}，覆盖{worst['days']}天；有限月份不能证明季节规律。", errors))
    intervals = tools.call('intervals')
    v = intervals['values']
    findings.append(finding(f"名义{v['nominal_coverage']:.0%}经验区间的测试覆盖率为{v['empirical_coverage']:.2%}，平均宽度R$ {v['mean_width_brl']:,.2f}，平均实际日销售额R$ {v['mean_actual_sales_brl']:,.2f}；高覆盖不能单独证明预测精确。", intervals))
    findings.append(finding(f"未来预测中{v['supported_future_days']}天有匹配跨度校准、{v['unsupported_future_days']}天区间留空；短期回测不能支持年度季节性结论。", intervals, errors))
    return {'findings': findings, 'recommendations': [],
            'limitations': ['历史异常候选需要进一步调查，不能直接归因为销量、价格、竞争或营销变化。']}


def customer_policy(tools, task_id):
    findings = []
    for horizon in tools.horizons:
        fact = tools.call('cohorts', horizon_days=horizon)
        v = fact['values']
        if v['eligible_customers']:
            text = (f"完整{horizon}天随访队列共有{v['eligible_customers']:,}名客户，"
                    f"其中{v['repeat_customers']:,}名复购，累计复购率{v['cumulative_repeat_rate']:.2%}。")
        else:
            text = f'没有完整{horizon}天随访队列，不能计算该跨度复购率。'
        findings.append(finding(text, fact))
        if v['small_sample_cohorts']:
            findings.append(finding(f"{horizon}天随访中有{len(v['small_sample_cohorts'])}个不足30人的月份，不用于判断队列趋势；单人队列的极端比例不代表普遍行为。", fact))
        sufficient = sorted(v['sufficient_cohorts'], key=lambda row: row['cohort'])
        if len(sufficient) >= 2:
            previous, latest = sufficient[-2:]
            findings.append(finding(f"最近两个样本充足的完整{horizon}天队列：{previous['cohort']}为{previous['cumulative_repeat_rate']:.2%}（{previous['eligible_customers']:,}人），{latest['cohort']}为{latest['cumulative_repeat_rate']:.2%}（{latest['eligible_customers']:,}人）；不同首购人群的描述差异不等于已证实趋势。", fact))
    return {'findings': findings, 'recommendations': [],
            'limitations': ['各随访跨度的完整队列可能不同，不直接比较总体比例推断人群改善；复购不是流失概率。']}


def satisfaction_policy(tools, task_id):
    overall = tools.call('satisfaction', dimension='overall')
    rows = {row['delivery_group']: row for row in overall['values']['rows']}
    findings = []
    for key, name in [('all', '总体'), ('late', '延误组'), ('on_time', '准时组')]:
        row = rows.get(key)
        if row and row['reviewed_orders'] >= 30:
            findings.append(finding(f"{name}有评分订单{row['reviewed_orders']:,}个，差评率{row['low_review_rate']:.2%}，Wilson95%区间[{row['low_review_ci95_low']:.2%}, {row['low_review_ci95_high']:.2%}]；评分缺失订单{row['unreviewed_orders']:,}个。", overall))
    if not findings:
        findings.append(finding('总体及配送分层评分样本不足30，暂不判断差评率差异。', overall))
    if all(rows.get(key, {}).get('reviewed_orders', 0) >= 30 for key in ('late', 'on_time')):
        gap = rows['late']['low_review_rate']-rows['on_time']['low_review_rate']
        findings.append(finding(f'延误组与准时组的差评率相差{gap*100:+.2f}个百分点，这是同期描述性关联，未控制地区和商品结构。', overall))
    for dimension, name in [('customer_state', '客户州'), ('category', '品类')]:
        fact = tools.call('satisfaction', dimension=dimension)
        values = fact['values']
        if values['rows']:
            row = values['rows'][0]
            findings.append(finding(f"至少30条评分的{name}中，{row['group']}的差评率排序最高，为{row['low_review_rate']:.2%}，有评分订单{row['reviewed_orders']:,}个；需结合区间及缺评复核。", fact))
        else:
            findings.append(finding(f'{name}没有达到30条评分门槛的分组，不进行差评比例排名。', fact))
    return {'findings': findings, 'recommendations': [],
            'limitations': ['配送与差评关联不能解释为因果；小样本、选择性缺评和多重排名均会影响判断。']}


def strategy_policy(tools, task_id):
    outputs = tools.call('upstream')
    # This worker sees upstream evidence through its read-only tool, not broker internals.
    facts = {}
    for output in outputs:
        facts.update(output['evidence_facts'])
    recs = []
    for dimension in ('category', 'customer_state'):
        ref = f'sales.anomalies.{dimension}'
        v = facts.get(ref, {}).get('values', {})
        if v.get('largest_declines'):
            row = v['largest_declines'][0]
            recs.append(recommendation(
                f"优先复核{row['month']}的{row['group']}销售下降候选，补查订单量、单均金额与商品占比。", [ref],
                '同口径日均商品销售额、订单数与单均商品金额',
                '候选可能包含真实经营变化，也可能受到覆盖或商品结构影响，机制未知。',
                '筛查存在误报；未经复核直接调价或促销可能增加成本。',
                '先核对来源与相邻月份，按同一州/品类切片复算；记录候选确认率，再决定是否开展业务试验。'))
    customer_refs = [ref for ref in facts if ref.startswith('customer.cohort.')]
    ref = max(customer_refs, key=lambda ref: facts[ref]['values']['horizon_days']) if customer_refs else None
    if ref and facts[ref]['values']['eligible_customers']:
        horizon = facts[ref]['values']['horizon_days']
        recs.append(recommendation(f'以完整{horizon}天队列为历史基线，先研究复购稀疏的业务特征，再设计小范围复购试验。', [ref],
            f'相同完整随访窗口的{horizon}天累计复购率', '触达或服务改善可能影响复购，当前证据未识别有效机制。',
            'Olist交易场景不一定适合高频复购；无同意触达和成本信息，不能直接执行营销。',
            f'获得业务条件后预先定义对照组、完整{horizon}天随访和成本指标；小样本月份单列，不用短窗口提前判断成功。'))
    ref = 'satisfaction.overall'
    rows = {row['delivery_group']: row for row in facts.get(ref, {}).get('values', {}).get('rows', [])}
    if (all(rows.get(key, {}).get('reviewed_orders', 0) >= 30 for key in ('late', 'on_time'))
            and rows['late']['low_review_rate'] > rows['on_time']['low_review_rate']):
        recs.append(recommendation('优先审查延误订单的物流节点与售后流程，按州和品类复核后再选择试点。', [ref],
            '有效配送订单延误率、有评分订单差评率及缺评比例',
            '配送改善可能与满意度改善有关，当前关联尚不能证明因果。',
            '商品质量、地区结构和缺评选择可能混杂；物流加速可能增加成本。',
            '在同地区和同品类设计对照或分阶段试点，同时跟踪延误率、差评率、评分覆盖和成本。'))
    ref = 'sales.forecast.intervals'
    if facts.get(ref, {}).get('values', {}).get('unsupported_future_days'):
        recs.append(recommendation('预测暂用于历史误差检查，补足长跨度回测后再考虑库存或销量规划。', [ref, 'sales.forecast.errors'],
            '按跨度WAPE、区间覆盖率及平均宽度', '匹配跨度的更多校准数据可能改善不确定性刻画，尚待验证。',
            '高覆盖可能仅因区间过宽；验证集既选模又校准可能乐观，历史规律可能变化。',
            '冻结模型和区间规则，增加独立时间窗及长跨度回测；同时报告覆盖、宽度与样本量，禁止用现有测试集反复调参。'))
    return {'findings': [], 'recommendations': recs,
            'limitations': ['建议由显式条件规则生成，均未执行，不代表收益承诺或模型推理。']}


POLICIES = {'supervisor': supervisor_policy, 'data': data_policy, 'sales': sales_policy,
            'customer': customer_policy, 'satisfaction': satisfaction_policy, 'strategy': strategy_policy}


@dataclass(frozen=True)
class RuleAgent:
    key: str

    def run(self, tools, task_id):
        return POLICIES[self.key](tools, task_id)


def render_report(result):
    lines = ['# 六角色顺序分析（规则后端，无大模型）',
             '本次读取传统分析证据，由六个角色按固定策略调用工具。模型调用0次；没有执行CrewAI模型推理或主管自主分派。']
    if result['status'] != 'completed':
        return '\n\n'.join(lines+['## 执行失败', result['error'], '后续任务停止，未发布建议。'])
    scope = result['evidence']['scope']
    lines += [f"统计窗口：{scope['window_start']}至{scope['window_end']}，全部地区及品类，货币{scope['currency']}。队列首购历史从{scope['cohort_history_start']}开始，完整随访截止同一窗口末日。",
              '## 主要发现']
    final = result['structured_report']
    for item in final['findings']:
        lines.append(f"- {item['text']} [证据：{', '.join(item['evidence_refs'])}]")
    lines += ['## 待验证建议（未执行）']
    for i, item in enumerate(final['recommendations'], 1):
        lines += [f"### {i}. {item['action']}", f"证据：{', '.join(item['evidence_refs'])}",
                  f"目标指标：{item['target_metric']}", f"假设：{item['hypothesis']}",
                  f"风险：{item['risk']}", f"验证计划：{item['validation_plan']}"]
    lines += ['## 解释边界']+['- '+text for text in final['limitations']]
    lines += ['## 审查结果', '引用、来源和任务依赖规则检查通过；不等于业务机制已被证实。',
              '事实值、口径与来源哈希见随报告保存的evidence.json；各角色输出及真实工具调用轨迹见run.json。']
    return '\n\n'.join(lines)


def run_analysis_workflow(outputs):
    started = time.perf_counter()
    broker = None
    tasks, final, active_task = [], {}, None
    result = {'mode': 'rules_sequential_no_llm', 'workflow': 'analysis', 'llm_calls': 0,
              'orchestration': 'fixed_sequential', 'status': 'running'}
    try:
        broker = AnalysisTools(outputs)
        agents = {key: RuleAgent(key) for key in ROLES}
        for task_id, dependencies in DEPENDENCIES.items():
            active_task = task_id
            if any(dependency not in broker.completed for dependency in dependencies):
                raise ValueError(f'任务{task_id}的依赖未完成')
            role = 'supervisor' if task_id in ('plan', 'review') else task_id
            before = len(broker.trace)
            output = agents[role].run(broker.bind(role, task_id), task_id)
            refs = {ref for entry in output['findings']+output['recommendations'] for ref in entry['evidence_refs']}
            if refs-set(broker.facts):
                raise ValueError(f'不存在的证据引用：{sorted(refs-set(broker.facts))}')
            output.update(task_id=task_id, role=role, role_name=ROLES[role][0], status='completed',
                          dependencies=dependencies, tool_calls=len(broker.trace)-before,
                          evidence_facts={ref: broker.facts[ref] for ref in refs})
            broker.completed[task_id] = output
            tasks.append(output)
            if task_id == 'review':
                final = output
        result.update(status='completed', structured_report=final, validation=final['audit'])
    except (ValueError, KeyError, TypeError, OSError) as exc:
        result.update(status='failed', error=str(exc), failed_task=active_task,
                      structured_report={}, validation={'passed': False})
        tasks.append({'task_id': active_task, 'status': 'failed', 'error': str(exc)})
    result.update(tasks=tasks, tool_trace=broker.trace if broker else [],
        evidence={'schema_version': 'analysis_workflow.1', 'scope': broker.scope() if broker else {},
                  'facts': broker.facts if broker else {}, 'sources': broker.sources if broker else [],
                  'manifest_sha256': broker.manifest_hash if broker else None,
                  'source_sha256': broker.manifest.get('source_sha256', {}) if broker else {}},
        elapsed_seconds=time.perf_counter()-started)
    result['report'] = render_report(result)
    return result
