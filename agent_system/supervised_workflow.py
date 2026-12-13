"""Bounded supervisor routing over rule agents and existing evidence, without LLMs."""
import re
import time

from .analysis_tools import AnalysisTools
from .analysis_workflow import RuleAgent, LIMITS
from .roles import ROLES
from .languages import normalize_question


TOPICS = {
    'anomalies': ('销售', '销售额', '营收', '异常', '下降', '品类表现'),
    'forecast': ('预测', 'wape', 'mae', '回测', '区间覆盖'),
    'customer': ('复购', '留存', '队列', '随访', '客户分析', '客户结构'),
    'satisfaction': ('配送', '物流', '延误', '满意', '差评', '评分', '售后'),
    'data': ('数据质量', '缺失', '来源', '统计口径', '日历覆盖', '数据覆盖'),
}
ADVICE = ('建议', '策略', '改善', '优化', '提高', '提升', '改进', '怎么做', '如何做', '怎么办', '行动')
NEGATION = re.compile(r'^(?:请)?(?:不要|不看|不分析|无需|不需要|别)')


def route_question(question):
    if not isinstance(question, str) or not question.strip() or len(question) > 2000:
        return {'status': 'needs_clarification', 'message': '请输入不超过2000字的业务问题。'}
    q = normalize_question(question.strip())
    unsupported = ('利润', '盈利', '价格弹性', '流失概率', '库存优化', '实时', '今天', '明天',
                   '情感', '评论文本', '销售总额', '总销售额', '销售额是多少')
    if any(term in q for term in unsupported):
        return {'status': 'unsupported_evidence', 'message': '现有工具不能直接回答该指标或现实未来问题；可分析历史复购、差评配送关联、异常候选、预测误差和数据覆盖。'}
    if (re.search(r'20\d{2}[-年/]\d{1,2}', q)
            or re.search(r'(?<![a-z])(?:sp|rj|mg|pa|al|ac|am|ap|ba|ce|df|es|go|ma|ms|mt|pb|pe|pi|pr|rn|ro|rr|rs|sc|se|to)(?![a-z])', q)
            or any(term in q for term in ('只看', '仅看', '筛选', '州为', '品类为', '品类是'))):
        return {'status': 'unsupported_scope', 'message': '当前主管工具使用全局离线快照，不能执行指定月份/州/品类的局部调查；月度局部问题请使用“销售变化诊断”，不能将全局结果当作局部答案。'}
    positive, excluded, matches = set(), set(), {}
    advice, advice_excluded = False, False
    for clause in re.split(r'[，,。；;！？!?]', q):
        clause = clause.strip()
        negated = bool(NEGATION.match(clause))
        for topic, terms in TOPICS.items():
            hits = [term for term in terms if term in clause]
            if hits:
                (excluded if negated else positive).add(topic)
                matches.setdefault(topic, []).extend(hits)
        if any(term in clause for term in ADVICE):
            if negated:
                advice_excluded = True
            else:
                advice = True
        if not negated and any(term in clause for term in ('综合分析', '全面分析', '整体分析', '全部分析')):
            positive.update(('anomalies', 'forecast', 'customer', 'satisfaction'))
    topics = positive-excluded
    if 'forecast' in topics and not any(term in q for term in ('异常', '下降', '销售变化', '品类表现', '综合分析', '全面分析', '整体分析', '全部分析')):
        topics.discard('anomalies')
    if not topics:
        return {'status': 'needs_clarification', 'message': '未识别出支持的分析主题，请明确复购、配送满意度、销售异常、预测误差或数据质量；不会默认调用全部角色。'}
    day_groups = re.findall(r'((?:\d+\s*[/、,，和及]\s*)*\d+)\s*天', q)
    requested_days = [int(value) for group in day_groups for value in re.findall(r'\d+', group)]
    horizons = [value for value in requested_days if value in (30, 60, 90)]
    if 'customer' in topics and any(value not in (30, 60, 90) for value in requested_days):
        return {'status': 'unsupported_evidence', 'message': '现有客户队列仅支持30/60/90天完整随访，不能替代其他跨度的复购率。'}
    roles = []
    if topics & {'anomalies', 'forecast'}:
        roles.append('sales')
    roles.extend(role for role in ('customer', 'satisfaction') if role in topics)
    return {'status': 'routed', 'topics': sorted(topics), 'roles': roles,
            'excluded_topics': sorted(excluded), 'matched_terms': matches,
            'want_advice': advice and not advice_excluded,
            'horizons': sorted(set(horizons)) or [30, 60, 90],
            'investigate_declines': 'anomalies' in topics and any(term in q for term in ('为什么', '原因', '导致', '调查'))}


class SupervisorManager:
    """Select, dispatch, inspect results and schedule at most two background checks."""
    def __init__(self, question, route):
        self.question, self.route = question, route
        self.decisions = []
        self.dependencies = {'plan': [], 'data': ['plan']}
        self.profiles = {}
        self.pending = list(route['roles'])
        for role in self.pending:
            self.enqueue(role, ['data'], '问题关键词匹配，按主题分派')
        if 'sales' in self.pending:
            allowed = []
            if 'anomalies' in route['topics']:
                allowed.append('anomalies')
            if 'forecast' in route['topics']:
                allowed.extend(('forecast', 'intervals'))
            self.profiles['sales'] = {'allowed_tools': allowed}
        self.profiles['customer'] = {'horizons': route['horizons']}
        self.followups = 0

    def record(self, action, role, reason):
        self.decisions.append({'sequence': len(self.decisions)+1, 'action': action,
                               'role': role, 'reason': reason})

    def enqueue(self, role, dependencies, reason):
        if role in self.dependencies:
            return
        self.dependencies[role] = list(dependencies)
        self.record('scheduled', role, reason)

    def after_sales(self, broker):
        if not self.route['investigate_declines']:
            return
        refs = [ref for ref in broker.facts if ref.startswith('sales.anomalies.')]
        candidates = sum(broker.facts[ref]['values']['decline_candidates'] for ref in refs)
        if not candidates:
            self.record('no_followup', 'supervisor', '未发现下降候选，不触发客户/满意度背景补查')
            return
        for role in ('customer', 'satisfaction'):
            if role in self.dependencies or role in self.route['excluded_topics'] or self.followups >= 2:
                continue
            self.enqueue(role, ['data', 'sales'], '下降调查发现候选，补查全局背景；不同范围不能据此作因果归因')
            self.pending.append(role)
            self.followups += 1


def render_supervised_report(result):
    lines = ['# 主管按问题分派（规则后端，无大模型）', '问题：'+result['question'],
             '主管按显式规则选择角色、安排依赖并检查结果；模型调用0次。']
    if result['status'] != 'completed':
        return '\n\n'.join(lines+[result.get('error', result.get('message', '无法完成分析')), '未发布最终建议。'])
    scope = result['evidence']['scope']
    lines += [f"全局统计窗口：{scope['window_start']}至{scope['window_end']}；队列历史从{scope['cohort_history_start']}开始。",
              '调用角色：'+'、'.join(ROLES[role][0] for role in result['selected_agents']),
              '未调用角色：'+('、'.join(ROLES[role][0] for role in result['skipped_agents']) or '无'),
              '## 主管决策']
    lines += [f"- {item['action']} · {ROLES[item['role']][0]}：{item['reason']}" for item in result['decisions']]
    final = result['structured_report']
    lines += ['## 分析发现']+[f"- {item['text']} [证据：{', '.join(item['evidence_refs'])}]" for item in final['findings']]
    lines += ['## 待验证建议（未执行）']
    if not final['recommendations']:
        lines += ['本次未请求建议，或证据未触发建议规则。']
    for item in final['recommendations']:
        lines += [f"- {item['action']} [证据：{', '.join(item['evidence_refs'])}]",
                  f"  目标：{item['target_metric']}；假设：{item['hypothesis']}；风险：{item['risk']}；验证：{item['validation_plan']}"]
    lines += ['## 解释边界']+['- '+text for text in final['limitations']]
    return '\n\n'.join(lines)


def run_supervised_workflow(outputs, question):
    started = time.perf_counter()
    route = route_question(question)
    result = {'mode': 'rules_supervised_no_llm', 'workflow': 'supervised', 'orchestration': 'rule_supervisor',
              'question': question if isinstance(question, str) else '', 'llm_calls': 0, 'routing': route, 'tasks': [], 'decisions': [],
              'tool_trace': [], 'selected_agents': ['supervisor'], 'skipped_agents': [],
              'evidence': {'scope': {}, 'facts': {}, 'sources': []}, 'structured_report': {}}
    broker, active = None, 'plan'
    if route['status'] != 'routed':
        result.update(status=route['status'], message=route['message'], validation={'passed': False})
        result['skipped_agents'] = [role for role in ROLES if role != 'supervisor']
    else:
        manager = SupervisorManager(question, route)
        try:
            broker = AnalysisTools(outputs, manager.dependencies, manager.profiles)

            def execute(task, role):
                nonlocal active
                active = task
                deps = manager.dependencies[task]
                if any(dep not in broker.completed for dep in deps):
                    raise ValueError(f'任务{task}的依赖未完成')
                manager.record('dispatched', role, f'任务{task}依赖已满足')
                before = len(broker.trace)
                tools = broker.bind(role, task)
                if task == 'plan':
                    output = {'scope': tools.call('scope'), 'findings': [], 'recommendations': [], 'routing': route}
                elif task == 'review':
                    upstream = tools.call('upstream')
                    audit = tools.call('audit')
                    output = {'findings': [entry for item in upstream for entry in item['findings']],
                        'recommendations': [entry for item in upstream for entry in item['recommendations']],
                        'audit': audit, 'limitations': ['按关键词及返回证据规则分派，不是语言模型理解或推理。']
                            + LIMITS[1:]+[text for item in upstream for text in item.get('limitations', [])]}
                else:
                    output = RuleAgent(role).run(tools, task)
                refs = {ref for entry in output['findings']+output['recommendations'] for ref in entry['evidence_refs']}
                if refs-set(broker.facts):
                    raise ValueError('角色输出包含不存在的证据引用')
                output.update(task_id=task, role=role, role_name=ROLES[role][0], status='completed',
                    dependencies=list(deps), tool_calls=len(broker.trace)-before,
                    evidence_facts={ref: broker.facts[ref] for ref in refs})
                broker.completed[task] = output
                result['tasks'].append(output)
                manager.record('completed', role, f'任务{task}完成')
                return output

            execute('plan', 'supervisor')
            execute('data', 'data')
            index = 0
            while index < len(manager.pending):
                role = manager.pending[index]
                index += 1
                execute(role, role)
                if role == 'sales':
                    manager.after_sales(broker)
            if route['want_advice'] and manager.pending:
                manager.enqueue('strategy', manager.pending, '用户请求建议，汇总已选分析师的输出')
                execute('strategy', 'strategy')
            manager.dependencies['review'] = list(broker.completed)
            final = execute('review', 'supervisor')
            result.update(status='completed', structured_report=final, validation=final['audit'])
        except (ValueError, KeyError, TypeError, OSError) as exc:
            manager.record('stopped', 'supervisor', str(exc))
            result.update(status='failed', error=str(exc), failed_task=active, validation={'passed': False})
            role = 'supervisor' if active in ('plan', 'review') else active
            result['tasks'].append({'task_id': active, 'role': role, 'role_name': ROLES[role][0],
                'dependencies': manager.dependencies.get(active, []), 'status': 'failed', 'error': str(exc),
                'tool_calls': sum(event['task_id'] == active for event in broker.trace) if broker else 0})
        result['selected_agents'] = list(dict.fromkeys(task['role'] for task in result['tasks'] if 'role' in task))
        result['skipped_agents'] = [role for role in ROLES if role not in result['selected_agents']]
        for role in result['skipped_agents']:
            reason = '用户明确排除此主题' if role in route['excluded_topics'] else '未匹配主题且未触发证据补查'
            if role == 'strategy':
                reason = '用户未请求建议' if not route['want_advice'] else '没有可汇总的已完成分析，或流程已停止'
            manager.record('skipped', role, reason)
        result['decisions'] = manager.decisions
    if broker:
        result['tool_trace'] = broker.trace
        result['evidence'] = {'schema_version': 'supervised_workflow.1', 'scope': broker.scope(),
            'facts': broker.facts, 'sources': broker.sources, 'manifest_sha256': broker.manifest_hash,
            'source_sha256': broker.manifest.get('source_sha256', {})}
    result['elapsed_seconds'] = time.perf_counter()-started
    result['report'] = render_supervised_report(result)
    return result
