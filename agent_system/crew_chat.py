"""Explicit deep-analysis route over the existing Crew and the shared model client."""
import re


def wants_deep_analysis(question):
    q = question.casefold()
    return bool(re.search(r'深度分析|深入分析|analyse\s+(?:approfondie|en profondeur)|analyser\s+en profondeur', q)) and not bool(
        re.search(r'(?:不要|无需|不需要).{0,3}(?:深度|深入)分析|(?:sans|pas d[’\'])\s*analyse\s+approfondie', q))


def shared_llm(backend):
    # Lazy import keeps normal monthly chat independent of CrewAI availability.
    from . import crew as _runtime
    from crewai import BaseLLM

    class SharedModelLLM(BaseLLM):
        def __init__(self):
            super().__init__(model='olist-shared-model-api', temperature=0)
            self.calls = 0

        def supports_function_calling(self):
            return False

        def call(self, messages, *args, **kwargs):
            if isinstance(messages, str):
                messages = [{'role': 'user', 'content': messages}]
            self.calls += 1
            current = next((m.get('content', '').split('Current Task:', 1)[1].lstrip()
                            for m in reversed(messages) if m.get('role') == 'user'
                            and 'Current Task:' in m.get('content', '')), '')
            budget = 120 if (current.startswith('检查数据工程师的结果。') or
                             messages[0].get('content', '').startswith('Select the conclusions')) else 1200
            return backend.generate(messages, max_tokens=budget)

    return SharedModelLLM()


ROLE_LABELS = {
    'supervisor': ('主管', 'Superviseur'), 'data': ('数据工程师', 'Ingénieur données'),
    'sales': ('销售分析师', 'Analyste ventes'), 'customer': ('客户分析师', 'Analyste clients'),
    'satisfaction': ('满意度分析师', 'Analyste satisfaction'), 'strategy': ('商业策略师', 'Stratège'),
}


def trace_lines(events, language):
    """Render only an allowlist of structured events; no raw task/model/tool payloads."""
    fr = language == 'fr'
    lines = []
    for event in events:
        role = ROLE_LABELS[event['role']][fr]
        kind = event['kind']
        if kind == 'task_completed':
            deps = ', '.join(str(i + 1) for i in event['dependencies'])
            lines.append(f'{role} · tâche {event["task"]+1} terminée' + (f' · résultats reçus : {deps}' if deps else '') if fr else
                         f'{role} · 任务 {event["task"]+1} 完成' + (f' · 接收上游任务：{deps}' if deps else ''))
        elif kind == 'evidence_supplied':
            lines.append(f'{role} · preuves liées fournies par l’application · tâche {event["task"]+1}' if fr else
                         f'{role} · 应用供给本轮受限证据 · 任务 {event["task"]+1}')
        elif kind == 'supervisor_decision':
            lines.append(f'{role} · décision du modèle : {event["action"]}' if fr else
                         f'{role} · 模型决策：{event["action"]}')
        elif kind == 'evidence_read':
            lines.append(f'{role} · lecture des preuves liées à cet échange' if fr else
                         f'{role} · 读取本轮绑定证据')
        elif kind == 'supervisor_requested':
            lines.append(f'{role} · demande un contrôle MCP complémentaire de couverture' if fr else
                         f'{role} · 决定追加 MCP 覆盖取证')
        elif kind == 'mcp_returned' and event['tool'] in {'monthly_diagnosis', 'monthly_coverage'}:
            actor = ('Application (droits superviseur)' if fr else '应用取证（主管权限）') if event.get('origin') == 'application' else role
            lines.append(f'{actor} · MCP/stdio · {event["tool"]} · ' + ('retour vérifié' if fr else '返回已核验'))
            for row in event.get('coverage', {}).values():
                lines.append((f'{row["month"]} : ventes sur {row["scoped_sales_days"]}/{row["calendar_days"]} jours ; '
                              f'source sur {row["source_record_days"]}/{row["calendar_days"]} jours') if fr else
                             f'{row["month"]}：有效销售 {row["scoped_sales_days"]}/{row["calendar_days"]} 天；源记录 {row["source_record_days"]}/{row["calendar_days"]} 天')
        elif kind == 'final_verified':
            lines.append(f'{role} · sélection finale contrôlée sur les preuves de cet échange' if fr else
                         f'{role} · 最终选择已按本轮证据核对')
    return lines
