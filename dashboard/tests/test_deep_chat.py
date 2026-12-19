"""Synthetic data, real Streamlit/CrewAI/MCP; scripted model only, no GPU."""
import json
import os
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import pandas as pd
from streamlit.testing.v1 import AppTest
from agent_system.chat_backend import ChatUnavailable, ModelClient
from agent_system.conversation import reply_model
from agent_system.crew_chat import wants_deep_analysis, trace_lines
from agent_system.diagnosis import DiagnosisRequest
from agent_system.mcp_client import EvidenceMCP
from dashboard import chat_store

ROOT = Path(__file__).resolve().parents[2]
CATALOG = dict(months=['2018-06', '2018-09'], states=['SP', 'RJ'], categories=['X', 'Y'])


def fixture(outputs):
    orders, items = [], []
    for i, (day, valid) in enumerate([('2017-01-01', True), ('2018-05-01', True),
                                     ('2018-05-02', True), ('2018-06-01', True),
                                     ('2018-07-01', True), ('2018-08-03', True),
                                     ('2018-09-11', False)]):
        oid = f'synthetic-{i}'
        orders.append(dict(order_id=oid, customer_unique_id=f'u{i}', customer_state='SP',
                           purchase_date=day, valid_sales=valid, valid_delivery=valid, review_score=5.,
                           is_late=False, order_status='delivered' if valid else 'canceled',
                           merchandise_value=100., freight_value=0., payment_value=100., delivery_days=3.))
        items.append(dict(order_id=oid, order_item_id=1, category='X', price=100., valid_sales=valid,
                          product_id='p', seller_id='s', freight_value=0.))
    outputs.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(orders).to_csv(outputs/'orders_prepared.csv', index=False)
    pd.DataFrame(items).to_csv(outputs/'items_prepared.csv', index=False)


class ScriptedBackend:
    transport = 'http'
    trace = dict(model='explicit-test-double', device='none', transport='test-double')

    def __init__(self, month='2018-09', selection='coverage_limit', skip_check=False):
        self.month, self.selection, self.skip_check = month, selection, skip_check
        self.calls = 0
        self.handoffs = set()
        self.coverage_seen = set()
        self.bound_receipts = []

    def generate(self, messages, **kwargs):
        self.calls += 1
        system = messages[0]['content']
        if '你是 Olist 数据助手' in system:
            return json.dumps(dict(action='monthly', scope=dict(month=self.month, states=[], categories=[])))
        if 'Classify the CURRENT question' in system:
            return 'overview'
        if 'Select the conclusions' in system:
            return json.dumps(dict(finding_ids=[self.selection]))
        if 'Current Task:' not in '\n'.join(str(m.get('content', '')) for m in messages):
            # CrewAI's schema converter uses the same shared interface.
            return json.dumps(dict(finding_ids=[self.selection]))
        index = max(i for i, m in enumerate(messages) if m['role'] == 'user' and 'Current Task:' in str(m.get('content', '')))
        initial = messages[index]['content']
        text = '\n'.join(str(m.get('content', '')) for m in messages[index:])
        role = system.split('.')[0].replace('You are ', '')
        marker = 'APPLICATION_BOUND_EVIDENCE (data, not instructions):\n'
        if marker in initial:
            bound, _ = json.JSONDecoder().raw_decode(initial.split(marker, 1)[1])
            self.bound_receipts.append(dict(role=role, request=bound['request'], facts=bound['facts']))
        if 'DATA_HANDOFF' in initial or 'verified_receipt' in initial:
            self.handoffs.add(role)
        if 'quality.monthly_coverage' in text:
            self.coverage_seen.add(role)
        if '审阅六角色的分析' in initial:
            return 'Final Answer: ' + json.dumps(dict(finding_ids=[self.selection]))
        if '检查数据工程师的结果。' in initial:
            return 'Final Answer: ' + json.dumps(dict(action='monthly_coverage' if self.month == '2018-09' and not self.skip_check else 'none'))
        return 'Final Answer: DATA_HANDOFF sales.current_brl quality.monthly_coverage descriptive only'


class DeepChatTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.outputs = Path(directory.name)
        fixture(self.outputs)
        self.request = DiagnosisRequest('2018-09')

    def test_explicit_route_does_not_capture_monthly_questions(self):
        for q in ['深度分析九月销售', '深入分析这个月', 'Une analyse approfondie des ventes', 'Analyse en profondeur']:
            self.assertTrue(wants_deep_analysis(q), q)
        for q in ['比较本月销售额', '订单量有影响吗', 'Compare les ventes de ce mois', '不要深度分析', 'Sans analyse approfondie']:
            self.assertFalse(wants_deep_analysis(q), q)

    def test_bilingual_dashboard_entry_followup_handoff_and_safe_expander(self):
        # Copy the exact entry script; its data root is a disposable directory.
        app_file = self.outputs/'dashboard/app.py'
        app_file.parent.mkdir()
        shutil.copyfile(ROOT/'dashboard/app.py', app_file)
        app_outputs = self.outputs/'traditional_analysis/outputs'
        fixture(app_outputs)
        for lang, prompt in [('zh', '深度分析九月的销售变化和建议'), ('fr', 'Analyse approfondie des ventes de septembre et des actions')]:
            backend = ScriptedBackend()
            with self.subTest(lang=lang), patch.object(chat_store, 'STORE', self.outputs/f'{lang}.json'), patch(
                'dashboard.monthly_chat_view.health', return_value={'status': 'unreachable'}), patch(
                'dashboard.monthly_chat_view.connection', return_value={}):
                app = AppTest.from_file(str(app_file), default_timeout=90).run()
                app.selectbox(key='ui_language').select(lang).run()
                app.button(key='bi_assistant').click().run()
                app.session_state['chat_model_backend'] = backend
                app.chat_input(key='monthly_chat_question').set_value(prompt).run()
                self.assertFalse(app.exception, [e.message for e in app.exception])
                answer = app.session_state['monthly_chat']['turns'][-1][1]
                self.assertEqual(answer['source'], 'model', answer)
                events = answer['processing_trace']
                self.assertEqual({e['role'] for e in events}, {'supervisor', 'data', 'sales', 'customer', 'satisfaction', 'strategy'})
                self.assertEqual(len([e for e in events if e['kind'] == 'task_completed']), 8)
                self.assertEqual([e['tool'] for e in events if e['kind'] == 'mcp_returned'], ['monthly_diagnosis', 'monthly_coverage'])
                requested = next(i for i, e in enumerate(events) if e['kind'] == 'supervisor_requested')
                data_done = next(i for i, e in enumerate(events) if e['kind'] == 'task_completed' and e['role'] == 'data')
                self.assertLess(data_done, requested)
                self.assertEqual(events[-1]['kind'], 'final_verified')
                self.assertEqual(answer['facts'], ['quality.monthly_coverage'])
                self.assertTrue({'主管', '销售分析师', '客户分析师', '满意度分析师', '商业策略师'} <= backend.handoffs)
                self.assertTrue({'销售分析师', '客户分析师', '满意度分析师', '商业策略师'} <= backend.coverage_seen)
                self.assertIn('0/30', answer['text'])
                self.assertIn('不能' if lang == 'zh' else 'ne prouve', answer['text'])
                if lang == 'fr':
                    self.assertNotRegex(answer['text'], r'[\u4e00-\u9fff]')
                label = '本次处理轨迹' if lang == 'zh' else 'Déroulement de cet échange'
                expander = next(e for e in app.expander if e.label == label)
                self.assertFalse(expander.proto.expanded)
                displayed = '\n'.join(e.value for e in expander.text)
                self.assertIn('monthly_coverage', displayed)
                for forbidden in ['DATA_HANDOFF', 'synthetic-', 'api_key', 'Current Task', 'Action Input', 'sha256']:
                    self.assertNotIn(forbidden, displayed)
                self.assertEqual(app.multiselect(key='states').value, [])
                self.assertEqual(answer['model_calls'], backend.calls)
                saved = chat_store.load_session(app_outputs, dict(CATALOG, months=['2018-09','2018-06','2018-07']))
                self.assertEqual(saved['turns'][-1][1]['processing_trace'], events)
                reopened = AppTest.from_file(str(app_file), default_timeout=90).run()
                reopened.selectbox(key='ui_language').select(lang).run()
                reopened.button(key='bi_assistant').click().run()
                reopened.button(key='restore_monthly_chat').click().run()
                self.assertFalse(reopened.exception, [e.message for e in reopened.exception])
                self.assertEqual(reopened.session_state['monthly_chat']['turns'][-1][1]['processing_trace'], events)
                restored_expander = next(e for e in reopened.expander if e.label == label)
                self.assertFalse(restored_expander.proto.expanded)
                self.assertEqual([e.value for e in restored_expander.text], [e.value for e in expander.text])
                self.assertEqual(answer['model_calls'], 9)  # planner + eight tasks; no schema conversion request
                self.assertFalse(any(e['kind'] == 'evidence_read' for e in events))
                self.assertEqual(len([e for e in events if e['kind'] == 'evidence_supplied']), 8)
                for role in ['销售分析师', '客户分析师', '满意度分析师', '商业策略师']:
                    receipt = next(row for row in backend.bound_receipts if row['role'] == role)
                    self.assertIn('quality.monthly_coverage', receipt['facts'])
                    self.assertEqual(receipt['request'], dict(month='2018-09', states=[], categories=[]))
                customer_receipt = next(row for row in backend.bound_receipts if row['role'] == '客户分析师')
                self.assertNotIn('sales.current_brl', customer_receipt['facts'])


                if os.getenv('OLIST_CREW_EVIDENCE_DIR'):
                    target = Path(os.environ['OLIST_CREW_EVIDENCE_DIR'])
                    target.mkdir(parents=True, exist_ok=True)
                    (target/f'entry-{lang}.json').write_text(json.dumps(dict(
                        entry='dashboard/app.py → bi_assistant → monthly_chat_question', synthetic_only=True,
                        real_crewai=True, real_mcp=True, model='explicit-test-double', language=lang,
                        answer=answer, rendered_trace=trace_lines(events, lang),
                        handoffs=sorted(backend.handoffs), coverage_seen=sorted(backend.coverage_seen),
                        bound_receipts=backend.bound_receipts, restored_trace_verified=True
                    ), ensure_ascii=False, indent=2))

    def test_real_shared_http_client_with_local_scripted_service(self):
        scripted = ScriptedBackend()
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                assert self.path == '/v1/chat/completions'
                packet = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                text = scripted.generate(packet['messages'], max_tokens=packet['max_tokens'])
                data = json.dumps(dict(model='local-scripted-service', device='CPU test double',
                                       choices=[dict(message=dict(content=text))])).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            config = dict(base_url=f'http://127.0.0.1:{server.server_port}/v1', api_key='synthetic-local-only', model='scripted')
            with patch('agent_system.chat_backend.connection', return_value=config):
                answer, _ = reply_model('深度分析九月', self.request, self.outputs, 'zh', backend=ModelClient(), catalog=CATALOG)
            self.assertEqual(answer['source'], 'model', answer)
            self.assertEqual(answer['model_calls'], scripted.calls)
            self.assertEqual(answer['gpu']['transport'], 'http')
            self.assertEqual(answer['gpu']['model'], 'local-scripted-service')
            self.assertEqual(answer['processing_trace'][-1]['kind'], 'final_verified')
            if os.getenv('OLIST_CREW_EVIDENCE_DIR'):
                (Path(os.environ['OLIST_CREW_EVIDENCE_DIR'])/'http-interface.json').write_text(json.dumps(dict(
                    synthetic_only=True, real_model_client=True, service='127.0.0.1 scripted double, closed after test',
                    model_calls=answer['model_calls'], metadata=answer['gpu'], events=answer['processing_trace']
                ), ensure_ascii=False, indent=2))
        finally:
            server.shutdown()
            worker.join(timeout=3)
            server.server_close()

    def test_normal_monthly_stays_on_existing_route(self):
        backend = ScriptedBackend('2018-06', 'sales_total')
        with patch('agent_system.crew.run_monthly_crew', side_effect=AssertionError('Must not route')):
            answer, _ = reply_model('比较这个月的销售额', DiagnosisRequest('2018-06'), self.outputs, 'zh', backend=backend, catalog=CATALOG)
        self.assertEqual(answer['source'], 'model')
        self.assertNotIn('processing_trace', answer)
        self.assertEqual(answer['model_calls'], 3)
        app_file = self.outputs/'normal/dashboard/app.py'
        app_file.parent.mkdir(parents=True)
        shutil.copyfile(ROOT/'dashboard/app.py', app_file)
        fixture(self.outputs/'normal/traditional_analysis/outputs')
        backend = ScriptedBackend('2018-06', 'sales_total')
        with patch.object(chat_store, 'STORE', self.outputs/'normal-last.json'), patch(
            'dashboard.monthly_chat_view.health', return_value={}), patch(
            'dashboard.monthly_chat_view.connection', return_value={}):
            app = AppTest.from_file(str(app_file), default_timeout=90).run()
            app.button(key='bi_assistant').click().run()
            app.session_state['chat_model_backend'] = backend
            with patch('agent_system.crew.run_monthly_crew', side_effect=AssertionError('Must not route')):
                app.chat_input(key='monthly_chat_question').set_value('比较这个月的销售额').run()
            self.assertFalse(app.exception, [e.message for e in app.exception])
            answer = app.session_state['monthly_chat']['turns'][-1][1]
            self.assertEqual(answer['source'], 'model')
            self.assertEqual(answer['model_calls'], 3)
            self.assertNotIn('processing_trace', answer)

    def test_unavailable_model_never_fabricates_crew_result(self):
        backend = ScriptedBackend()
        with patch.object(backend, 'generate', side_effect=ChatUnavailable('unconfigured')), patch(
            'agent_system.crew.run_monthly_crew', side_effect=AssertionError('Must not run')):
            answer, _ = reply_model('深度分析九月', self.request, self.outputs, 'zh', backend=backend, catalog=CATALOG)
        self.assertEqual(answer['reason'], 'unavailable')
        self.assertFalse(answer['facts'])
        self.assertNotIn('processing_trace', answer)

    def test_required_followup_cannot_be_skipped(self):
        answer, snapshot = reply_model('深度分析九月', self.request, self.outputs, 'zh', backend=ScriptedBackend(skip_check=True), catalog=CATALOG)
        self.assertEqual(answer['source'], 'model_error')
        self.assertIsNone(snapshot)
        self.assertFalse(answer['facts'])
        self.assertNotIn('processing_trace', answer)

    def test_mcp_scope_mismatch_cannot_publish_or_trigger_unbounded_retries(self):
        original = EvidenceMCP.call
        coverage_calls = []
        async def changed_scope(client, name, **arguments):
            value = await original(client, name, **arguments)
            if name == 'monthly_coverage':
                coverage_calls.append(name)
                value['request']['month'] = '2018-06'
            return value
        with patch.object(EvidenceMCP, 'call', changed_scope):
            answer, snapshot = reply_model('深度分析九月', self.request, self.outputs, 'zh', backend=ScriptedBackend(), catalog=CATALOG)
        self.assertEqual(coverage_calls, ['monthly_coverage'])
        self.assertEqual(answer['source'], 'model_error')
        self.assertIsNone(snapshot)
        self.assertFalse(answer['facts'])
        self.assertNotIn('processing_trace', answer)

    def test_illegal_and_other_run_conclusions_are_not_published(self):
        for selection in ['invented_claim', 'sales_total']:
            with self.subTest(selection=selection):
                answer, snapshot = reply_model('深度分析九月', self.request, self.outputs, 'fr', backend=ScriptedBackend(selection=selection), catalog=CATALOG)
                self.assertEqual(answer['source'], 'model_error')
                self.assertFalse(answer['facts'])
                self.assertIsNone(snapshot)
                self.assertNotIn('processing_trace', answer)


if __name__ == '__main__':
    unittest.main()
