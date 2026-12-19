"""Final choice boundary, using the user's entry with real CrewAI/local MCP."""
import json
import os
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from agent_system import crew
from dashboard import chat_store, analysis_history
from dashboard.tests.test_deep_chat import fixture, ScriptedBackend, ROOT
from dashboard.tests.test_crew_receipts import complete_fixture


class ChoiceBackend(ScriptedBackend):
    def __init__(self, packets, **kwargs):
        super().__init__(**kwargs)
        self.packets = list(packets)
        self.final_requests = []

    def generate(self, messages, **kwargs):
        if messages[0]['content'].startswith('Select the conclusions'):
            self.calls += 1
            self.final_requests.append(dict(messages=messages, max_tokens=kwargs['max_tokens']))
            if not self.packets:
                raise AssertionError('No unbounded extra final request permitted')
            return self.packets.pop(0)
        return super().generate(messages, **kwargs)


class FinalChoiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.app_file = self.root/'dashboard/app.py'; self.app_file.parent.mkdir()
        shutil.copyfile(ROOT/'dashboard/app.py', self.app_file)
        self.outputs = self.root/'traditional_analysis/outputs'
        fixture(self.outputs)
        self.results = []

    def ask(self, backend, lang='zh', restore=False):
        prompt = '深度分析九月销售与建议' if lang == 'zh' else 'Analyse approfondie des ventes de septembre et des actions'
        if backend.month == '2018-06':
            prompt = '深度分析六月销售' if lang == 'zh' else 'Analyse approfondie des ventes de juin'
        started = time.perf_counter()
        with patch.object(chat_store, 'STORE', self.root/f'last-{lang}.json'), patch.object(
                analysis_history, 'STORE', self.root/f'analyses-{lang}.json'), patch(
                'dashboard.monthly_chat_view.health', return_value={}), patch(
                'dashboard.monthly_chat_view.connection', return_value={}):
            app = AppTest.from_file(str(self.app_file), default_timeout=90).run()
            app.selectbox(key='ui_language').select(lang).run()
            app.button(key='bi_assistant').click().run()
            app.session_state['chat_model_backend'] = backend
            app.chat_input(key='monthly_chat_question').set_value(prompt).run()
            self.assertFalse(app.exception, [e.message for e in app.exception])
            answer = app.session_state['monthly_chat']['turns'][-1][1]
            result = dict(language=lang, answer=answer, requests=backend.final_requests,
                          total_model_calls=backend.calls, seconds=time.perf_counter()-started)
            if restore:
                events = answer['processing_trace']
                label = '本次处理轨迹' if lang == 'zh' else 'Déroulement de cet échange'
                expander = next(e for e in app.expander if e.label == label)
                self.assertFalse(expander.proto.expanded)
                displayed = [e.value for e in expander.text]
                reopened = AppTest.from_file(str(self.app_file), default_timeout=90).run()
                reopened.selectbox(key='ui_language').select(lang).run()
                reopened.button(key='bi_assistant').click().run()
                reopened.button(key='restore_monthly_chat').click().run()
                self.assertFalse(reopened.exception)
                restored = reopened.session_state['monthly_chat']['turns'][-1][1]
                again = next(e for e in reopened.expander if e.label == label)
                self.assertEqual(restored['processing_trace'], events)
                self.assertEqual([e.value for e in again.text], displayed)
                self.assertFalse(again.proto.expanded)
                result['restored_exact_and_collapsed'] = True
        self.results.append(result)
        if os.getenv('OLIST_CREW_EVIDENCE_DIR'):
            (Path(os.environ['OLIST_CREW_EVIDENCE_DIR'])/(self._testMethodName+'.json')).write_text(
                json.dumps(self.results, ensure_ascii=False, indent=2))
        return answer

    def assert_rejected(self, backend):
        answer = self.ask(backend)
        self.assertEqual(answer['source'], 'model_error', answer)
        self.assertEqual(answer['facts'], [])
        self.assertNotIn('processing_trace', answer)
        self.assertEqual(len(backend.final_requests), 2)
        self.assertEqual(backend.calls, 10)
        return answer

    def test_bilingual_closed_menu_and_corrected_choice_restore(self):
        for lang in ['zh', 'fr']:
            with self.subTest(lang=lang):
                backend = ChoiceBackend(['{"finding_ids":["quality.monthly_coverage"]}',
                                         '{"finding_ids":["coverage_limit"]}'])
                answer = self.ask(backend, lang, restore=True)
                self.assertEqual(answer['source'], 'model', answer)
                self.assertEqual(answer['facts'], ['quality.monthly_coverage'])
                self.assertIn('0/30', answer['text'])
                self.assertIn('不能' if lang == 'zh' else 'ne prouve', answer['text'])
                if lang == 'fr': self.assertNotRegex(answer['text'], r'[\u4e00-\u9fff]')
                events = answer['processing_trace']
                self.assertEqual(events[-1]['finding_ids'], ['coverage_limit'])
                self.assertEqual([e['tool'] for e in events if e['kind']=='mcp_returned'], ['monthly_diagnosis','monthly_coverage'])
                self.assertEqual(len([e for e in events if e['kind']=='task_completed']),8)
                attempts = [e for e in events if e['kind']=='final_choice_attempt']
                self.assertEqual([e['validation'] for e in attempts], ['invalid','valid'])
                self.assertTrue(all(e['elapsed_seconds'] >= 0 for e in attempts))
                self.assertEqual(backend.calls, 10)
                for request in backend.final_requests:
                    self.assertEqual(request['max_tokens'], 120)
                    prompt = request['messages']
                    body = json.loads(prompt[1]['content'])
                    self.assertEqual(body['request'], dict(month='2018-09',states=[],categories=[]))
                    self.assertEqual(set(body['menu']), {'coverage_limit'})
                    self.assertEqual(body['periods'], dict(previous='2018-08',current='2018-09'))
                    text = json.dumps(prompt, ensure_ascii=False)
                    self.assertLess(len(text), 1500)
                    for forbidden in ['quality.monthly_coverage','DATA_HANDOFF','Current Task:','sales.current_brl','get_bound_evidence']:
                        self.assertNotIn(forbidden, text)
                self.assertEqual(len(backend.final_requests[1]['messages']),3)
                self.assertIn('final attempt',backend.final_requests[1]['messages'][-1]['content'])

    def test_repeated_same_evidence_reference_never_becomes_finding_alias(self):
        raw = '{"finding_ids":["quality.monthly_coverage"]}'
        self.assert_rejected(ChoiceBackend([raw,raw]))

    def test_other_scope_id_cannot_publish(self):
        raw = '{"finding_ids":["sales_total"]}'
        self.assert_rejected(ChoiceBackend([raw,raw]))

    def test_extra_fact_field_cannot_be_removed_by_converter(self):
        raw = '{"finding_ids":["coverage_limit"],"text":"客户严重流失"}'
        self.assert_rejected(ChoiceBackend([raw,raw]))

    def test_extra_prose_and_react_final_answer_cannot_be_stripped(self):
        raw = '客户严重流失。\nFinal Answer: {"finding_ids":["coverage_limit"]}'
        self.assert_rejected(ChoiceBackend([raw,raw]))

    def test_required_followup_cannot_publish_or_reach_final(self):
        backend = ChoiceBackend(['{"finding_ids":["coverage_limit"]}'], skip_check=True)
        answer = self.ask(backend)
        self.assertEqual(answer['source'],'model_error',answer)
        self.assertEqual(answer['facts'],[])
        self.assertEqual(backend.final_requests,[])
        self.assertEqual(backend.calls,4)

    def test_complete_june_rejects_coverage_limit_absent_from_menu(self):
        complete_fixture(self.outputs)
        raw = '{"finding_ids":["coverage_limit"]}'
        backend = ChoiceBackend([raw,raw],month='2018-06')
        self.assert_rejected(backend)
        for request in backend.final_requests:
            body=json.loads(request['messages'][1]['content'])
            self.assertEqual(body['request']['month'],'2018-06')
            self.assertNotIn('coverage_limit',body['menu'])
            self.assertIn('sales_total',body['menu'])

    def test_valid_first_selection_needs_one_final_call(self):
        backend = ChoiceBackend(['{"finding_ids":["coverage_limit"]}'])
        answer = self.ask(backend)
        self.assertEqual(answer['source'],'model',answer)
        self.assertEqual(len(backend.final_requests),1)
        self.assertEqual(backend.calls,9)

if __name__ == '__main__': unittest.main()
