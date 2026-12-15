"""Construct real CrewAI objects and run tools; never issue a model request."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from test_diagnosis import fixture, write_diagnosis_fixture
from agent_system.diagnosis import DiagnosisRequest,build_evidence

os.environ.setdefault('OTEL_SDK_DISABLED','true')
os.environ.setdefault('CREWAI_TRACING_ENABLED','false')
AVAILABLE=importlib.util.find_spec('crewai') is not None
if AVAILABLE:
    from agent_system.crew import build_crew,check_report,configured_llm,run_monthly_crew
    from crewai import BaseLLM,Process

    class ConstructionOnlyLLM(BaseLLM):
        def __init__(self):
            super().__init__(model='construction-only',temperature=0)
        def call(self,*args,**kwargs):
            raise AssertionError('No model calls are permitted in this test')
        def supports_function_calling(self):
            return True


    class ScriptedLLM(ConstructionOnlyLLM):
        def __init__(self, language):
            super().__init__()
            self.language = language

        def supports_function_calling(self):
            return False

        def call(self, messages, *args, **kwargs):
            if not any(row.get('role') == 'assistant' and
                       'Action: get_bound_evidence' in row.get('content', '') for row in messages):
                return 'Thought: I need the evidence.\nAction: get_bound_evidence\nAction Input: {}'
            answer = json.dumps({
                'direction': 'decline',
                'findings': [{'text': '销售额下降。' if self.language == 'zh' else 'Les ventes sont en baisse.', 'evidence_refs': ['sales.change_brl']}],
                'limitations': ['比较不证明因果。' if self.language == 'zh' else 'Ce constat ne prouve pas une cause.'],
            }, ensure_ascii=False)
            return answer if kwargs.get('response_model') else 'Final Answer: ' + answer


@unittest.skipUnless(AVAILABLE,'Run in agent_system/.venv to validate real CrewAI objects')
class CrewStructureTests(unittest.TestCase):
    def setUp(self):
        self.e=build_evidence(*fixture(),DiagnosisRequest('2018-06'))

    def test_six_roles_seven_tasks_and_explicit_dependencies(self):
        crew,agents=build_crew(self.e,ConstructionOnlyLLM())
        self.assertEqual(len(agents),6)
        self.assertEqual(len(crew.tasks),7)
        self.assertEqual(crew.process,Process.sequential)
        self.assertIs(crew.tasks[0].agent,crew.tasks[-1].agent)
        self.assertEqual(len(crew.tasks[-1].context),5)
        for a in agents.values():
            self.assertFalse(a.allow_delegation)
            self.assertEqual(a.max_iter,4)

    def test_tools_are_bound_and_role_scoped(self):
        crew,agents=build_crew(self.e,ConstructionOnlyLLM())
        payload=json.loads(agents['sales'].tools[0].run())
        self.assertEqual(payload['facts']['sales.change_brl'],-150.)
        self.assertNotIn('customers.current',payload['facts'])
        payload=json.loads(agents['customer'].tools[0].run())
        self.assertEqual(payload['facts']['customers.current'],1)
        self.assertNotIn('sales.change_brl',payload['facts'])

    def test_final_report_requires_correct_direction_and_real_refs(self):
        r={'direction':'decline','findings':[{'text':'销售下降主要体现在订单减少和客单价降低。','evidence_refs':['sales.change_brl']}],
           'recommendations':[],'limitations':['算术分解不是因果分析']}
        check_report(r,self.e)
        r['direction']='increase'
        with self.assertRaises(ValueError):
            check_report(r,self.e)
        r['direction']='decline'
        r['findings'][0]['evidence_refs']=['nonexistent']
        with self.assertRaises(ValueError):
            check_report(r,self.e)

    def test_real_kickoff_with_scripted_model_consumes_mcp_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            outputs = Path(directory)
            write_diagnosis_fixture(outputs)
            for lang, number, prose in [('zh', '150.00', '销售额下降'), ('fr', '150,00', 'ventes sont en baisse')]:
                with self.subTest(language=lang):
                    result = run_monthly_crew(DiagnosisRequest('2018-06'), outputs,
                                              llm=ScriptedLLM(lang), language=lang)
                    self.assertEqual(len(result['tasks']), 7)
                    self.assertEqual(len({event['role'] for event in result['tool_trace']}), 6)
                    self.assertEqual(result['evidence']['facts']['sales.change_brl'], -150.)
                    self.assertIn(number, result['report'])
                    self.assertIn(prose, result['report'])
                    self.assertEqual(result['mcp_trace']['calls'][0]['evidence_ref'], 'diagnosis.monthly')

    def test_supervisor_followup_is_available_to_crew_when_needed(self):
        with tempfile.TemporaryDirectory() as directory:
            outputs = Path(directory)
            write_diagnosis_fixture(outputs)
            # July → August has no current eligible orders.
            result = run_monthly_crew(DiagnosisRequest("2018-08"), outputs,
                                      llm=ScriptedLLM("fr"), language="fr")
            self.assertEqual(len(result["tasks"]), 7)
            self.assertEqual(result["mcp_trace"]["supervisor_review"]["evidence_ref"],
                             "quality.monthly_coverage")
            self.assertIn("2018-08: 0/31", result["report"])
            self.assertIn("ne prouve ni données manquantes ni fermeture", result["report"])

    def test_model_prose_rejects_digits_and_wrong_script(self):
        for text, language in [('Les ventes ont perdu 20 BRL.', 'fr'), ('销售下降。', 'fr'),
                               ('Les ventes baissent.', 'zh')]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    check_report({'direction': 'decline',
                                  'findings': [{'text': text, 'evidence_refs': ['sales.change_brl']}],
                                  'limitations': ['不能证明原因。']},
                                 self.e, language)

    def test_missing_model_configuration_fails_without_call(self):
        from unittest.mock import patch
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaisesRegex(RuntimeError,'未配置模型'):
                configured_llm()


if __name__=='__main__':
    unittest.main()
