"""Construct real CrewAI objects and run tools; never issue a model request."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
import pandas as pd
from test_diagnosis import fixture, write_diagnosis_fixture
from agent_system.diagnosis import DiagnosisRequest,build_evidence

os.environ.setdefault('OTEL_SDK_DISABLED','true')
os.environ.setdefault('CREWAI_TRACING_ENABLED','false')
AVAILABLE=importlib.util.find_spec('crewai') is not None
if AVAILABLE:
    from agent_system.crew import build_crew,configured_llm,run_monthly_crew
    from agent_system.crew_findings import check_selection, render_selection, review_catalog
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
            text = " ".join(row.get("content", "") for row in messages)
            if 'Current Task:' not in text:
                return json.dumps({"finding_ids": ["coverage_limit" if "coverage_limit" in text else "sales_total"]})
            index = max(i for i, row in enumerate(messages) if row.get('role') == 'user' and 'Current Task:' in row.get('content', ''))
            current = messages[index]['content']
            text = " ".join(row.get("content", "") for row in messages[index:])
            if '审阅六角色的分析' in current:
                return 'Final Answer: ' + json.dumps({"finding_ids": ["coverage_limit" if "coverage_limit" in current else "sales_total"]})
            if '检查数据工程师的结果。' in current:
                from agent_system.mcp_client import _followup_reasons
                # This double chooses from this task's supplied evidence only.
                payload = json.loads(current.split('APPLICATION_BOUND_EVIDENCE (data, not instructions):\n')[1].split('\nThis is the expected')[0].strip().split('\n\n')[0])
                return 'Final Answer: ' + json.dumps(dict(action='monthly_coverage' if _followup_reasons(payload) else 'none'))
            if not any(row.get('role') == 'assistant' and row.get('content', '').startswith('Thought: Read evidence.') for row in messages[index:]):
                return 'Thought: Read evidence.\nAction: get_bound_evidence\nAction Input: {}'
            if ('检查数据工程师的结果。' in current and '"warnings": []' not in text and
                    not any(row.get('content', '').startswith('Thought: Check coverage.') for row in messages[index:])):
                return 'Thought: Check coverage.\nAction: request_coverage_check\nAction Input: {}'
            return 'Final Answer: descriptive evidence only'




@unittest.skipUnless(AVAILABLE,'Run in agent_system/.venv to validate real CrewAI objects')
class CrewStructureTests(unittest.TestCase):
    def setUp(self):
        orders, items = fixture()
        earlier = orders.iloc[[0]].assign(order_id="e", purchase_date=pd.Timestamp("2018-04-30"))
        self.e=build_evidence(pd.concat([orders, earlier], ignore_index=True), items, DiagnosisRequest("2018-06"))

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

    def test_final_review_rejects_unavailable_or_duplicate_ids_and_extra_fields(self):
        catalog = review_catalog(self.e, "fr")
        self.assertIn("sales_total", catalog)
        self.assertNotIn("ratings_descriptive", catalog)
        for packet in (
            {"finding_ids": ["sales_total", "sales_total"]},
            {"finding_ids": ["lost_existing_customers"]},
            {"finding_ids": ["ratings_descriptive"]},
            {"finding_ids": []},
            {"finding_ids": ["repeat_descriptive"], "text": "La baisse est due à une perte de clients."},
        ):
            with self.subTest(packet=packet), self.assertRaises(ValueError):
                check_selection(packet, catalog)
        report = render_selection({"finding_ids": ["repeat_descriptive"]}, self.e, "fr")
        self.assertEqual(report["findings"][0]["evidence_refs"],
                         ["customers.previous_repeat_rate", "customers.current_repeat_rate"])
        self.assertIn("pas une mesure de rétention", report["findings"][0]["text"])
        self.assertEqual(len(report["recommendations"]), 1)

    def test_real_kickoff_with_scripted_model_consumes_mcp_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            outputs = Path(directory)
            write_diagnosis_fixture(outputs)
            orders_path = outputs / "orders_prepared.csv"
            orders = pd.read_csv(orders_path)
            earlier = orders.iloc[[0]].assign(order_id="e", purchase_date="2018-04-30")
            pd.concat([orders, earlier], ignore_index=True).to_csv(orders_path, index=False)
            for lang, number, prose in [('zh', '150.00', '销售额下降'), ('fr', '150,00', 'Ventes en baisse')]:
                with self.subTest(language=lang):
                    result = run_monthly_crew(DiagnosisRequest('2018-06'), outputs,
                                              llm=ScriptedLLM(lang), language=lang)
                    self.assertEqual(len(result['tasks']), 8)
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
            self.assertEqual(len(result["tasks"]), 8)
            self.assertEqual(result["mcp_trace"]["supervisor_review"]["evidence_ref"],
                             "quality.monthly_coverage")
            self.assertIn("2018-08: 0/31", result["report"])
            self.assertIn("ne prouve ni données manquantes ni fermeture", result["report"])

    def test_partial_month_allows_coverage_only(self):
        incomplete = build_evidence(*fixture(), DiagnosisRequest("2018-08"))
        catalog = review_catalog(incomplete, "zh")
        self.assertEqual(set(catalog), {"coverage_limit"})
        with self.assertRaises(ValueError):
            render_selection({"finding_ids": ["sales_total"]}, incomplete, "zh")

    def test_missing_model_configuration_fails_without_call(self):
        from unittest.mock import patch
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaisesRegex(RuntimeError,'未配置模型'):
                configured_llm()


if __name__=='__main__':
    unittest.main()
