"""Verify selective dispatch, bounded result-driven follow-ups and evidence failures."""
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from test_analysis_workflow import write_fixture, sha
from agent_system.supervised_workflow import route_question, run_supervised_workflow, SupervisorManager
from agent_system.analysis_tools import AnalysisTools
from agent_system.analysis_workflow import POLICIES, run_analysis_workflow


class SupervisedWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        write_fixture(self.root)

    def run_question(self, question):
        with patch.object(socket.socket, 'connect', side_effect=AssertionError('No network')):
            result = run_supervised_workflow(self.root, question)
        self.assertEqual(result['status'], 'completed', result.get('error'))
        self.assertEqual(result['llm_calls'], 0)
        self.assertTrue(result['validation']['passed'])
        self.assertLessEqual(len(result['tasks']), 7)
        for task in result['tasks']:
            completed = [item['task_id'] for item in result['tasks'][:result['tasks'].index(task)]]
            self.assertTrue(set(task['dependencies']) <= set(completed))
        return result

    def test_customer_only_and_requested_horizon(self):
        result = self.run_question('30天客户复购率如何？')
        self.assertEqual(result['selected_agents'], ['supervisor', 'data', 'customer'])
        self.assertEqual(len(result['tasks']), 4)
        calls = [event for event in result['tool_trace'] if event['role'] == 'customer']
        self.assertEqual([event['parameters'] for event in calls], [{'horizon_days': 30}])
        self.assertFalse(result['structured_report']['recommendations'])
        self.assertNotIn('sales', {event['role'] for event in result['tool_trace']})
        skipped = [event for event in result['decisions'] if event['action'] == 'skipped']
        self.assertEqual({event['role'] for event in skipped}, {'sales', 'satisfaction', 'strategy'})

    def test_multiple_horizons_and_improvement_request(self):
        result = self.run_question('比较30/60/90天复购率，如何提高？')
        self.assertEqual(result['selected_agents'], ['supervisor', 'data', 'customer', 'strategy'])
        calls = [event['parameters']['horizon_days'] for event in result['tool_trace'] if event['tool'] == 'cohorts']
        self.assertEqual(calls, [30, 60, 90])
        self.assertEqual(len(result['structured_report']['recommendations']), 1)

    def test_forecast_does_not_run_anomaly_or_other_analysts(self):
        result = self.run_question('销售预测准确吗，有什么建议？')
        self.assertEqual(result['selected_agents'], ['supervisor', 'data', 'sales', 'strategy'])
        calls = [event['tool'] for event in result['tool_trace'] if event['role'] == 'sales']
        self.assertEqual(calls, ['forecast', 'intervals'])
        self.assertEqual(len(result['structured_report']['recommendations']), 1)
        strategy = next(task for task in result['tasks'] if task['role'] == 'strategy')
        self.assertEqual(strategy['dependencies'], ['sales'])

    def test_satisfaction_only(self):
        result = self.run_question('客户满意度和延误差评有什么关系？')
        self.assertEqual(result['selected_agents'], ['supervisor', 'data', 'satisfaction'])
        self.assertFalse(result['structured_report']['recommendations'])

    def test_quality_only_has_no_specialists(self):
        result = self.run_question('检查数据质量和日历覆盖')
        self.assertEqual(result['selected_agents'], ['supervisor', 'data'])
        self.assertEqual(len(result['tasks']), 3)

    def test_mixed_question_and_explicit_exclusions(self):
        result = self.run_question('分析复购和差评，给出建议，不要分析销售')
        self.assertEqual(result['selected_agents'], ['supervisor', 'data', 'customer', 'satisfaction', 'strategy'])
        self.assertNotIn('sales', result['selected_agents'])
        no_advice = self.run_question('分析复购，不需要建议')
        self.assertNotIn('strategy', no_advice['selected_agents'])

    def test_decline_investigation_triggers_bounded_background_checks(self):
        result = self.run_question('为什么销售下降？请给建议')
        self.assertEqual(len(result['selected_agents']), 6)
        reasons = [event['reason'] for event in result['decisions'] if event['action'] == 'scheduled']
        self.assertEqual(sum('下降调查发现候选' in reason for reason in reasons), 2)
        self.assertNotIn('forecast', [event['tool'] for event in result['tool_trace']])
        self.assertEqual(len(result['tasks']), 7)

    def test_no_candidates_means_no_background_checks(self):
        path = self.root/'supplement/segmented_anomalies.csv'
        frame = pd.read_csv(path)
        frame['decline_alert'] = False
        frame.to_csv(path, index=False)
        manifest_path = self.root/'supplement/evidence.json'
        manifest = json.loads(manifest_path.read_text())
        for entry in manifest['tables']:
            if entry['file'] == path.name:
                entry['sha256'] = sha(path)
        manifest_path.write_text(json.dumps(manifest))
        result = self.run_question('为什么销售下降？')
        self.assertEqual(result['selected_agents'], ['supervisor', 'data', 'sales'])
        self.assertTrue(any(event['action'] == 'no_followup' for event in result['decisions']))

    def test_exclusion_also_prevents_background_dispatch(self):
        result = self.run_question('为什么销售下降？不要分析复购')
        self.assertNotIn('customer', result['selected_agents'])
        self.assertIn('satisfaction', result['selected_agents'])

    def test_unknown_questions_do_not_read_data_or_default_to_all(self):
        for question in ('随便看看', '', None, 'x'*2001):
            result = run_supervised_workflow(self.root/'does-not-exist', question)
            self.assertEqual(result['status'], 'needs_clarification')
            self.assertFalse(result['tool_trace'])
            self.assertFalse(result['structured_report'])

    def test_unsupported_scope_and_metrics_are_explicit(self):
        for question in ('2018-06销售为什么下降', 'SP州的复购如何', '利润最高的品类', '15天复购率', '今天的预测'):
            result = run_supervised_workflow(self.root/'does-not-exist', question)
            self.assertIn(result['status'], ('unsupported_scope', 'unsupported_evidence'))
            self.assertFalse(result['tool_trace'])

    def test_task_profile_enforces_restricted_tool_and_horizon(self):
        manager = SupervisorManager('30天复购和销售预测', route_question('30天复购和销售预测'))
        broker = AnalysisTools(self.root, manager.dependencies, manager.profiles)
        broker.bind('data', 'data').call('validate_sources')
        with self.assertRaises(PermissionError):
            broker.bind('sales', 'sales').call('anomalies')
        with self.assertRaises(PermissionError):
            broker.bind('customer', 'customer').call('cohorts', horizon_days=90)
        with self.assertRaises(ValueError):
            broker.bind('satisfaction', 'satisfaction')

    def test_corrupted_source_stops_unselected_and_selected_workers(self):
        (self.root/'orders_prepared.csv').write_text('changed')
        result = run_supervised_workflow(self.root, '复购有什么建议？')
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['failed_task'], 'data')
        self.assertIn('data', result['selected_agents'])
        self.assertFalse(result['structured_report'])
        self.assertFalse(any(event['role'] == 'customer' for event in result['tool_trace']))

    def test_final_audit_rejects_bad_advice_with_dynamic_dependencies(self):
        original = POLICIES['strategy']
        def broken(tools, task):
            result = original(tools, task)
            result['recommendations'][0]['risk'] = ''
            return result
        with patch.dict(POLICIES, {'strategy': broken}):
            result = run_supervised_workflow(self.root, '客户复购有什么建议？')
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['failed_task'], 'review')
        self.assertFalse(result['structured_report'])

    def test_sequential_comparison_still_runs_all_roles(self):
        result = run_analysis_workflow(self.root)
        self.assertEqual(result['status'], 'completed', result.get('error'))
        self.assertEqual(len(result['tasks']), 7)
        self.assertEqual(len(result['structured_report']['recommendations']), 5)


if __name__ == '__main__':
    unittest.main()
