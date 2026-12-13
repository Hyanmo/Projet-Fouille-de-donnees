"""Offline integration: role tools, conditional advice, provenance and fail-closed runs."""
import hashlib
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from agent_system.analysis_tools import AnalysisTools, SOURCES, TABLES
from agent_system.analysis_workflow import run_analysis_workflow, POLICIES
from agent_system.diagnosis import save_run
from traditional_analysis.olist_analysis.supplement import EVIDENCE_SCHEMA


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_fixture(root):
    folder = root/'supplement'
    folder.mkdir()
    for filename in SOURCES:
        path = root/filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fixture source\n')
    pd.DataFrame([{'training_start': '2017-01-01', 'training_end': '2018-07-31',
                   'selected_model': 'fixed'}]).to_csv(root/'ml_forecast_config.csv', index=False)
    cohorts = []
    for horizon in (30, 60, 90):
        for month, n, repeats, full in [('2016-12', 1, 1, True), ('2017-01', 100, 2, True), ('2018-07', 100, 0, False)]:
            cohorts.append(dict(cohort=month, horizon_days=horizon, customers=n, eligible_customers=n if full else 0,
                repeat_customers=repeats, fully_observed=full, cumulative_repeat_rate=repeats/n if full else np.nan))
    anomalies = []
    for dimension, group in [('category', 'X'), ('customer_state', 'SP')]:
        for month, sales, change, candidate in [('2018-06', 100., np.nan, False), ('2018-07', 50., -50., True)]:
            anomalies.append(dict(dimension=dimension, group=group, month=month, sales_brl=sales,
                sales_change_brl=change, sales_brl_scorable=candidate, decline_alert=candidate,
                decomposition_status='available' if candidate else 'unavailable',
                order_count_effect_brl=-25 if candidate else np.nan,
                order_value_effect_brl=-25 if candidate else np.nan))
    satisfaction = []
    for dimension, group, delivery, n, low, late in [
        ('overall', 'all', 'all', 100, 20, 40), ('overall', 'all', 'late', 40, 16, 40),
        ('overall', 'all', 'on_time', 60, 4, 0), ('customer_state', 'SP', 'all', 100, 20, 40),
        ('category', 'X', 'all', 100, 20, 40)]:
        rate = low/n
        satisfaction.append(dict(dimension=dimension, group=group, delivery_group=delivery,
            orders=n, reviewed_orders=n, unreviewed_orders=0, low_review_orders=low,
            low_review_rate=rate, low_review_ci95_low=max(0, rate-.05), low_review_ci95_high=min(1, rate+.05),
            valid_delivery_orders=n, late_orders=late, late_rate=late/n, small_review_sample=False))
    test_dates = pd.date_range('2018-06-06', periods=56)
    test = pd.DataFrame(dict(model='fixed', date=test_dates, actual_brl=100., predicted_brl=100.,
        lower_brl=80., upper_brl=120., covered=True, calibration_end='2018-06-05',
        nominal_coverage=.9, horizon_day=list(range(1, 8))*8))
    future = pd.DataFrame(dict(date=pd.date_range('2018-08-01', periods=28), model='fixed',
        predicted_brl=100., horizon_day=np.arange(1, 29)))
    supported = future.horizon_day.le(7)
    future['lower_brl'], future['upper_brl'] = np.where(supported, 80., np.nan), np.where(supported, 120., np.nan)
    future['interval_status'] = np.where(supported, 'validation_calibrated', 'unsupported_horizon')
    months = pd.period_range('2017-01', '2018-07', freq='M')
    calendar = pd.DataFrame(dict(month=months.astype(str), calendar_days=months.days_in_month,
        sales_brl=months.days_in_month*100., sales_per_calendar_day_brl=100., zero_sales_days=0,
        days_without_any_order=0))
    frames = {
        'cohort_retention': pd.DataFrame(cohorts), 'segmented_anomalies': pd.DataFrame(anomalies),
        'satisfaction_uncertainty': pd.DataFrame(satisfaction), 'forecast_interval_test': test,
        'forecast_intervals': future, 'forecast_calendar_coverage': calendar,
        'forecast_interval_coverage': pd.DataFrame(dict(horizon_day=np.arange(1, 8), days=8, empirical_coverage=1., mean_interval_width_brl=40.)),
        'forecast_horizon_metrics': pd.DataFrame(dict(split='test', model='fixed', horizon_day=np.arange(1, 8),
            days=8, absolute_error_total=80., actual_total=800., mae_brl=10., wape=.1)),
        'forecast_period_metrics': pd.DataFrame([dict(dimension='month', period='2018-07', days=31, wape=.1)]),
    }
    entries = []
    for name, frame in frames.items():
        path = folder/f'{name}.csv'
        frame.to_csv(path, index=False)
        entries.append(dict(file=path.name, rows=len(frame), sha256=sha(path), grain='fixture grain',
                            denominator='fixture denominator', limitations='fixture limitation'))
    manifest = dict(schema_version=EVIDENCE_SCHEMA, window_start='2017-01-01', window_end='2018-07-31',
        cohort_history_start='2016-12-01', scope='全局历史证据', currency='BRL', selected_forecast_model='fixed',
        source_sha256={filename: sha(root/filename) for filename in SOURCES}, tables=entries,
        sentiment_audit={'status': 'pending_human_annotation'})
    (folder/'evidence.json').write_text(json.dumps(manifest))
    (folder/'report_zh.md').write_text('DO_NOT_USE_PREWRITTEN_REPORT')


class AnalysisWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        write_fixture(self.root)

    def rewrite(self, name, mutate):
        path = self.root/'supplement'/f'{name}.csv'
        frame = pd.read_csv(path)
        mutate(frame)
        frame.to_csv(path, index=False)
        manifest_path = self.root/'supplement/evidence.json'
        manifest = json.loads(manifest_path.read_text())
        for entry in manifest['tables']:
            if entry['file'] == path.name:
                entry.update(sha256=sha(path), rows=len(frame))
        manifest_path.write_text(json.dumps(manifest))

    def test_six_roles_actual_tool_calls_no_network_and_seven_dependencies(self):
        with patch.object(socket.socket, 'connect', side_effect=AssertionError('Network forbidden')):
            result = run_analysis_workflow(self.root)
        self.assertEqual(result['status'], 'completed', result.get('error'))
        self.assertEqual(result['llm_calls'], 0)
        self.assertEqual([task['task_id'] for task in result['tasks']],
                         ['plan', 'data', 'sales', 'customer', 'satisfaction', 'strategy', 'review'])
        self.assertEqual(len({task['role'] for task in result['tasks']}), 6)
        self.assertTrue(all(task['tool_calls'] > 0 for task in result['tasks']))
        self.assertTrue(result['validation']['passed'])
        self.assertEqual(len(result['structured_report']['recommendations']), 5)
        self.assertAlmostEqual(result['evidence']['facts']['customer.cohort.90d']['values']['cumulative_repeat_rate'], 3/101)
        self.assertNotIn('DO_NOT_USE_PREWRITTEN_REPORT', result['report'])
        self.assertNotIn('review_comment_message', json.dumps(result))
        self.assertEqual(result['evidence']['scope']['window_end'], '2018-07-31')
        for entry in result['structured_report']['findings']+result['structured_report']['recommendations']:
            self.assertTrue(set(entry['evidence_refs']) <= set(result['evidence']['facts']))
        target = save_run(result, self.root/'runs')
        self.assertEqual(json.loads((target/'run.json').read_text())['llm_calls'], 0)

    def test_role_permissions_and_out_of_order_reads_are_enforced(self):
        tools = AnalysisTools(self.root)
        with self.assertRaises(PermissionError):
            tools.bind('customer', 'customer').call('anomalies', dimension='category')
        self.assertEqual(tools.trace[-1]['status'], 'failed')
        with self.assertRaises(ValueError):
            tools.bind('sales', 'sales').call('forecast')
        tools.bind('data', 'data').call('validate_sources')
        with self.assertRaises(ValueError):
            tools.bind('strategy', 'strategy').call('upstream')
        with self.assertRaises(PermissionError):
            tools.bind('customer', 'sales')
        with self.assertRaises(TypeError):
            tools.bind('customer', 'customer').call('cohorts', path='../../arbitrary')

    def test_stale_source_stops_pipeline_and_publishes_no_recommendations(self):
        (self.root/'orders_prepared.csv').write_text('changed')
        result = run_analysis_workflow(self.root)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['failed_task'], 'data')
        self.assertFalse(result['structured_report'])
        self.assertIn('原始分析来源已变化', result['error'])
        self.assertFalse(any(event['role'] == 'sales' for event in result['tool_trace']))

    def test_table_hash_tamper_is_rejected(self):
        path = self.root/'supplement/cohort_retention.csv'
        path.write_text(path.read_text().replace('100', '999'))
        result = run_analysis_workflow(self.root)
        self.assertEqual(result['status'], 'failed')
        self.assertIn('补强表校验失败', result['error'])

    def test_semantically_invalid_rate_rejected_even_with_matching_hash(self):
        self.rewrite('cohort_retention', lambda f: f.loc.__setitem__((0, 'cumulative_repeat_rate'), .5))
        result = run_analysis_workflow(self.root)
        self.assertEqual(result['status'], 'failed')
        self.assertIn('队列观察窗口或复购分母不一致', result['error'])

    def test_long_horizon_intervals_are_rejected(self):
        self.rewrite('forecast_intervals', lambda f: f.loc.__setitem__((8, 'upper_brl'), 500))
        result = run_analysis_workflow(self.root)
        self.assertEqual(result['status'], 'failed')
        self.assertIn('未经回测支持', result['error'])

    def test_recommendations_change_when_no_decline_candidates(self):
        self.rewrite('segmented_anomalies', lambda f: f.__setitem__('decline_alert', False))
        result = run_analysis_workflow(self.root)
        self.assertEqual(result['status'], 'completed', result.get('error'))
        actions = result['structured_report']['recommendations']
        self.assertEqual(len(actions), 3)
        self.assertFalse(any('sales.anomalies.' in ref for item in actions for ref in item['evidence_refs']))

    def test_invalid_reference_blocks_final_publication(self):
        def invalid_strategy(tools, task):
            tools.call('upstream')
            return {'findings': [{'text': '伪造证据', 'evidence_refs': ['unknown.fact']}], 'recommendations': []}
        with patch.dict(POLICIES, {'strategy': invalid_strategy}):
            result = run_analysis_workflow(self.root)
        self.assertEqual(result['status'], 'failed')
        self.assertFalse(result['structured_report'])

    def test_missing_manifest_returns_a_saveable_failure(self):
        (self.root/'supplement/evidence.json').unlink()
        result = run_analysis_workflow(self.root)
        self.assertEqual(result['status'], 'failed')
        target = save_run(result, self.root/'runs')
        self.assertTrue((target/'run.json').exists())

    def test_supervisor_rejects_recommendation_without_validation_plan(self):
        original = POLICIES['strategy']
        def incomplete_strategy(tools, task):
            result = original(tools, task)
            result['recommendations'][0]['validation_plan'] = ''
            return result
        with patch.dict(POLICIES, {'strategy': incomplete_strategy}):
            result = run_analysis_workflow(self.root)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['failed_task'], 'review')
        self.assertIn('验证计划', result['error'])
        self.assertFalse(result['structured_report'])

    def test_cli_rejects_filtered_snapshot_and_model_mode(self):
        import io
        import sys
        from contextlib import redirect_stderr
        from agent_system.cli import main
        for extra in (['--state', 'SP'], ['--month', '2018-06'], ['--mode', 'crew']):
            with patch.object(sys, 'argv', ['cli', '--workflow', 'analysis', *extra]):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                    main()
                self.assertEqual(exc.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
