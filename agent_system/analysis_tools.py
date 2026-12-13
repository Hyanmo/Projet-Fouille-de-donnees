"""Allowlisted, role-scoped tools over a verified immutable analysis snapshot."""
from io import BytesIO
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd

from .diagnosis import table_records
from .roles import ROLES

TABLES = {
    'cohort_retention', 'segmented_anomalies', 'satisfaction_uncertainty',
    'forecast_horizon_metrics', 'forecast_interval_test', 'forecast_interval_coverage',
    'forecast_intervals', 'forecast_calendar_coverage', 'forecast_period_metrics',
}
SOURCES = {'orders_prepared.csv', 'items_prepared.csv', 'ml_forecast_backtest.csv',
           'ml_forecast.csv', 'daily_sales.csv', 'ml_forecast_config.csv',
           'retrain_v2/test_predictions.csv', 'neutral_review/review_samples.csv'}
PERMISSIONS = {
    'supervisor': {'scope', 'upstream', 'audit'},
    'data': {'scope', 'validate_sources', 'calendar'},
    'sales': {'scope', 'anomalies', 'forecast', 'intervals'},
    'customer': {'scope', 'cohorts'},
    'satisfaction': {'scope', 'satisfaction'},
    'strategy': {'scope', 'upstream'},
}
DEPENDENCIES = {
    'plan': [], 'data': ['plan'], 'sales': ['data'], 'customer': ['data', 'sales'],
    'satisfaction': ['data', 'sales'], 'strategy': ['sales', 'customer', 'satisfaction'],
    'review': ['plan', 'data', 'sales', 'customer', 'satisfaction', 'strategy'],
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


class AnalysisTools:
    """No arbitrary paths, code, SQL, write actions, model clients, or report input."""
    def __init__(self, outputs, dependencies=None, profiles=None):
        self.root = Path(outputs)
        self.trace, self.facts, self.completed = [], {}, {}
        self.tables, self.sources = {}, []
        self.validated = False
        self.dependencies = DEPENDENCIES if dependencies is None else dependencies
        self.profiles = profiles or {}
        data = (self.root/'supplement/evidence.json').read_bytes()
        self.manifest = json.loads(data)
        if not isinstance(self.manifest, dict):
            raise ValueError('补强证据清单必须为JSON对象')
        self.manifest_hash = digest(data)

    def bind(self, role, task_id):
        if role not in ROLES or task_id not in self.dependencies:
            raise ValueError('未知角色或任务')
        expected = 'supervisor' if task_id in ('plan', 'review') else task_id
        if role != expected:
            raise PermissionError('角色与任务不匹配')
        return RoleTools(self, role, task_id)

    def fact(self, name, table_names, values, definition):
        item = {'values': values, 'definition': definition,
                'scope': self.scope(),
                'sources': [source for source in self.sources
                            if source['file'].removesuffix('.csv') in table_names]}
        # Round-trip normalizes numpy values and NaN before exposing to workers.
        item = json.loads(pd.Series([item]).to_json(orient='values'))[0]
        self.facts[name] = item
        return {'fact_id': name, **item}

    def scope(self):
        m = self.manifest
        return {key: m.get(key) for key in ['window_start', 'window_end', 'cohort_history_start',
                                       'scope', 'currency', 'selected_forecast_model']}

    def validate_sources(self):
        m = self.manifest
        if m.get('schema_version') != 1:
            raise ValueError('不支持的补强证据版本')
        if any(value is None for value in self.scope().values()):
            raise ValueError('证据清单缺少窗口或统计口径')
        if set(m['source_sha256']) != SOURCES:
            raise ValueError('来源清单与允许的传统分析来源不一致')
        entries = m['tables']
        if len(entries) != len(TABLES) or {e['file'] for e in entries} != {f'{name}.csv' for name in TABLES}:
            raise ValueError('补强结果必须包含九张允许的分析表，不得重复或使用任意路径')
        for filename, expected in m['source_sha256'].items():
            if digest((self.root/filename).read_bytes()) != expected:
                raise ValueError(f'原始分析来源已变化，请重跑run_supplement.py：{filename}')
        tables, sources = {}, []
        for entry in entries:
            raw = (self.root/'supplement'/entry['file']).read_bytes()
            if digest(raw) != entry['sha256']:
                raise ValueError(f'补强表校验失败，请重跑run_supplement.py：{entry["file"]}')
            frame = pd.read_csv(BytesIO(raw))
            if len(frame) != entry['rows']:
                raise ValueError(f'结果行数不一致：{entry["file"]}')
            tables[entry['file'][:-4]] = frame
            sources.append({key: entry[key] for key in ['file', 'sha256', 'rows', 'grain', 'denominator', 'limitations']})
        if digest((self.root/'supplement/evidence.json').read_bytes()) != self.manifest_hash:
            raise ValueError('读取期间证据清单变化，请重试')
        self.tables, self.sources = tables, sources
        self._validate_statistics()
        self.validated = True
        return self.fact('data.integrity', TABLES, {
            'verified_tables': len(tables), 'verified_source_files': len(SOURCES),
            'manifest_sha256': self.manifest_hash, 'passed': True,
        }, '逐项核对输入/输出SHA-256、行数、窗口、队列分母、金额守恒及区间覆盖；后续只读此内存快照。')

    def _validate_statistics(self):
        t, m = self.tables, self.manifest
        config = pd.read_csv(self.root/'ml_forecast_config.csv').iloc[0]
        if (str(config.training_start)[:10] != m['window_start']
                or str(config.training_end)[:10] != m['window_end']
                or config.selected_model != m['selected_forecast_model']):
            raise ValueError('预测配置与证据窗口或选定模型不一致')
        cohort = t['cohort_retention']
        full = cohort.loc[cohort.fully_observed.eq(True)]
        if ((cohort.repeat_customers > cohort.eligible_customers).any()
                or (cohort.eligible_customers > cohort.customers).any()
                or (cohort[['customers', 'eligible_customers', 'repeat_customers']] < 0).any().any()
                or not cohort.loc[~cohort.fully_observed.eq(True), 'cumulative_repeat_rate'].isna().all()
                or not np.allclose(full.cumulative_repeat_rate, full.repeat_customers/full.eligible_customers)):
            raise ValueError('队列观察窗口或复购分母不一致')
        anomalies = t['segmented_anomalies']
        state = anomalies.loc[anomalies.dimension.eq('customer_state')].groupby('month').sales_brl.sum()
        category = anomalies.loc[anomalies.dimension.eq('category')].groupby('month').sales_brl.sum()
        if not state.index.equals(category.index) or not np.allclose(state, category):
            raise ValueError('州/品类销售金额不守恒')
        decomposed = anomalies.loc[anomalies.decomposition_status.eq('available')]
        if not np.allclose(decomposed.order_count_effect_brl+decomposed.order_value_effect_brl,
                           decomposed.sales_change_brl, atol=.01):
            raise ValueError('异常金额分解不守恒')
        sat = t['satisfaction_uncertainty']
        for num, den, rate in [('low_review_orders', 'reviewed_orders', 'low_review_rate'),
                               ('late_orders', 'valid_delivery_orders', 'late_rate')]:
            if not np.allclose(sat[rate], sat[num]/sat[den].replace(0, np.nan), equal_nan=True):
                raise ValueError('满意度指标分母不一致')
        test = t['forecast_interval_test']
        actual_covered = test.actual_brl.between(test.lower_brl, test.upper_brl)
        if (not test.model.eq(m['selected_forecast_model']).all()
                or not (pd.to_datetime(test.calibration_end) < pd.to_datetime(test.date)).all()
                or not np.array_equal(test.covered.astype(bool), actual_covered)):
            raise ValueError('预测模型、校准时间或测试覆盖率不一致')
        future = t['forecast_intervals']
        supported = future.horizon_day.between(1, 7)
        if not future.loc[~supported, ['lower_brl', 'upper_brl']].isna().all().all():
            raise ValueError('未经回测支持的跨度不应包含区间')
        calendar = t['forecast_calendar_coverage']
        expected_months = pd.period_range(m['window_start'], m['window_end'], freq='M').astype(str)
        if (list(calendar.month) != list(expected_months)
                or not np.allclose(calendar.sales_per_calendar_day_brl*calendar.calendar_days, calendar.sales_brl)):
            raise ValueError('日/月销售额口径不一致')

    def calendar(self):
        frame = self.tables['forecast_calendar_coverage']
        return self.fact('data.calendar', ['forecast_calendar_coverage'], {
            'months': len(frame), 'calendar_days': int(frame.calendar_days.sum()),
            'zero_sales_days': int(frame.zero_sales_days.sum()),
            'days_without_any_order': int(frame.days_without_any_order.sum()),
            'sentiment_audit_status': self.manifest['sentiment_audit']['status'],
        }, '完整日历网格；无订单日不能区分业务无销售与采集缺失；情感独立人工金标准仍未建立。')

    def cohorts(self, horizon_days=90, min_customers=30):
        if horizon_days not in (30, 60, 90) or min_customers != 30:
            raise ValueError('只支持30/60/90天随访与30人展示门槛')
        frame = self.tables['cohort_retention']
        full = frame.loc[frame.horizon_days.eq(horizon_days) & frame.fully_observed.eq(True)]
        n, repeat = int(full.eligible_customers.sum()), int(full.repeat_customers.sum())
        small = full.loc[full.eligible_customers.lt(min_customers)]
        return self.fact(f'customer.cohort.{horizon_days}d', ['cohort_retention'], {
            'horizon_days': horizon_days, 'eligible_customers': n, 'repeat_customers': repeat,
            'cumulative_repeat_rate': repeat/n if n else None,
            'complete_cohorts': len(full), 'small_sample_cohorts': table_records(small),
            'sufficient_cohorts': table_records(full.loc[full.eligible_customers.ge(min_customers)]),
            'source_row_indices': full.index.tolist(),
        }, '只合并整个月完整随访的首购队列；总率包含小样本，趋势仅参考至少30人月份；不是流失概率。')

    def anomalies(self, dimension='category'):
        if dimension not in ('category', 'customer_state'):
            raise ValueError('异常维度只支持category/customer_state')
        frame = self.tables['segmented_anomalies']
        selected = frame.loc[frame.dimension.eq(dimension)]
        declines = selected.loc[selected.decline_alert.eq(True)].sort_values('sales_change_brl')
        return self.fact(f'sales.anomalies.{dimension}', ['segmented_anomalies'], {
            'dimension': dimension, 'group_months': len(selected),
            'sales_scorable_months': int(selected.sales_brl_scorable.eq(True).sum()),
            'decline_candidates': len(declines), 'largest_declines': table_records(declines.head(5)),
            'source_row_indices': declines.head(5).index.tolist(),
        }, '前6月与当月每月至少30单、MAD>0才评分；按下降金额排序取前五；筛查与算术分解不是因果。')

    def forecast(self):
        frame = self.tables['forecast_horizon_metrics']
        model = self.manifest['selected_forecast_model']
        chosen = frame.loc[frame.model.eq(model)]
        test = chosen.loc[chosen.split.eq('test')]
        period = self.tables['forecast_period_metrics']
        return self.fact('sales.forecast.errors', ['forecast_horizon_metrics', 'forecast_period_metrics'], {
            'selected_model': model, 'test_days': int(test.days.sum()),
            'test_wape': float(test.absolute_error_total.sum()/test.actual_total.sum()),
            'by_horizon': table_records(chosen), 'by_period': table_records(period),
        }, '沿用原验证集选定模型；WAPE=测试绝对误差和/实际额和，不按测试结果重新选模；56天不足验证年度季节性。')

    def intervals(self):
        test = self.tables['forecast_interval_test']
        future = self.tables['forecast_intervals']
        coverage = self.tables['forecast_interval_coverage']
        return self.fact('sales.forecast.intervals', ['forecast_interval_test', 'forecast_intervals', 'forecast_interval_coverage'], {
            'test_days': len(test), 'empirical_coverage': float(test.covered.mean()),
            'mean_width_brl': float((test.upper_brl-test.lower_brl).mean()),
            'mean_actual_sales_brl': float(test.actual_brl.mean()),
            'nominal_coverage': float(test.nominal_coverage.iloc[0]),
            'supported_future_days': int(future.interval_status.eq('validation_calibrated').sum()),
            'unsupported_future_days': int(future.interval_status.eq('unsupported_horizon').sum()),
            'coverage_by_horizon': table_records(coverage),
        }, '只用验证集残差校准；1–7天区间有回测跨度支持，8–28天区间为空；覆盖率须结合宽度，无覆盖保证。')

    def satisfaction(self, dimension='overall', min_reviewed=30):
        if dimension not in ('overall', 'customer_state', 'category') or min_reviewed != 30:
            raise ValueError('只支持总体/州/品类分层与30条评分门槛')
        frame = self.tables['satisfaction_uncertainty']
        selected = frame.loc[frame.dimension.eq(dimension)]
        if dimension != 'overall':
            selected = selected.loc[selected.delivery_group.eq('all')]
        ranked = selected.loc[selected.reviewed_orders.ge(min_reviewed)].sort_values('low_review_rate', ascending=False)
        rows = selected if dimension == 'overall' else ranked.head(5)
        return self.fact(f'satisfaction.{dimension}', ['satisfaction_uncertainty'], {
            'dimension': dimension, 'groups': len(selected),
            'small_review_groups': int(selected.small_review_sample.eq(True).sum()),
            'rows': table_records(rows), 'source_row_indices': rows.index.tolist(),
        }, '差评率分母为有评分订单，延误率为有效配送订单；含Wilson95%区间；排名至少30条评分；分层不证明因果。')

    def upstream(self, task_id):
        required = self.dependencies[task_id]
        if any(task not in self.completed for task in required):
            raise ValueError('上游任务未完成，禁止提前读取')
        return json.loads(json.dumps([self.completed[task] for task in required], ensure_ascii=False))

    def audit(self, task_id):
        outputs = self.upstream(task_id)
        for output in outputs:
            for entry in output['findings']+output['recommendations']:
                refs = entry.get('evidence_refs', [])
                if not refs or not set(refs) <= set(self.facts):
                    raise ValueError('输出缺少有效证据引用')
                if any(not self.facts[ref]['sources'] for ref in refs):
                    raise ValueError('引用事实缺少来源')
            for item in output['recommendations']:
                if any(not item.get(key) for key in ('action', 'target_metric', 'hypothesis', 'risk', 'validation_plan')):
                    raise ValueError('建议缺少指标、假设、风险或验证计划')
        return {'passed': True, 'reviewed_tasks': len(outputs),
                'checks': ['上游依赖已完成', '事实引用存在且含来源', '建议含假设/风险/验证计划', '输入统计校验已通过'],
                'limitation': '规则校验不等于语义质量或业务因果已被证明。'}


class RoleTools:
    def __init__(self, broker, role, task_id):
        self.broker, self.role, self.task_id = broker, role, task_id
        self.profile = broker.profiles.get(task_id, {})
        self.horizons = self.profile.get('horizons', (30, 60, 90))

    def enabled(self, tool):
        return tool in self.profile.get('allowed_tools', PERMISSIONS[self.role])

    def call(self, tool, **parameters):
        started = time.perf_counter()
        event = {'sequence': len(self.broker.trace)+1, 'role': self.role, 'task_id': self.task_id,
                 'tool': tool, 'parameters': parameters}
        try:
            if tool not in PERMISSIONS[self.role]:
                raise PermissionError(f'{self.role}无权调用{tool}')
            if not self.enabled(tool):
                raise PermissionError(f'当前任务范围不允许调用{tool}')
            if tool == 'cohorts' and parameters.get('horizon_days', 90) not in self.horizons:
                raise PermissionError('当前任务未分派该随访跨度')
            if tool not in ('scope', 'validate_sources') and not self.broker.validated:
                raise ValueError('数据工程师尚未通过来源和统计校验')
            if tool in ('upstream', 'audit'):
                output = getattr(self.broker, tool)(self.task_id, **parameters)
            else:
                output = getattr(self.broker, tool)(**parameters)
            event.update(status='success', evidence_ref=output.get('fact_id') if isinstance(output, dict) else None)
            return output
        except Exception as exc:
            event.update(status='failed', error=str(exc))
            raise
        finally:
            event['seconds'] = time.perf_counter()-started
            self.broker.trace.append(event)
