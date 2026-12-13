#!/usr/bin/env python3
"""Reproduce the traditional-analysis improvements listed by the dashboard."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from olist_analysis.supplement import (cohort_retention, segmented_anomalies,
                                       satisfaction_uncertainty, forecast_diagnostics,
                                       EVIDENCE_SCHEMA, EVIDENCE_SOURCES)


def run(source, destination):
    source, destination = Path(source), Path(destination)
    hashes = {name: hashlib.sha256((source/name).read_bytes()).hexdigest() for name in EVIDENCE_SOURCES}
    orders = pd.read_csv(source/'orders_prepared.csv', parse_dates=['purchase_date', 'order_purchase_timestamp'])
    items = pd.read_csv(source/'items_prepared.csv', parse_dates=['purchase_date'])
    for frame in [orders, items]:
        for column in ['valid_sales', 'valid_delivery', 'is_late']:
            frame[column] = frame[column].astype('boolean').fillna(False)
    if orders.order_id.duplicated().any():
        raise ValueError('订单表必须每单一行')
    config = pd.read_csv(source/'ml_forecast_config.csv').iloc[0]
    start, end = pd.Timestamp(config.training_start), pd.Timestamp(config.training_end)
    sales_dates = orders.loc[orders.valid_sales, 'purchase_date']
    if (start.day != 1 or end != end.to_period('M').end_time.normalize()
            or start.to_period('M') <= sales_dates.min().to_period('M')
            or end.to_period('M') >= sales_dates.max().to_period('M')):
        raise ValueError('分析窗口必须为首尾销售月份内部的完整月份')
    results = dict(
        cohort_retention=cohort_retention(orders, end),
        segmented_anomalies=segmented_anomalies(orders, items, start, end),
        satisfaction_uncertainty=satisfaction_uncertainty(orders, items, start, end))
    daily = pd.read_csv(source/'daily_sales.csv')
    if pd.to_datetime(daily.date).duplicated().any() or not pd.DatetimeIndex(
            pd.to_datetime(daily.date)).equals(pd.date_range(start, end)):
        raise ValueError('日序列必须覆盖配置窗口的每一天，且无重复或乱序')
    actual = orders.loc[orders.valid_sales].groupby('purchase_date').merchandise_value.sum()
    expected = actual.reindex(pd.to_datetime(daily.date), fill_value=0).to_numpy()
    import numpy as np
    if not np.allclose(expected, daily.sales_brl):
        raise ValueError('日预测与当前订单销售口径不一致，请刷新基础结果')
    results.update(forecast_diagnostics(pd.read_csv(source/'ml_forecast_backtest.csv'),
        pd.read_csv(source/'ml_forecast.csv'), daily, config.selected_model))
    calendar = results['forecast_calendar_coverage']
    observed = orders.loc[orders.purchase_date.between(start, end)].groupby('purchase_month').purchase_date.nunique()
    calendar['days_with_any_order'] = calendar.month.map(observed).fillna(0).astype(int)
    calendar['days_without_any_order'] = calendar.calendar_days-calendar.days_with_any_order
    destination.mkdir(parents=True, exist_ok=True)
    metadata = {
        'cohort_retention': ('首购月份的30/60/90天累计复购率', '客户-首购月-跨度',
            '完整随访队列内的客户数；不完整队列比率留空',
            '首购指数据内首次有效销售；同日第二单也算；不是周期活跃留存或流失概率'),
        'segmented_anomalies': ('州/品类销售变化与下降筛查', '维度-分组-月份',
            '有效销售订单；品类金额仅累加对应商品，品类订单数不可相加',
            '前6月逐月及当月至少30单、MAD>0才评分；未评分不代表正常；多重筛查无显著性保证；金额分解是恒等式，不是因果'),
        'satisfaction_uncertainty': ('配送与差评关联的样本量和区间', '维度-分组-配送层',
            '差评率=1–2星/有1–5星评分订单；延误率=延误/有效配送订单',
            'Wilson95%区间；小于30样本提示；未调整混杂及客户聚类；all与分层行不能相加；不推断因果'),
        'forecast_horizon_metrics': ('误差随1–7天预测跨度变化', '数据划分-模型-跨度',
            'MAE按日；WAPE=绝对误差和/实际销售和', '模型仍按既有验证集选取，不根据测试指标换模型'),
        'forecast_interval_test': ('验证残差区间的测试明细', '测试日-跨度',
            '选定模型、验证集全部28个绝对残差统一校准', '时序依赖和验证选模存在；只是经验区间，没有覆盖率保证'),
        'forecast_interval_coverage': ('测试区间经验覆盖', '预测跨度',
            '落入区间的测试日/有区间的测试日', '各跨度仅8个测试点，解释需谨慎'),
        'forecast_intervals': ('历史截止日之后的预测区间', '预测日',
            '名义90%区间，有限样本向上取序统计量，负下界截为0',
            '仅1–7天有验证支持；8–28天区间留空；日商品销售额BRL，非月总量、利润或现实未来预测'),
        'forecast_calendar_coverage': ('日历覆盖与月日口径核对', '月份',
            '月额=每日商品额之和；日均=月额/日历天数，含零销售日',
            '无订单日期不一定证明业务停业；无法凭数据区分真实零销售与采集缺失'),
        'forecast_period_metrics': ('测试误差的月份和星期差异', '时间维度-分组',
            '选定模型测试日；WAPE=绝对误差和/实际额和，星期0为周一',
            '只有56天测试，月份与星期分组仅作误差诊断，不能验证年度季节性'),
    }
    tables = []
    for name, frame in results.items():
        path = destination/f'{name}.csv'
        frame.to_csv(path, index=False, encoding='utf-8-sig')
        question, grain, denominator, limits = metadata[name]
        tables.append(dict(file=path.name, rows=len(frame), question=question, grain=grain,
                           denominator=denominator, limitations=limits,
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    evidence = dict(schema_version=EVIDENCE_SCHEMA, window_start=str(start.date()), window_end=str(end.date()),
        cohort_history_start=str(sales_dates.min().date()), currency='BRL',
        scope='全局离线有效销售；队列识别使用截止日以前全部历史，其他业务表使用配置窗口',
        source_sha256=hashes,
        selected_forecast_model=config.selected_model, tables=tables,
        sentiment_audit=dict(file='sentiment_model_comparison.csv', status='not_human_validated',
            limitation='情感分类使用评分弱标签和时间留出测试，不是独立人工标注金标准。'))
    cohort = results['cohort_retention']
    eligible = cohort.loc[cohort.horizon_days.eq(90) & cohort.fully_observed]
    n, repeats = int(eligible.eligible_customers.sum()), int(eligible.repeat_customers.sum())
    anomalies = results['segmented_anomalies']
    satisfaction = results['satisfaction_uncertainty']
    interval = results['forecast_interval_test']
    evidence['key_facts'] = dict(complete_90d_customers=n, repeat_90d_customers=repeats,
        cumulative_repeat_rate_90d=repeats/n if n else None,
        sales_scorable_group_months=int(anomalies.sales_brl_scorable.sum()),
        decline_flags=int(anomalies.decline_alert.sum()),
        forecast_test_interval_coverage=float(interval.covered.mean()),
        forecast_mean_interval_width_brl=float((interval.upper_brl-interval.lower_brl).mean()))
    (destination/'evidence.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+'\n')
    return results


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='项目完成度：传统分析质量补强，无需重训')
    parser.add_argument('--source-dir', type=Path, default=root/'outputs')
    parser.add_argument('--output-dir', type=Path, default=root/'outputs'/'supplement')
    args = parser.parse_args()
    run(args.source_dir, args.output_dir)
    print(f'补强完成：{args.output_dir.resolve()}')
