#!/usr/bin/env python3
"""Reproduce the traditional-analysis improvements listed by the dashboard."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from olist_analysis.supplement import (cohort_retention, segmented_anomalies,
                                       satisfaction_uncertainty, forecast_diagnostics)


def run(source, destination):
    source, destination = Path(source), Path(destination)
    inputs = ['orders_prepared.csv', 'items_prepared.csv', 'ml_forecast_backtest.csv',
              'ml_forecast.csv', 'daily_sales.csv', 'ml_forecast_config.csv',
              'retrain_v2/test_predictions.csv', 'neutral_review/review_samples.csv']
    hashes = {name: hashlib.sha256((source/name).read_bytes()).hexdigest() for name in inputs}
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
    # Blind retrospective audit, explicitly NOT a new independent test set.
    # Existing human edits are preserved on every rerun.
    sample_path = destination/'sentiment_blind_audit.csv'
    if not sample_path.exists():
        test = pd.read_csv(source/'retrain_v2/test_predictions.csv')
        reviewed = pd.read_csv(source/'neutral_review/review_samples.csv')
        candidates = orders.loc[orders.order_id.isin(test.order_id)
            & ~orders.order_id.isin(reviewed.order_id), ['order_id', 'review_comment_message']].copy()
        candidates['normalized'] = candidates.review_comment_message.str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()
        candidates = candidates.drop_duplicates('normalized').sort_values('order_id')
        sample = candidates.sample(n=min(150, len(candidates)), random_state=42).drop(columns='normalized')
        for column in ['annotator_a_polarity', 'annotator_b_polarity', 'adjudicated_polarity',
                       'intensity', 'mixed_or_uncertain', 'notes']:
            sample[column] = ''
        sample.to_csv(sample_path, index=False, encoding='utf-8-sig')
    audit_manifest = destination/'sentiment_audit_manifest.json'
    if not audit_manifest.exists():
        audit_manifest.write_text(json.dumps(dict(
            seed=42, sampling='按order_id排序后均匀无放回抽样，排除已有人工复核ID',
            source_sha256=hashes, sample_ids=pd.read_csv(sample_path).order_id.tolist(),
            purpose='历史测试集回顾盲审，非独立测试，禁止加入训练'), ensure_ascii=False, indent=2)+'\n')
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
    evidence = dict(schema_version=1, window_start=str(start.date()), window_end=str(end.date()),
        cohort_history_start=str(sales_dates.min().date()), currency='BRL',
        scope='全局离线有效销售；队列识别使用截止日以前全部历史，其他业务表使用配置窗口',
        source_directory=str(source.resolve()), source_sha256=hashes,
        selected_forecast_model=config.selected_model, tables=tables,
        sentiment_audit=dict(file=sample_path.name, status='pending_human_annotation',
            rows=len(pd.read_csv(sample_path)), sha256=hashlib.sha256(sample_path.read_bytes()).hexdigest(),
            limitation='既有弱标签测试集盲审，已被历史评估使用，不是独立金标准；不得加入训练；重跑保留人工填写'))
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
    report = ['# 传统分析补强报告', '',
        f'配置窗口：{start:%Y-%m-%d} 至 {end:%Y-%m-%d}；货币BRL。全部为历史离线结果，不随看板筛选变化。', '',
        '## 队列复购', '',
        f'完整90天队列共有{n:,}名客户，其中{repeats:,}名在首单后90天内复购，累计复购率{repeats/n:.2%}。' if n else '没有完整90天队列。',
        '按首购月提供30/60/90天曲线和Wilson95%区间。不完整队列保留样本数但隐藏比率；这不是每月活跃留存。', '',
        '## 分层异常与变化分解', '',
        f'共{len(anomalies):,}个分组月份，销售额可评分{int(anomalies.sales_brl_scorable.sum()):,}个，下降筛查标记{int(anomalies.decline_alert.sum()):,}个。',
        '基期为严格前6个月，各月和当月至少30单；MAD为0或样本不足不评分。销售变化拆为订单数效应和单均金额效应，两者之和严格等于金额变化；新品类/退出品类因客单价无定义而不分解。品类金额变化可汇总定位商品结构变化，但不能当作因果效应。', '',
        '## 满意度可靠性', '',
        '按总体、州和品类，并按准时/延误/配送未知分层；导出评分分母、配送分母、缺评量、差评和延误率的Wilson95%区间。',
        '以下总体配送分层仅反映关联；评分缺失、地区结构和商品结构可能影响结果：', '',
        '| 配送组 | 订单 | 有评分 | 差评率 | 95%区间 |', '|---|---:|---:|---:|---|']
    for row in satisfaction.loc[satisfaction.dimension.eq('overall')].itertuples():
        report.append(f'| {row.delivery_group} | {row.orders:,} | {row.reviewed_orders:,} | {row.low_review_rate:.2%} | [{row.low_review_ci95_low:.2%}, {row.low_review_ci95_high:.2%}] |')
    report += ['', '## 预测解释', '',
        f'继续使用验证集选定的{config.selected_model}，历史截止日{end:%Y-%m-%d}。名义90%的验证残差区间在{len(interval)}个测试日的经验覆盖率为{interval.covered.mean():.2%}。',
        f'测试区间平均宽度为{(interval.upper_brl-interval.lower_brl).mean():,.2f} BRL；覆盖率高也可能只是区间较宽，须同时查看宽度与逐日上下界。',
        '校准只使用验证数据；同时报告按跨度、月份和星期的误差。验证样本仅28个，选模与校准共用验证集且时序非独立，不能承诺90%覆盖。只为验证过的1–7天提供区间；8–28天无匹配跨度校准，区间留空。56天测试无法验证年度季节性。',
        '日历覆盖表将月销售额、日均、零销售日、无订单日并列；日均包含零销售日，日额相加得到月额。不能由缺订单日期断定零销售或采集缺失。', '',
        '## 情感人工评估：仍待真实标注', '',
        'sentiment_blind_audit.csv提供150条固定种子均匀抽样的历史测试评论，隐藏星级、弱标签及模型预测。两位标注者分别填写，再裁决分歧；未生成任何人工标签或金标准指标。重跑不会覆盖人工填写。',
        '这些评论来自已经反复评估的历史测试集，只能作为回顾盲审，不能声称独立测试。真正独立评估还需采集未参与训练、调参或既有测试的新评论，并按V2规范双人标注，报告一致率、Cohen κ、各类样本量和宏F1；在完成前冻结模型，不继续用该批标签调参。', '',
        '## 证据交接', '',
        'evidence.json记录每张表的问题、窗口、粒度、分母、局限、行数及源文件/输出SHA-256。各CSV保留完整明细；本报告直接来自本次计算。',
        '重新生成基础数据或预测后，需重跑run_supplement.py同步证据；不自动训练任何模型。', '']
    (destination/'report_zh.md').write_text('\n'.join(report))
    return results


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='项目完成度：传统分析质量补强，无需重训')
    parser.add_argument('--source-dir', type=Path, default=root/'outputs')
    parser.add_argument('--output-dir', type=Path, default=root/'outputs'/'supplement')
    args = parser.parse_args()
    run(args.source_dir, args.output_dir)
    print(f'补强完成：{args.output_dir.resolve()}/report_zh.md')
