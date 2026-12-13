"""Offline quality supplements; no model training, UI, or agent dependencies."""
import math

import numpy as np
import pandas as pd

EVIDENCE_SCHEMA = 2
EVIDENCE_SOURCES = (
    'orders_prepared.csv', 'items_prepared.csv', 'ml_forecast_backtest.csv',
    'ml_forecast.csv', 'daily_sales.csv', 'ml_forecast_config.csv',
    'sentiment_model_comparison.csv',
)


def wilson(successes, total, z=1.959963984540054):
    """95% binomial Wilson interval; an empty denominator has no estimate."""
    if total == 0:
        return np.nan, np.nan
    p = successes / total
    denominator = 1 + z*z/total
    center = (p + z*z/(2*total)) / denominator
    radius = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / denominator
    return max(0., center-radius), min(1., center+radius)


def cohort_retention(orders, observation_end, horizons=(30, 60, 90)):
    """Cumulative second-order rate, not periodic activity retention.

    Use all observed history to identify first purchases. Suppress the entire
    cohort rate unless even a purchase on the last day has full follow-up.
    """
    end = pd.Timestamp(observation_end).normalize()
    s = orders.loc[orders.valid_sales & orders.customer_unique_id.notna()
                   & orders.purchase_date.le(end)].sort_values(
                       ['order_purchase_timestamp', 'order_id'], kind='stable').copy()
    s['number'] = s.groupby('customer_unique_id').cumcount()
    first = s.loc[s.number.eq(0), ['customer_unique_id', 'purchase_date']].copy()
    second = s.loc[s.number.eq(1)].set_index('customer_unique_id')['purchase_date']
    first['second_purchase_date'] = first.customer_unique_id.map(second)
    first['cohort'] = first.purchase_date.dt.to_period('M')
    rows = []
    for cohort, group in first.groupby('cohort'):
        for horizon in horizons:
            eligible = group.purchase_date + pd.Timedelta(days=horizon) <= end
            repeated = (group.second_purchase_date - group.purchase_date).dt.days.between(0, horizon)
            fully_observed = cohort.end_time.normalize() + pd.Timedelta(days=horizon) <= end
            n = int(eligible.sum())
            count = int((eligible & repeated).sum())
            low, high = wilson(count, n) if fully_observed else (np.nan, np.nan)
            rows.append(dict(cohort=str(cohort), horizon_days=horizon, customers=len(group),
                             eligible_customers=n, repeat_customers=count,
                             fully_observed=fully_observed,
                             cumulative_repeat_rate=count/n if fully_observed and n else np.nan,
                             ci95_low=low, ci95_high=high, observation_end=end))
    return pd.DataFrame(rows)


def segmented_anomalies(orders, items, start, end, window=6, min_orders=30, threshold=3.5):
    """Prior-only MAD, complete monthly grid, and exact symmetric N x AOV changes."""
    grid = pd.period_range(start, end, freq='M')
    results = []
    for dimension, frame, amount in [('customer_state', orders, 'merchandise_value'),
                                      ('category', items, 'price')]:
        s = frame.loc[frame.valid_sales & frame.purchase_date.between(
            grid[0].start_time, grid[-1].end_time)].copy()
        s['month'] = s.purchase_date.dt.to_period('M')
        s[dimension] = s[dimension].fillna('unknown')
        for value, group in s.groupby(dimension):
            monthly = group.groupby('month').agg(
                orders=('order_id', 'nunique'), sales_brl=(amount, 'sum')).reindex(grid, fill_value=0)
            monthly['average_order_value_brl'] = monthly.sales_brl / monthly.orders.replace(0, np.nan)
            monthly['previous_orders'] = monthly.orders.shift()
            monthly['previous_sales_brl'] = monthly.sales_brl.shift()
            previous_aov = monthly.average_order_value_brl.shift()
            monthly['sales_change_brl'] = monthly.sales_brl.diff()
            both_active = monthly.orders.gt(0) & monthly.previous_orders.gt(0)
            monthly['order_count_effect_brl'] = ((monthly.orders-monthly.previous_orders)
                * (monthly.average_order_value_brl+previous_aov)/2).where(both_active)
            monthly['order_value_effect_brl'] = ((monthly.average_order_value_brl-previous_aov)
                * (monthly.orders+monthly.previous_orders)/2).where(both_active)
            monthly['decomposition_status'] = np.where(both_active, 'available', 'no_positive_orders_in_both_months')
            history_orders = monthly.orders.shift().rolling(window).min()
            for metric in ['sales_brl', 'orders', 'average_order_value_brl']:
                past = monthly[metric].shift().rolling(window)
                median = past.median()
                mad = past.apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True)
                eligible = monthly.orders.ge(min_orders) & history_orders.ge(min_orders) & mad.gt(0)
                monthly[f'{metric}_baseline'] = median
                monthly[f'{metric}_robust_z'] = ((monthly[metric]-median)/(1.4826*mad)).where(eligible)
                monthly[f'{metric}_scorable'] = eligible
                monthly[f'{metric}_anomaly'] = monthly[f'{metric}_robust_z'].abs().gt(threshold)
            # Descriptive screening only: no multiple-testing significance claim.
            monthly['decline_alert'] = (monthly.sales_brl_robust_z.lt(-threshold)
                                        & monthly.sales_change_brl.lt(0))
            monthly.index.name = 'month'
            monthly = monthly.reset_index()
            monthly.insert(0, 'dimension', dimension)
            monthly.insert(1, 'group', value)
            monthly['month'] = monthly.month.astype(str)
            monthly['min_orders'] = min_orders
            monthly['baseline_months'] = window
            monthly['threshold'] = threshold
            results.append(monthly)
    if not results:
        return pd.DataFrame()
    result = pd.concat(results, ignore_index=True)
    totals = result.groupby(['dimension', 'month']).sales_brl.transform('sum')
    result['sales_share'] = result.sales_brl / totals.replace(0, np.nan)
    result['previous_sales_share'] = result.groupby(['dimension', 'group']).sales_share.shift()
    result['sales_share_change'] = result.sales_share-result.previous_sales_share
    return result


def satisfaction_uncertainty(orders, items, start, end, min_samples=30):
    """Order-level and order-category-level denominators with Wilson intervals."""
    rows = []
    for dimension, frame in [('overall', orders), ('customer_state', orders), ('category', items)]:
        s = frame.loc[frame.valid_sales & frame.purchase_date.between(start, end)].copy()
        if dimension == 'overall':
            s['group'] = 'all'
        else:
            s['group'] = s[dimension].fillna('unknown')
        s = s.drop_duplicates(['group', 'order_id'])
        s['delivery_group'] = np.select(
            [s.valid_delivery & s.is_late.eq(True), s.valid_delivery & s.is_late.eq(False)],
            ['late', 'on_time'], default='unknown')
        # Include pooled group and each delivery stratum; rows must not be added together.
        pooled = s.assign(delivery_group='all')
        for (value, delivery), group in pd.concat([pooled, s]).groupby(['group', 'delivery_group']):
            reviewed = group.review_score.between(1, 5)
            valid_delivery = group.valid_delivery & group.is_late.notna()
            n, d = int(reviewed.sum()), int(valid_delivery.sum())
            low = int((reviewed & group.review_score.le(2)).sum())
            late = int((valid_delivery & group.is_late.eq(True)).sum())
            low_ci, late_ci = wilson(low, n), wilson(late, d)
            rows.append(dict(dimension=dimension, group=value, delivery_group=delivery,
                orders=len(group), reviewed_orders=n, unreviewed_orders=len(group)-n,
                mean_review_score=group.loc[reviewed, 'review_score'].mean(), low_review_orders=low,
                low_review_rate=low/n if n else np.nan, low_review_ci95_low=low_ci[0],
                low_review_ci95_high=low_ci[1], valid_delivery_orders=d, late_orders=late,
                late_rate=late/d if d else np.nan, late_ci95_low=late_ci[0], late_ci95_high=late_ci[1],
                small_review_sample=n < min_samples, small_delivery_sample=d < min_samples))
    return pd.DataFrame(rows)


def forecast_diagnostics(backtest, future, daily, selected_model, alpha=.1):
    """Freeze pooled validation residual interval before examining test outcomes.

    Only horizons observed in validation get intervals. Temporal dependence means
    empirical coverage is diagnostic, without an exchangeability guarantee.
    """
    b = backtest.copy()
    for col in ['origin', 'date', 'training_end']:
        b[col] = pd.to_datetime(b[col])
    b['absolute_error_brl'] = (b.actual_brl-b.predicted_brl).abs()
    metrics = b.groupby(['split', 'model', 'horizon_day']).agg(
        days=('date', 'size'), mae_brl=('absolute_error_brl', 'mean'),
        absolute_error_total=('absolute_error_brl', 'sum'), actual_total=('actual_brl', 'sum')).reset_index()
    metrics['wape'] = metrics.absolute_error_total / metrics.actual_total.replace(0, np.nan)
    validation = b.loc[b.split.eq('validation') & b.model.eq(selected_model)]
    test = b.loc[b.split.eq('test') & b.model.eq(selected_model)].copy()
    if validation.empty or test.empty:
        raise ValueError('选定模型缺验证集或测试集，无法校准区间')
    if validation.date.max() >= test.date.min() or (b.training_end >= b.date).any():
        raise ValueError('回测时间顺序不合法')
    residuals = validation.absolute_error_brl.sort_values().to_numpy()
    rank = math.ceil((len(residuals)+1)*(1-alpha))
    if rank > len(residuals):
        raise ValueError('验证样本不足以估计指定覆盖率的有限区间')
    radius = residuals[rank-1]
    max_horizon = int(validation.horizon_day.max())
    def interval(frame, horizon):
        frame = frame.copy()
        frame['horizon_day'] = horizon
        supported = frame.horizon_day.between(1, max_horizon)
        frame['lower_brl'] = (frame.predicted_brl-radius).clip(lower=0).where(supported)
        frame['upper_brl'] = (frame.predicted_brl+radius).where(supported)
        frame['interval_status'] = np.where(supported, 'validation_calibrated', 'unsupported_horizon')
        frame['nominal_coverage'] = 1-alpha
        frame['calibration_samples'] = len(residuals)
        frame['calibration_end'] = validation.date.max()
        frame['residual_radius_brl'] = radius
        return frame
    test = interval(test, test.horizon_day)
    test['covered'] = test.actual_brl.between(test.lower_brl, test.upper_brl).where(
        test.interval_status.eq('validation_calibrated'))
    coverage = test.groupby('horizon_day').agg(days=('covered', 'count'),
        empirical_coverage=('covered', 'mean')).reset_index()
    coverage['mean_interval_width_brl'] = test.assign(width=test.upper_brl-test.lower_brl).groupby(
        'horizon_day').width.mean().to_numpy()
    period_rows = []
    for dimension, labels in [('month', test.date.dt.to_period('M').astype(str)),
                              ('weekday', test.date.dt.dayofweek.astype(str))]:
        periods = test.assign(period=labels).groupby('period').agg(
            days=('date', 'size'), mae_brl=('absolute_error_brl', 'mean'),
            error_total=('absolute_error_brl', 'sum'), actual_total=('actual_brl', 'sum'),
            empirical_coverage=('covered', 'mean')).reset_index()
        periods['wape'] = periods.error_total / periods.actual_total.replace(0, np.nan)
        periods.insert(0, 'dimension', dimension)
        period_rows.append(periods)
    forecast = future.loc[future.model.eq(selected_model)].copy()
    forecast['date'] = pd.to_datetime(forecast.date)
    cutoff = pd.to_datetime(daily.date).max()
    forecast = interval(forecast, (forecast.date-cutoff).dt.days)
    forecast['historical_cutoff'] = cutoff
    forecast['model'] = selected_model
    daily = daily.copy()
    daily['date'] = pd.to_datetime(daily.date)
    daily['month'] = daily.date.dt.to_period('M').astype(str)
    daily['zero_sales_day'] = daily.sales_brl.eq(0)
    calendar = daily.groupby('month').agg(calendar_days=('date', 'size'),
        zero_sales_days=('zero_sales_day', 'sum'), sales_brl=('sales_brl', 'sum')).reset_index()
    calendar['sales_per_calendar_day_brl'] = calendar.sales_brl / calendar.calendar_days
    return dict(forecast_horizon_metrics=metrics, forecast_interval_test=test,
                forecast_interval_coverage=coverage, forecast_intervals=forecast,
                forecast_calendar_coverage=calendar,
                forecast_period_metrics=pd.concat(period_rows, ignore_index=True))
