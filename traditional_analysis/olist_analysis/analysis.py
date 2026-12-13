"""Reusable deterministic analysis functions. Monetary amounts are BRL."""
import numpy as np
import pandas as pd


def sales_summary(orders):
    s = orders.loc[orders['valid_sales']]
    return pd.DataFrame([{
        'orders': len(s), 'customers': s['customer_unique_id'].nunique(),
        'merchandise_value_brl': s['merchandise_value'].sum(),
        'freight_value_brl': s['freight_value'].sum(),
        'payment_value_brl': s['payment_value'].sum(min_count=1),
        'average_order_value_brl': s['merchandise_value'].mean(),
        'first_purchase': s['purchase_date'].min(), 'last_purchase': s['purchase_date'].max(),
    }])


def grouped_sales(orders, group):
    s = orders.loc[orders['valid_sales']]
    result = s.groupby(group, dropna=False).agg(
        orders=('order_id', 'size'), merchandise_value_brl=('merchandise_value', 'sum'),
        freight_value_brl=('freight_value', 'sum'),
        average_order_value_brl=('merchandise_value', 'mean')).reset_index()
    total = result['merchandise_value_brl'].sum()
    result['sales_share'] = result['merchandise_value_brl'] / total if total else np.nan
    return result


def product_performance(items, group='category'):
    s = items.loc[items['valid_sales'].eq(True)]
    result = s.groupby(group, dropna=False).agg(
        item_count=('order_item_id', 'size'), orders=('order_id', 'nunique'),
        merchandise_value_brl=('price', 'sum'), average_item_price_brl=('price', 'mean')).reset_index()
    return result.sort_values('merchandise_value_brl', ascending=False)


def compare_periods(orders, start_a, end_a, start_b, end_b, group='category', items=None):
    """Inclusive dates; periods may have different durations, reported explicitly."""
    if group not in ['category', 'customer_state']:
        raise ValueError('group must be category or customer_state')
    results = []
    for label, start, end in [('a', start_a, end_a), ('b', start_b, end_b)]:
        start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
        if start > end:
            raise ValueError('时期起始日期不能晚于结束日期')
        frame = items if group == 'category' else orders
        if frame is None:
            raise ValueError('类别比较需要 items 数据')
        selected = frame.loc[frame['valid_sales'].eq(True)
                             & frame['purchase_date'].between(start, end)]
        if group == 'category':
            r = product_performance(selected, group)[[group, 'orders', 'merchandise_value_brl']]
        else:
            r = grouped_sales(selected, group)[[group, 'orders', 'merchandise_value_brl']]
        days = (end - start).days + 1
        r[f'days_{label}'] = days
        r[f'sales_per_day_{label}'] = r['merchandise_value_brl'] / days
        r = r.rename(columns={c: f'{c}_{label}' for c in ['orders', 'merchandise_value_brl']})
        results.append(r)
    result = results[0].merge(results[1], on=group, how='outer')
    for label, start, end in [('a', start_a, end_a), ('b', start_b, end_b)]:
        for col in [f'orders_{label}', f'merchandise_value_brl_{label}', f'sales_per_day_{label}']:
            result[col] = result[col].fillna(0)
        result[f'days_{label}'] = result[f'days_{label}'].fillna(
            (pd.Timestamp(end).normalize() - pd.Timestamp(start).normalize()).days + 1)
    result['sales_change_brl'] = result['merchandise_value_brl_b'] - result['merchandise_value_brl_a']
    result['sales_change_pct'] = result['sales_change_brl'] / result['merchandise_value_brl_a'].replace(0, np.nan)
    return result.sort_values('sales_change_brl')


def customer_analysis(orders):
    s = orders.loc[orders['valid_sales'] & orders['customer_unique_id'].notna()].copy()
    if s.empty:
        return pd.DataFrame(), pd.DataFrame()
    # Snapshot one day after the last observed purchase in ALL orders; no use of today's date.
    snapshot = orders['purchase_date'].max() + pd.Timedelta(days=1)
    rfm = s.groupby('customer_unique_id').agg(
        last_purchase=('purchase_date', 'max'), frequency=('order_id', 'nunique'),
        monetary_brl=('merchandise_value', 'sum'))
    rfm['snapshot_date'] = snapshot
    rfm['recency_days'] = (snapshot - rfm['last_purchase']).dt.days
    # Fixed, explicit rules remain interpretable when most clients buy only once.
    rfm['segment'] = np.select(
        [rfm['frequency'].ge(2) & rfm['recency_days'].le(90),
         rfm['frequency'].eq(1) & rfm['recency_days'].le(90),
         rfm['recency_days'].gt(180)],
        ['repeat_recent', 'one_time_recent', 'inactive_180d'], default='other')
    summary = pd.DataFrame([{'customers': len(rfm),
        'repeat_customers': int(rfm['frequency'].ge(2).sum()),
        'repeat_customer_rate': rfm['frequency'].ge(2).mean(),
        'snapshot_date': snapshot}])
    return rfm.reset_index(), summary


def satisfaction_analysis(orders, items):
    d = orders.loc[orders['valid_delivery']].copy()
    d['delivery_group'] = np.where(d['is_late'].eq(True), 'late', 'on_time')
    delivery = d.groupby('delivery_group').agg(
        orders=('order_id', 'size'), average_delivery_days=('delivery_days', 'mean'),
        median_delivery_days=('delivery_days', 'median'),
        average_delay_days=('delay_days', 'mean'), reviewed_orders=('review_score', 'count'),
        mean_review_score=('review_score', 'mean')).reset_index()
    scores = orders.loc[orders['order_status'].eq('delivered')].groupby('review_score').size().rename('orders').reset_index()
    # Each category-order pair counts once, even if an order has many items in that category.
    pairs = items.loc[items['valid_sales'].eq(True),
                      ['category', 'order_id', 'review_score', 'is_late', 'valid_delivery']].drop_duplicates(['category', 'order_id'])
    pairs['low_review'] = pairs['review_score'].le(2).where(pairs['review_score'].notna())
    pairs['late_for_rate'] = pairs['is_late'].where(pairs['valid_delivery'].eq(True))
    categories = pairs.groupby('category').agg(
        orders=('order_id', 'size'), reviewed_orders=('review_score', 'count'),
        mean_review_score=('review_score', 'mean'), low_review_rate=('low_review', 'mean'),
        valid_delivery_orders=('late_for_rate', 'count'), late_rate=('late_for_rate', 'mean')).reset_index()
    comments = orders.loc[orders['review_comment_message'].fillna('').str.strip().ne(''),
                          ['order_id', 'review_score', 'review_comment_message']].copy()
    # This is comment coverage, not sentiment classification.
    coverage = pd.DataFrame([{'orders': len(orders), 'orders_with_comment': len(comments),
                             'comment_coverage': len(comments) / len(orders) if len(orders) else np.nan}])
    return {'delivery_satisfaction': delivery, 'review_distribution': scores,
            'category_satisfaction': categories, 'comment_coverage': coverage,
            'comments_for_sentiment': comments}


def monthly_series(orders, model_start=None, model_end=None):
    """Exclude first/last calendar months conservatively; delivered sales can be right-censored."""
    dates = orders['purchase_date'].dropna()
    if dates.empty:
        return pd.DataFrame(columns=['month', 'orders', 'sales_brl', 'average_order_value_brl', 'boundary_month'])
    grid = pd.period_range(dates.min().to_period('M'), dates.max().to_period('M'), freq='M')
    s = orders.loc[orders['valid_sales']].copy()
    s['month'] = s['purchase_date'].dt.to_period('M')
    result = s.groupby('month').agg(orders=('order_id', 'size'), sales_brl=('merchandise_value', 'sum')).reindex(grid, fill_value=0)
    result.index.name = 'month'
    result['average_order_value_brl'] = result['sales_brl'] / result['orders'].replace(0, np.nan)
    valid_dates = s['purchase_date'].dropna()
    if valid_dates.empty:
        result['boundary_month'] = True
    else:
        result['boundary_month'] = ((result.index <= valid_dates.min().to_period('M'))
                                    | (result.index >= valid_dates.max().to_period('M')))
    result['model_excluded'] = result['boundary_month']
    if model_start is not None:
        result['model_excluded'] |= result.index < pd.Period(model_start, freq='M')
    if model_end is not None:
        result['model_excluded'] |= result.index > pd.Period(model_end, freq='M')
    return result.reset_index()


def detect_anomalies(monthly, window=6, threshold=3.5):
    """Prior-only rolling median/MAD; no future data used for the baseline."""
    result = monthly.loc[~monthly.get('model_excluded', monthly['boundary_month'])].copy()
    for metric in ['sales_brl', 'orders', 'average_order_value_brl']:
        values = result[metric].astype(float)
        baseline, scores = [], []
        for i, value in enumerate(values):
            history = values.iloc[max(0, i-window):i].dropna()
            med = history.median() if len(history) >= window else np.nan
            mad = (history - med).abs().median() if len(history) >= window else np.nan
            score = ((value-med) / (1.4826*mad)) if pd.notna(mad) and mad > 0 else np.nan
            baseline.append(med)
            scores.append(score)
        result[f'{metric}_baseline'] = baseline
        result[f'{metric}_robust_z'] = scores
        result[f'{metric}_anomaly'] = np.abs(scores) > threshold
    return result


def forecast_sales(monthly, horizon=3, test_months=3):
    """Rolling-origin comparison of simple baselines; not a validated causal model."""
    if horizon < 1 or test_months < 1:
        raise ValueError('horizon and test_months must be positive')
    s = monthly.loc[~monthly.get('model_excluded', monthly['boundary_month'])].reset_index(drop=True)
    if len(s) < 6 + test_months:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    y = s['sales_brl'].to_numpy(dtype=float)
    def predict(history, name, steps):
        if name == 'last_month':
            return np.repeat(history[-1], steps)
        if name == 'mean_last_3':
            return np.repeat(np.mean(history[-3:]), steps)
        slope, intercept = np.polyfit(np.arange(len(history)), history, 1)
        return np.maximum(0, intercept + slope*np.arange(len(history), len(history)+steps))
    rows = []
    for i in range(len(y)-test_months, len(y)):
        for name in ['last_month', 'mean_last_3', 'linear_trend']:
            rows.append({'month': str(s.loc[i, 'month']), 'model': name,
                         'actual_brl': y[i], 'predicted_brl': predict(y[:i], name, 1)[0]})
    backtest = pd.DataFrame(rows)
    backtest['absolute_error_brl'] = (backtest['actual_brl'] - backtest['predicted_brl']).abs()
    backtest['squared_error'] = (backtest['actual_brl'] - backtest['predicted_brl'])**2
    metrics = backtest.groupby('model').agg(mae_brl=('absolute_error_brl', 'mean'),
        mse=('squared_error', 'mean'), total_absolute_error=('absolute_error_brl', 'sum'),
        total_actual=('actual_brl', 'sum')).reset_index()
    metrics['rmse_brl'] = np.sqrt(metrics['mse'])
    metrics['wape'] = metrics['total_absolute_error'] / metrics['total_actual'].replace(0, np.nan)
    metrics = metrics.sort_values('mae_brl')
    # Fixed baseline rather than selecting and evaluating on the same small holdout.
    chosen = 'mean_last_3'
    future = pd.period_range(s['month'].iloc[-1]+1, periods=horizon, freq='M')
    forecast = pd.DataFrame({'month': future.astype(str), 'model': chosen,
                            'predicted_sales_brl': predict(y, chosen, horizon)})
    return backtest, metrics, forecast


def loyalty_associations(orders, followup_days=90):
    """Descriptive repeat-purchase associations with a fixed follow-up window."""
    s = orders.loc[orders['valid_sales'] & orders['customer_unique_id'].notna()].copy()
    if s.empty:
        return pd.DataFrame()
    s = s.sort_values(['order_purchase_timestamp', 'order_id'], kind='stable')
    s['customer_order_number'] = s.groupby('customer_unique_id').cumcount()
    first = s.loc[s['customer_order_number'].eq(0)].copy()
    second = s.loc[s['customer_order_number'].eq(1), ['customer_unique_id', 'purchase_date']].rename(
        columns={'purchase_date': 'second_purchase_date'})
    first = first.merge(second, on='customer_unique_id', how='left', validate='one_to_one')
    observation_end = orders['purchase_date'].max()
    first = first.loc[first['purchase_date'] + pd.Timedelta(days=followup_days) <= observation_end].copy()
    first['repeat_within_window'] = (first['second_purchase_date'] - first['purchase_date']).dt.days.le(followup_days)
    first['first_delivery_group'] = np.select(
        [first['valid_delivery'] & first['is_late'].eq(True).fillna(False),
         first['valid_delivery'] & first['is_late'].eq(False).fillna(False)],
        ['late', 'on_time'], default='unknown')
    first['first_review_group'] = np.select(
        [first['review_score'].le(2), first['review_score'].eq(3), first['review_score'].ge(4)],
        ['negative', 'neutral', 'positive'], default='unreviewed')
    results = []
    for group in ['first_delivery_group', 'first_review_group']:
        result = first.groupby(group).agg(
            eligible_customers=('customer_unique_id', 'size'),
            repeat_customers=('repeat_within_window', 'sum'),
            repeat_rate=('repeat_within_window', 'mean')).reset_index().rename(columns={group: 'group'})
        result.insert(0, 'factor', group)
        result['followup_days'] = followup_days
        result['observation_end'] = observation_end
        results.append(result)
    return pd.concat(results, ignore_index=True)
