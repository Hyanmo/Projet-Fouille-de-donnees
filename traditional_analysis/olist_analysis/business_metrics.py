"""Shared deterministic business metrics; no dashboard or agent dependencies."""
from pathlib import Path
import pandas as pd

ORDER_COLUMNS = ['order_id', 'customer_unique_id', 'customer_state', 'order_status',
                 'purchase_date', 'merchandise_value', 'freight_value', 'payment_value',
                 'review_score', 'delivery_days', 'is_late', 'valid_sales', 'valid_delivery']
ITEM_COLUMNS = ['order_id', 'order_item_id', 'product_id', 'seller_id', 'category',
                'price', 'freight_value', 'valid_sales']


def load_dashboard_data(outputs):
    outputs = Path(outputs)
    orders = pd.read_csv(outputs / 'orders_prepared.csv', usecols=ORDER_COLUMNS,
                         parse_dates=['purchase_date'])
    items = pd.read_csv(outputs / 'items_prepared.csv', usecols=ITEM_COLUMNS)
    for col in ['valid_sales', 'valid_delivery', 'is_late']:
        orders[col] = orders[col].astype('boolean')
    items['valid_sales'] = items['valid_sales'].astype('boolean')
    if orders['order_id'].duplicated().any():
        raise ValueError('订单主表存在重复ID，无法保证金额统计正确。')
    if items.duplicated(['order_id', 'order_item_id']).any():
        raise ValueError('商品主表存在重复行键。')
    return orders, items


def select_data(orders, items, start, end, states=(), categories=()):
    """One order per row; category revenue consists only of matching item lines."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start > end:
        raise ValueError('开始日期不能晚于结束日期')
    mask = orders['valid_sales'].fillna(False) & orders['purchase_date'].between(start, end)
    if states:
        mask &= orders['customer_state'].isin(states)
    selected = orders.loc[mask].copy()
    lines = items.loc[items['valid_sales'].fillna(False) & items['order_id'].isin(selected['order_id'])].copy()
    if categories:
        lines = lines.loc[lines['category'].isin(categories)].copy()
        selected = selected.loc[selected['order_id'].isin(lines['order_id'])].copy()
    totals = lines.groupby('order_id')['price'].sum()
    selected['scope_sales'] = selected['order_id'].map(totals)
    return selected, lines


def kpis(orders):
    customers = orders.groupby('customer_unique_id')['order_id'].nunique()
    delivery = orders.loc[orders['valid_delivery'].fillna(False)]
    reviewed = orders['review_score'].dropna()
    return dict(sales=orders['scope_sales'].sum(), orders=len(orders), customers=len(customers),
                aov=orders['scope_sales'].mean(), rating=reviewed.mean(),
                repeat_rate=customers.ge(2).mean(), late_rate=delivery['is_late'].mean(),
                low_rate=reviewed.le(2).mean(), reviewed=len(reviewed), delivery_orders=len(delivery))


def period_bounds(start, end):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start > end:
        raise ValueError('开始日期不能晚于结束日期')
    length = (end - start).days + 1
    return start - pd.Timedelta(days=length), start - pd.Timedelta(days=1)


def sales_trend(orders, start, end, frequency='MS'):
    grid = pd.date_range(pd.Timestamp(start).to_period('M').start_time if frequency == 'MS' else start,
                         end, freq=frequency)
    if orders.empty:
        return pd.DataFrame({'date': grid, 'sales': 0., 'orders': 0, 'aov': float('nan')})
    grouped = orders.set_index('purchase_date').resample(frequency).agg(
        sales=('scope_sales', 'sum'), orders=('order_id', 'size'))
    result = grouped.reindex(grid, fill_value=0).rename_axis('date').reset_index()
    result['aov'] = result['sales'].div(result['orders'].replace(0, float('nan')))
    return result


def rankings(orders, items, dimension):
    if dimension == 'customer_state':
        return orders.groupby(dimension, dropna=False).agg(
            sales=('scope_sales', 'sum'), orders=('order_id', 'nunique')).reset_index().sort_values('sales', ascending=False)
    return items.groupby(dimension, dropna=False).agg(
        sales=('price', 'sum'), orders=('order_id', 'nunique'), items=('order_item_id', 'size')
    ).reset_index().sort_values('sales', ascending=False)


def compare_groups(current, previous, dimension):
    a = current.set_index(dimension)['sales']
    b = previous.set_index(dimension)['sales']
    result = pd.concat([a.rename('本期销售额'), b.rename('上期销售额')], axis=1).fillna(0)
    result['变化额'] = result['本期销售额'] - result['上期销售额']
    result['变化率'] = result['变化额'] / result['上期销售额'].replace(0, float('nan'))
    return result.reset_index().sort_values('变化额')


def customer_segments(orders, snapshot):
    result = orders.groupby('customer_unique_id').agg(
        最近购买=('purchase_date', 'max'), 购买次数=('order_id', 'nunique'), 消费金额=('scope_sales', 'sum'))
    result['距最近购买天数'] = (pd.Timestamp(snapshot) - result['最近购买']).dt.days
    result['分组'] = '其他客户'
    result.loc[result['距最近购买天数'].gt(180), '分组'] = '超过180天未购'
    result.loc[result['距最近购买天数'].le(90) & result['购买次数'].eq(1), '分组'] = '近期单次客户'
    result.loc[result['距最近购买天数'].le(90) & result['购买次数'].ge(2), '分组'] = '近期复购客户'
    return result.reset_index()


def scenario(base_sales, price_pct, volume_pct):
    """Arithmetic scenario with user supplied volume assumption, not causal inference."""
    return base_sales * (1 + price_pct / 100) * (1 + volume_pct / 100)
