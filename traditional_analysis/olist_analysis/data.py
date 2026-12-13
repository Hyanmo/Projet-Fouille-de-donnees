"""Load Olist and construct checked order and item grains."""
from pathlib import Path
import pandas as pd

FILES = {
    'orders': 'olist_orders_dataset.csv',
    'items': 'olist_order_items_dataset.csv',
    'customers': 'olist_customers_dataset.csv',
    'products': 'olist_products_dataset.csv',
    'sellers': 'olist_sellers_dataset.csv',
    'payments': 'olist_order_payments_dataset.csv',
    'reviews': 'olist_order_reviews_dataset.csv',
    'translations': 'product_category_name_translation.csv',
}
REQUIRED = {
    'orders': ['order_id', 'customer_id', 'order_status', 'order_purchase_timestamp',
               'order_delivered_customer_date', 'order_estimated_delivery_date'],
    'items': ['order_id', 'order_item_id', 'product_id', 'seller_id', 'price', 'freight_value'],
    'customers': ['customer_id', 'customer_unique_id', 'customer_state'],
    'products': ['product_id', 'product_category_name'],
    'sellers': ['seller_id', 'seller_state'],
    'payments': ['order_id', 'payment_value', 'payment_type'],
    'reviews': ['order_id', 'review_score', 'review_comment_message'],
    'translations': ['product_category_name', 'product_category_name_english'],
}
KEYS = {'orders': ['order_id'], 'items': ['order_id', 'order_item_id'],
        'customers': ['customer_id'], 'products': ['product_id'],
        'sellers': ['seller_id'], 'translations': ['product_category_name']}


def load_tables(raw_dir):
    raw_dir = Path(raw_dir)
    missing = [v for v in FILES.values() if not (raw_dir / v).exists()]
    if missing:
        raise FileNotFoundError('缺少 Olist CSV，请放到 ' + str(raw_dir.resolve())
                                + '\n' + '\n'.join(missing))
    tables, quality = {}, []
    for name, filename in FILES.items():
        frame = pd.read_csv(raw_dir / filename, dtype={'customer_zip_code_prefix': 'string', 'seller_zip_code_prefix': 'string'})
        absent = set(REQUIRED[name]) - set(frame.columns)
        if absent:
            raise ValueError(f'{filename} 缺少字段: {sorted(absent)}')
        quality.append({'table': name, 'check': 'rows_raw', 'value': len(frame)})
        quality.append({'table': name, 'check': 'exact_duplicate_rows',
                        'value': int(frame.duplicated().sum())})
        # Exact duplicate rows can safely be collapsed. Conflicting keys cannot.
        frame = frame.drop_duplicates().copy()
        for col in frame:
            n = int(frame[col].isna().sum())
            if n:
                quality.append({'table': name, 'check': f'missing:{col}', 'value': n})
            if col.endswith('_timestamp') or col.endswith('_date') or col == 'order_approved_at':
                original = frame[col]
                frame[col] = pd.to_datetime(original, errors='coerce', format='mixed')
                quality.append({'table': name, 'check': f'invalid_date:{col}',
                                'value': int((original.notna() & frame[col].isna()).sum())})
        for col in ['price', 'freight_value', 'payment_value', 'review_score']:
            if col in frame:
                original = frame[col]
                frame[col] = pd.to_numeric(original, errors='coerce')
                quality.append({'table': name, 'check': f'invalid_number:{col}',
                                'value': int((original.notna() & frame[col].isna()).sum())})
                if col != 'review_score':
                    quality.append({'table': name, 'check': f'negative:{col}',
                                    'value': int(frame[col].lt(0).sum())})
        if name in KEYS:
            keys = KEYS[name]
            if frame[keys].isna().any().any() or frame.duplicated(keys).any():
                raise ValueError(f'{filename}: 主键为空或有冲突重复 {keys}，请检查原始数据。')
        tables[name] = frame
    return tables, pd.DataFrame(quality)


def prepare(tables):
    """Never join raw payments/reviews to items: both can multiply rows."""
    t = tables
    orders = t['orders'].merge(t['customers'], on='customer_id', how='left',
                                validate='many_to_one', indicator='_customer_match')
    items = t['items'].copy()
    totals = items.groupby('order_id').agg(
        item_count=('order_item_id', 'size'),
        item_rows_with_price=('price', 'count'),
        item_rows_with_freight=('freight_value', 'count'),
        merchandise_value=('price', 'sum'),
        freight_value=('freight_value', 'sum'),
        min_item_price=('price', 'min'), min_item_freight=('freight_value', 'min'))
    payments = t['payments'].groupby('order_id').agg(
        payment_value=('payment_value', 'sum'),
        payment_non_null=('payment_value', 'count'),
        payment_rows=('payment_value', 'size'))
    totals.loc[totals['item_rows_with_price'].eq(0), 'merchandise_value'] = float('nan')
    totals.loc[totals['item_rows_with_freight'].eq(0), 'freight_value'] = float('nan')
    payments.loc[payments['payment_non_null'].eq(0), 'payment_value'] = float('nan')
    reviews = t['reviews'].copy()
    reviews.loc[~reviews['review_score'].between(1, 5), 'review_score'] = float('nan')
    # One order may have several reviews. Use the latest recorded review;
    # original row order breaks timestamp ties deterministically.
    sort_cols = [c for c in ['review_answer_timestamp', 'review_creation_date'] if c in reviews]
    if sort_cols:
        reviews = reviews.sort_values(sort_cols, kind='stable', na_position='first')
    reviews = reviews.drop_duplicates('order_id', keep='last')
    review_cols = ['order_id', 'review_score', 'review_comment_message']
    review_cols += [c for c in ['review_answer_timestamp', 'review_creation_date'] if c in reviews]
    orders = orders.merge(totals, on='order_id', how='left', validate='one_to_one')
    orders = orders.merge(payments, on='order_id', how='left', validate='one_to_one')
    orders = orders.merge(reviews[review_cols], on='order_id', how='left', validate='one_to_one')
    orders['purchase_date'] = orders['order_purchase_timestamp'].dt.normalize()
    orders['purchase_month'] = orders['purchase_date'].dt.to_period('M').astype('string')
    orders['delivery_days'] = (orders['order_delivered_customer_date']
                               - orders['order_purchase_timestamp']).dt.total_seconds() / 86400
    # Estimated delivery is a calendar date: delivery on that date is on time.
    orders['delay_days'] = (orders['order_delivered_customer_date'].dt.normalize()
                            - orders['order_estimated_delivery_date'].dt.normalize()).dt.days
    orders['is_late'] = orders['delay_days'].gt(0).where(orders['delay_days'].notna()).astype('boolean')
    orders['valid_sales'] = (
        orders['order_status'].eq('delivered') & orders['purchase_date'].notna()
        & orders['item_count'].gt(0)
        & orders['item_rows_with_price'].eq(orders['item_count'])
        & orders['item_rows_with_freight'].eq(orders['item_count'])
        & orders['min_item_price'].ge(0) & orders['min_item_freight'].ge(0))
    orders['valid_delivery'] = (orders['order_status'].eq('delivered')
                                & orders['delivery_days'].ge(0) & orders['delay_days'].notna())
    products = t['products'].merge(t['translations'], on='product_category_name',
                                    how='left', validate='many_to_one')
    products['category'] = products['product_category_name_english'].fillna(
        products['product_category_name']).fillna('unknown')
    items = items.merge(products[['product_id', 'category']], on='product_id',
                         how='left', validate='many_to_one', indicator='_product_match')
    items = items.merge(t['sellers'][['seller_id', 'seller_state']], on='seller_id',
                         how='left', validate='many_to_one', indicator='_seller_match')
    order_cols = ['order_id', 'purchase_date', 'purchase_month', 'customer_unique_id',
                  'customer_state', 'valid_sales', 'valid_delivery', 'review_score', 'is_late']
    items = items.merge(orders[order_cols], on='order_id', how='left',
                         validate='many_to_one', indicator='_order_match')
    items['category'] = items['category'].fillna('unknown')
    checks = []
    for name, table in [('orders', orders), ('items', items)]:
        for col in [c for c in table if c.endswith('_match')]:
            checks.append({'table': name, 'check': f'unmatched:{col}',
                           'value': int(table[col].eq('left_only').sum())})
    for name in ['items', 'payments', 'reviews']:
        checks.append({'table': name, 'check': 'orphan_order_rows',
                       'value': int((~t[name]['order_id'].isin(t['orders']['order_id'])).sum())})
    checks.extend([
        {'table': 'orders', 'check': 'excluded_from_sales', 'value': int((~orders['valid_sales']).sum())},
        {'table': 'orders', 'check': 'negative_delivery_days', 'value': int(orders['delivery_days'].lt(0).sum())},
        {'table': 'orders', 'check': 'multiple_review_rows_removed',
         'value': len(t['reviews']) - len(reviews)},
        {'table': 'reviews', 'check': 'invalid_review_score',
         'value': int((~t['reviews']['review_score'].between(1, 5) & t['reviews']['review_score'].notna()).sum())},
    ])
    return orders, items, pd.DataFrame(checks)

# Original spellings such as "lenght" are retained to match the supplied CSVs.
DESCRIPTIONS = {
    'order_id': '订单唯一标识',
    'customer_id': '订单关联的客户记录标识；不能直接用于跨订单复购识别',
    'customer_unique_id': '用于跨订单识别同一客户的标识',
    'order_status': '订单状态，如 delivered、canceled、unavailable',
    'order_purchase_timestamp': '下单时间',
    'order_approved_at': '支付获批时间',
    'order_delivered_carrier_date': '交付承运商时间',
    'order_delivered_customer_date': '实际送达客户时间',
    'order_estimated_delivery_date': '预计送达日期',
    'order_item_id': '订单内商品行序号；与order_id组成商品行键',
    'product_id': '产品标识', 'seller_id': '卖家标识',
    'shipping_limit_date': '卖家将商品交付承运商的截止时间',
    'price': '商品行价格，BRL，不含运费', 'freight_value': '商品行运费，BRL',
    'customer_zip_code_prefix': '客户邮编前5位，保留前导零',
    'customer_city': '客户城市', 'customer_state': '客户所在州代码',
    'seller_zip_code_prefix': '卖家邮编前5位，保留前导零',
    'seller_city': '卖家城市', 'seller_state': '卖家所在州代码',
    'product_category_name': '葡萄牙语产品类别名称',
    'product_category_name_english': '英语产品类别名称',
    'product_name_lenght': '产品名称字符数（保留原字段拼写）',
    'product_description_lenght': '产品描述字符数（保留原字段拼写）',
    'product_photos_qty': '产品展示图片数量', 'product_weight_g': '产品重量，克',
    'product_length_cm': '产品长度，厘米', 'product_height_cm': '产品高度，厘米',
    'product_width_cm': '产品宽度，厘米',
    'payment_sequential': '订单中的支付记录序号', 'payment_type': '支付方式',
    'payment_installments': '分期付款期数', 'payment_value': '支付记录金额，BRL',
    'review_id': '评价标识；不假设每个订单仅有一条评价',
    'review_score': '客户评分，1至5分', 'review_comment_title': '评价标题文本',
    'review_comment_message': '评价正文文本',
    'review_creation_date': '评价调查创建日期', 'review_answer_timestamp': '客户提交评价时间',
}
