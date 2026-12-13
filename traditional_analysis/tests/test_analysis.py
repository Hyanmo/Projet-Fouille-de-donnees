"""Regression checks for fan-out, calendar dates, and temporal leakage."""
import unittest
import numpy as np
import pandas as pd
from olist_analysis.data import prepare
from olist_analysis.analysis import customer_analysis, forecast_sales, compare_periods, satisfaction_analysis, monthly_series


def fixture():
    orders = pd.DataFrame({
        'order_id': ['a', 'b'], 'customer_id': ['c1', 'c2'], 'order_status': ['delivered']*2,
        'order_purchase_timestamp': pd.to_datetime(['2018-01-01', '2018-02-01']),
        'order_delivered_customer_date': pd.to_datetime(['2018-01-03 18:00', '2018-02-05 00:00']),
        'order_estimated_delivery_date': pd.to_datetime(['2018-01-03', '2018-02-04'])})
    return {
        'orders': orders,
        'customers': pd.DataFrame({'customer_id': ['c1', 'c2'], 'customer_unique_id': ['same', 'same'], 'customer_state': ['SP', 'RJ']}),
        'items': pd.DataFrame({'order_id': ['a', 'a', 'b'], 'order_item_id': [1, 2, 1],
                              'product_id': ['p1', 'p1', 'p2'], 'seller_id': ['s']*3,
                              'price': [10., 20., 50.], 'freight_value': [1., 2., 5.]}),
        'products': pd.DataFrame({'product_id': ['p1', 'p2'], 'product_category_name': ['x', 'y']}),
        'translations': pd.DataFrame({'product_category_name': ['x', 'y'], 'product_category_name_english': ['X', 'Y']}),
        'sellers': pd.DataFrame({'seller_id': ['s'], 'seller_state': ['SP']}),
        'payments': pd.DataFrame({'order_id': ['a', 'a', 'b'], 'payment_value': [11., 22., 55.], 'payment_type': ['card']*3}),
        'reviews': pd.DataFrame({'order_id': ['a', 'a', 'b'], 'review_score': [1, 5, 2],
                                'review_comment_message': ['old', 'new', 'bad'],
                                'review_answer_timestamp': pd.to_datetime(['2018-01-04', '2018-01-05', '2018-02-06'])})}


class AnalysisTests(unittest.TestCase):
    def test_many_to_many_does_not_inflate_sales(self):
        orders, items, _ = prepare(fixture())
        self.assertEqual(len(orders), 2)
        self.assertEqual(len(items), 3)
        self.assertEqual(orders['merchandise_value'].sum(), 80.)
        self.assertEqual(orders['payment_value'].sum(), 88.)
        self.assertEqual(orders.loc[orders.order_id.eq('a'), 'review_score'].iloc[0], 5)

    def test_delivery_calendar_and_category_grain(self):
        orders, items, _ = prepare(fixture())
        self.assertFalse(orders.loc[orders.order_id.eq('a'), 'is_late'].iloc[0])
        self.assertTrue(orders.loc[orders.order_id.eq('b'), 'is_late'].iloc[0])
        result = satisfaction_analysis(orders, items)['category_satisfaction']
        self.assertEqual(result.loc[result.category.eq('X'), 'reviewed_orders'].iloc[0], 1)

    def test_rfm_uses_unique_customer_and_dataset_date(self):
        orders, _, _ = prepare(fixture())
        rfm, summary = customer_analysis(orders)
        self.assertEqual(len(rfm), 1)
        self.assertEqual(rfm.frequency.iloc[0], 2)
        self.assertEqual(rfm.monetary_brl.iloc[0], 80.)
        self.assertEqual(rfm.recency_days.iloc[0], 1)
        self.assertEqual(summary.repeat_customer_rate.iloc[0], 1.)

    def test_partial_missing_price_excludes_entire_order(self):
        t = fixture()
        t['items'].loc[0, 'price'] = np.nan
        orders, _, _ = prepare(t)
        self.assertFalse(orders.loc[orders.order_id.eq('a'), 'valid_sales'].iloc[0])

    def test_period_comparison_keeps_new_and_disappearing_categories(self):
        orders, items, _ = prepare(fixture())
        result = compare_periods(orders, '2018-01-01', '2018-01-31',
                                 '2018-02-01', '2018-02-28', items=items)
        self.assertEqual(set(result.category), {'X', 'Y'})
        self.assertEqual(result.sales_change_brl.sum(), 20.)
        self.assertTrue(result.loc[result.category.eq('Y'), 'sales_change_pct'].isna().all())

    def test_empty_tail_months_not_treated_as_sales_collapse(self):
        orders, _, _ = prepare(fixture())
        extra = orders.iloc[[0]].copy()
        extra['order_id'] = 'cancelled_tail'
        extra['purchase_date'] = pd.Timestamp('2018-05-01')
        extra['valid_sales'] = False
        monthly = monthly_series(pd.concat([orders, extra], ignore_index=True))
        self.assertTrue(monthly.loc[monthly['month'] >= pd.Period('2018-02'), 'model_excluded'].all())

    def test_forecast_does_not_use_test_target(self):
        monthly = pd.DataFrame({'month': pd.period_range('2017-01', periods=15, freq='M'),
                                'sales_brl': np.arange(15)*10.+100., 'boundary_month': [True]+[False]*13+[True]})
        first, _, _ = forecast_sales(monthly)
        changed = monthly.copy()
        changed.loc[11, 'sales_brl'] = 999999.
        second, _, _ = forecast_sales(changed)
        np.testing.assert_array_equal(first.predicted_brl.iloc[:3], second.predicted_brl.iloc[:3])
        self.assertTrue((first.actual_brl.iloc[:3] != second.actual_brl.iloc[:3]).all())


if __name__ == '__main__':
    unittest.main()
