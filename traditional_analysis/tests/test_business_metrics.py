"""Check category grain, time boundaries, denominators, and empty filters."""
import unittest
import pandas as pd
from olist_analysis.business_metrics import select_data, kpis, period_bounds, sales_trend, compare_groups, rankings, scenario


class BusinessMetricsTests(unittest.TestCase):
    def setUp(self):
        self.orders = pd.DataFrame({
            'order_id': ['a', 'b', 'c'], 'customer_unique_id': ['same', 'same', 'other'],
            'customer_state': ['SP', 'SP', 'RJ'],
            'purchase_date': pd.to_datetime(['2018-01-01', '2018-01-02', '2018-01-03']),
            'valid_sales': [True, True, False], 'valid_delivery': [True, False, False],
            'review_score': [5., None, 1.], 'is_late': [False, None, None]})
        self.items = pd.DataFrame({'order_id': ['a', 'a', 'b', 'c'],
            'order_item_id': [1, 2, 1, 1], 'category': ['X', 'Y', 'X', 'X'],
            'price': [10., 90., 20., 1000.], 'valid_sales': [True, True, True, False]})

    def test_category_filters_money_without_order_fanout(self):
        orders, items = select_data(self.orders, self.items, '2018-01-01', '2018-01-03', categories=['X'])
        k = kpis(orders)
        self.assertEqual(k['sales'], 30)
        self.assertEqual(k['orders'], 2)
        self.assertEqual(k['aov'], 15)
        self.assertEqual(k['customers'], 1)
        self.assertEqual(k['repeat_rate'], 1)
        self.assertEqual(k['rating'], 5)
        self.assertEqual(k['late_rate'], 0)
        self.assertEqual(k['delivery_orders'], 1)

    def test_no_category_equals_all_matching_items(self):
        orders, items = select_data(self.orders, self.items, '2018-01-01', '2018-01-03')
        self.assertEqual(kpis(orders)['sales'], 120)
        self.assertEqual(rankings(orders, items, 'category').sales.sum(), 120)

    def test_empty_filter_keeps_valid_shapes(self):
        orders, items = select_data(self.orders, self.items, '2018-01-01', '2018-01-03', states=['ZZ'])
        self.assertEqual(kpis(orders)['sales'], 0)
        self.assertEqual(kpis(orders)['orders'], 0)
        trend = sales_trend(orders, '2018-01-01', '2018-01-03', 'D')
        self.assertEqual(len(trend), 3)
        self.assertEqual(trend.sales.sum(), 0)

    def test_previous_period_is_adjacent_equal_length(self):
        start, end = period_bounds('2018-03-01', '2018-03-31')
        self.assertEqual(end, pd.Timestamp('2018-02-28'))
        self.assertEqual((end-start).days+1, 31)

    def test_period_comparison_preserves_new_and_lost_groups(self):
        current = pd.DataFrame({'category':['new'], 'sales':[20.]})
        previous = pd.DataFrame({'category':['lost'], 'sales':[10.]})
        r = compare_groups(current, previous, 'category').set_index('category')
        self.assertTrue(pd.isna(r.loc['new', '变化率']))
        self.assertEqual(r.loc['lost', '变化率'], -1)

    def test_scenario_break_even(self):
        self.assertAlmostEqual(scenario(100, -5, (1/.95-1)*100), 100)


if __name__ == '__main__':
    unittest.main()
