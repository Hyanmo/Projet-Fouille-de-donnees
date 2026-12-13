"""Check censoring, repeated item counts, and frozen interval calibration."""
import unittest

import numpy as np
import pandas as pd

from olist_analysis.supplement import (cohort_retention, segmented_anomalies,
                                       satisfaction_uncertainty, forecast_diagnostics, wilson)


def orders_fixture():
    dates = pd.to_datetime(['2018-01-01', '2018-01-20', '2018-02-28', '2018-03-01'])
    return pd.DataFrame(dict(order_id=['a', 'b', 'c', 'd'], customer_unique_id=['x', 'x', 'y', 'z'],
        purchase_date=dates, order_purchase_timestamp=dates, valid_sales=True,
        valid_delivery=[True, True, False, True], is_late=[False, True, False, False],
        review_score=[5., 1., np.nan, 2.], customer_state='SP', merchandise_value=[10., 20., 30., 40.]))


class SupplementTests(unittest.TestCase):
    def test_entire_partial_cohort_rate_is_hidden(self):
        data = orders_fixture()
        cohort = cohort_retention(data, '2018-03-15', horizons=(30,))
        jan = cohort.loc[cohort.cohort.eq('2018-01')].iloc[0]
        feb = cohort.loc[cohort.cohort.eq('2018-02')].iloc[0]
        self.assertEqual(jan.customers, 1)
        self.assertEqual(jan.cumulative_repeat_rate, 1)
        self.assertFalse(feb.fully_observed)
        self.assertTrue(pd.isna(feb.cumulative_repeat_rate))
        extra = data.iloc[[0]].assign(order_id='future', purchase_date=pd.Timestamp('2018-04-01'),
                                    order_purchase_timestamp=pd.Timestamp('2018-04-01'))
        pd.testing.assert_frame_equal(cohort, cohort_retention(pd.concat([data, extra]), '2018-03-15', (30,)))

    def test_category_duplicates_and_missing_scores_keep_denominators(self):
        orders = orders_fixture()
        items = pd.concat([orders, orders.iloc[[0]]]).assign(category='X')
        result = satisfaction_uncertainty(orders, items, '2018-01-01', '2018-03-31')
        row = result.loc[result.dimension.eq('category') & result.delivery_group.eq('all')].iloc[0]
        self.assertEqual(row.orders, 4)
        self.assertEqual(row.reviewed_orders, 3)
        self.assertEqual(row.valid_delivery_orders, 3)
        self.assertAlmostEqual(row.low_review_rate, 2/3)
        self.assertAlmostEqual(row.late_rate, 1/3)
        self.assertTrue(row.small_review_sample)

    def test_empty_denominator_and_zero_success_interval(self):
        self.assertTrue(np.isnan(wilson(0, 0)).all())
        low, high = wilson(0, 30)
        self.assertAlmostEqual(low, 0)
        self.assertGreater(high, .1)

    def test_anomaly_baseline_uses_only_history_and_decomposition_balances(self):
        dates = pd.date_range('2018-01-01', periods=9, freq='MS')
        orders = pd.DataFrame(dict(order_id=[str(i) for i in range(9)], purchase_date=dates,
            valid_sales=True, customer_state='SP', merchandise_value=[10., 20., 30., 40., 50., 60., 500., 80., 90.]))
        items = orders.assign(category='X', price=orders.merchandise_value)
        result = segmented_anomalies(orders, items, '2018-01', '2018-09', min_orders=1)
        row = result.loc[result.dimension.eq('customer_state') & result.month.eq('2018-07')].iloc[0]
        self.assertEqual(row.sales_brl_baseline, 35)
        self.assertTrue(row.sales_brl_anomaly)
        self.assertFalse(result.loc[result.month.eq('2018-06'), 'sales_brl_scorable'].any())
        scored = result.loc[result.decomposition_status.eq('available')]
        np.testing.assert_allclose(scored.order_count_effect_brl+scored.order_value_effect_brl, scored.sales_change_brl)
        # A future perturbation cannot alter July's baseline or score.
        orders.loc[8, 'merchandise_value'] = 99999
        changed = segmented_anomalies(orders, items, '2018-01', '2018-09', min_orders=1)
        pd.testing.assert_frame_equal(result.loc[result.month.le('2018-07')], changed.loc[changed.month.le('2018-07')])
        gated = segmented_anomalies(orders, items, '2018-01', '2018-09')
        self.assertFalse(gated.sales_brl_scorable.any())

    def forecast_fixture(self):
        dates = pd.date_range('2018-01-01', periods=56)
        b = pd.DataFrame(dict(date=dates, split=['validation']*28+['test']*28,
            model='fixed', horizon_day=list(range(1, 8))*8, actual_brl=np.arange(56)+10., predicted_brl=10.))
        b['origin'] = b.date-pd.to_timedelta(b.horizon_day-1, unit='D')
        b['training_end'] = b.origin-pd.Timedelta(days=1)
        daily = pd.DataFrame(dict(date=dates, sales_brl=b.actual_brl))
        future = pd.DataFrame(dict(date=pd.date_range(dates[-1]+pd.Timedelta(days=1), periods=10), model='fixed', predicted_brl=50.))
        return b, future, daily

    def test_test_targets_never_calibrate_future_intervals(self):
        b, future, daily = self.forecast_fixture()
        result = forecast_diagnostics(b, future, daily, 'fixed')
        b.loc[b.split.eq('test'), 'actual_brl'] = 999999
        changed = forecast_diagnostics(b, future, daily, 'fixed')
        pd.testing.assert_frame_equal(result['forecast_intervals'], changed['forecast_intervals'])
        prediction = result['forecast_intervals']
        self.assertTrue(prediction.loc[prediction.horizon_day.gt(7), 'lower_brl'].isna().all())
        self.assertTrue(prediction.loc[prediction.horizon_day.le(7), 'lower_brl'].notna().all())
        self.assertEqual(prediction.residual_radius_brl.iloc[0], 26.)
        self.assertEqual(result['forecast_horizon_metrics'].days.sum(), 56)

    def test_invalid_time_order_is_rejected(self):
        b, future, daily = self.forecast_fixture()
        b.loc[0, 'training_end'] = b.loc[0, 'date']
        with self.assertRaises(ValueError):
            forecast_diagnostics(b, future, daily, 'fixed')


if __name__ == '__main__':
    unittest.main()
