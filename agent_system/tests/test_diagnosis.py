import json
import tempfile
import unittest
import pandas as pd
from agent_system.diagnosis import DiagnosisRequest,build_evidence,validate_evidence,render_reference_report,save_run


def fixture():
    orders=pd.DataFrame({'order_id':['a','b','c','d'],
        'customer_unique_id':['u','v','u','w'],'customer_state':['SP','RJ','SP','RJ'],
        'purchase_date':pd.to_datetime(['2018-05-01','2018-05-02','2018-06-01','2018-07-01']),
        'valid_sales':[True]*4,'valid_delivery':[True,True,True,False],
        'review_score':[5.,1.,None,4.],'is_late':[False,True,False,None]})
    items=pd.DataFrame({'order_id':['a','a','b','c','d'],'order_item_id':[1,2,1,1,1],
        'category':['X','Y','Y','X','X'],'price':[10.,90.,100.,50.,1000.],'valid_sales':[True]*5})
    for col in ['valid_sales','valid_delivery','is_late']:
        orders[col]=orders[col].astype('boolean')
    return orders,items


def write_diagnosis_fixture(path):
    orders, items = fixture()
    orders.assign(order_status='delivered', merchandise_value=0., freight_value=0.,
                  payment_value=0., delivery_days=3.).to_csv(path/'orders_prepared.csv', index=False)
    items.assign(product_id='p', seller_id='s', freight_value=0.).to_csv(
        path/'items_prepared.csv', index=False)


class DiagnosisTests(unittest.TestCase):
    def test_exact_decomposition_and_group_conservation(self):
        e=build_evidence(*fixture(),DiagnosisRequest('2018-06'))
        self.assertEqual(e['direction'],'decline')
        self.assertEqual(e['facts']['sales.change_brl'],-150.)
        self.assertEqual(e['decomposition']['order_count_effect_brl'],-75.)
        self.assertEqual(e['decomposition']['aov_effect_brl'],-75.)
        self.assertTrue(validate_evidence(e)['passed'])
        self.assertEqual(e['facts']['satisfaction.current_rating'],None)
        self.assertEqual(e['facts']['satisfaction.current_reviewed_orders'],0)

    def test_category_scope_does_not_count_other_lines(self):
        e=build_evidence(*fixture(),DiagnosisRequest('2018-06',categories=('X',)))
        self.assertEqual(e['facts']['sales.previous_brl'],10.)
        self.assertEqual(e['facts']['sales.current_brl'],50.)
        self.assertEqual(e['direction'],'increase')
        self.assertIn('不支持“销售下降”',render_reference_report(e))
        self.assertTrue(validate_evidence(e)['passed'])

    def test_zero_period_and_boundary_warning(self):
        e=build_evidence(*fixture(),DiagnosisRequest('2018-08'))
        self.assertIsNone(e['decomposition'])
        self.assertTrue(e['warnings'])
        self.assertTrue(validate_evidence(e)['passed'])
        json.dumps(e,allow_nan=False)

    def test_unknown_filter_rejected(self):
        with self.assertRaisesRegex(ValueError,'未知州'):
            build_evidence(*fixture(),DiagnosisRequest('2018-06',states=('XX',)))

    def test_invalid_month_rejected(self):
        for month in ['2018-13','2018-6','../../file']:
            with self.assertRaises(ValueError):
                DiagnosisRequest(month)

    def test_tampered_result_rejected(self):
        e=build_evidence(*fixture(),DiagnosisRequest('2018-06'))
        e['facts']['sales.change_brl']=42
        with self.assertRaises(ValueError):
            validate_evidence(e)

    def test_french_report_renders_verified_numbers_and_denominators(self):
        e = build_evidence(*fixture(), DiagnosisRequest('2018-06', states=('SP',)))
        rendered = render_reference_report(e, 'fr')
        self.assertIn('100,00 → 50,00 BRL', rendered)
        self.assertIn('−50,00 BRL', rendered)
        self.assertIn('États SP', rendered)
        self.assertIn('commandes notées : 1 → 0', rendered)
        self.assertNotIn('下降', rendered)

    def test_french_report_keeps_boundary_and_zero_rate_warning(self):
        e = build_evidence(*fixture(), DiagnosisRequest('2018-09'))
        rendered = render_reference_report(e, 'fr')
        self.assertIn('taux non calculable', rendered)
        self.assertIn('déborde de la période couverte', rendered)

    def test_save_uses_distinct_run_directories(self):
        e=build_evidence(*fixture(),DiagnosisRequest('2018-06'))
        r={'evidence':e,'report':render_reference_report(e),'mode':'reference_no_llm','llm_calls':0}
        with tempfile.TemporaryDirectory() as d:
            a,b=save_run(r,d),save_run(r,d)
            self.assertNotEqual(a,b)
            self.assertEqual(json.loads((a/'run.json').read_text())['llm_calls'],0)
            self.assertNotIn('customer_unique_id',(a/'evidence.json').read_text())


if __name__=='__main__':
    unittest.main()
