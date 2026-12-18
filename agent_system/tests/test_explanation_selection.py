"""Evidence-licensed conclusions: no model prose or opposite component claims."""
from copy import deepcopy
import unittest
import pandas as pd
from agent_system.conversation import conclusion_catalog
from agent_system.crew_findings import check_selection
from agent_system.diagnosis import build_evidence, DiagnosisRequest


def evidence(case='A'):
    rows=[];lines=[]
    for month,n,price in [('2017-01',1,1),('2018-05',100,100),
                           ('2018-06',100 if case=='A' else 80,80 if case=='A' else 100),
                           ('2018-09',1,1)]:
        for i in range(n):
            oid=f'{month}-{i}'
            rows.append(dict(order_id=oid,customer_unique_id=oid,customer_state='SP',purchase_date=pd.Timestamp(month+'-01'),valid_sales=True,valid_delivery=True,review_score=5.,is_late=False))
            lines.append(dict(order_id=oid,order_item_id=1,category='X',price=float(price),valid_sales=True))
    return build_evidence(pd.DataFrame(rows),pd.DataFrame(lines),DiagnosisRequest('2018-06',('SP',)))


class ExplanationSelectionTests(unittest.TestCase):
    def test_equal_decline_opposite_components_bilingual(self):
        for case in ('A','B'):
            e=evidence(case)
            self.assertEqual(e['facts']['sales.change_brl'],-2000.)
            for lang in ('zh','fr'):
                c=conclusion_catalog(e,['orders'],lang)
                good='orders_zero' if case=='A' else 'orders_negative'
                bad='orders_negative' if case=='A' else 'orders_zero'
                self.assertEqual(check_selection({'finding_ids':[good]},c).finding_ids,[good])
                with self.assertRaises(ValueError):
                    check_selection({'finding_ids':[bad]},c)
                self.assertIn('贡献为零' if lang=='zh' else 'est nulle',c[good]['text']) if case=='A' else None

    def test_no_extra_prose_or_duplicate_or_unknown_id(self):
        c=conclusion_catalog(evidence(),['orders'],'zh')
        for packet in ({'finding_ids':['orders_zero'],'text':'订单量导致下跌'},
                       {'finding_ids':['orders_zero','orders_zero']},
                       {'finding_ids':['aov_negative']}, {'finding_ids':[]}):
            with self.subTest(packet=packet), self.assertRaises(ValueError):
                check_selection(packet,c)

    def test_recomputed_semantic_binding_rejects_tampered_facts(self):
        for key in ('sales.order_count_effect_brl','sales.current_orders','sales.current_aov_brl'):
            e=evidence();e['facts'][key]+=1
            with self.subTest(key=key),self.assertRaises(ValueError):
                conclusion_catalog(e,['orders'],'zh')
        e=evidence();e['decomposition']['order_count_effect_brl']=-2000
        with self.assertRaises(ValueError): conclusion_catalog(e,['orders'],'zh')

    def test_wrong_direction_and_nonfinite_rejected(self):
        for value in ('increase','unchanged'):
            e=evidence();e['direction']=value
            with self.assertRaises(ValueError):conclusion_catalog(e,['overview'],'fr')
        e=evidence();e['facts']['sales.current_brl']=float('nan')
        with self.assertRaises(ValueError):conclusion_catalog(e,['overview'],'fr')

    def test_coverage_warning_licenses_only_limit(self):
        e=evidence();e['warnings']=['synthetic coverage warning']
        self.assertEqual(list(conclusion_catalog(e,['orders'],'fr')),['coverage_limit'])

    def test_topic_and_language_catalogs(self):
        e=evidence()
        for topic in ('overview','orders','aov','customers','satisfaction','categories','regions'):
            for lang in ('zh','fr'):
                c=conclusion_catalog(e,[topic],lang)
                self.assertTrue(c)
                self.assertTrue(all(x['text'] and x['evidence_refs'] for x in c.values()))
                if lang=='fr':
                    import re
                    self.assertFalse(any(re.search(r'[\u3400-\u9fff]',x['text']) for x in c.values()))


if __name__=='__main__':unittest.main()
