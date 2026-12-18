"""Answer obligations through the model entry, using independently built evidence."""
import json
from unittest import TestCase
from unittest.mock import Mock, patch
from agent_system.conversation import reply_model, answer_requirements
from agent_system.diagnosis import DiagnosisRequest
from agent_system.tests.test_explanation_selection import evidence
from pathlib import Path

class AnswerIntentTests(TestCase):
    def run_answer(self, question, responses, lang='zh', e=None):
        e=e or evidence()
        req=DiagnosisRequest('2018-06',('SP',))
        backend=Mock(trace={'model':'explicit-double'})
        backend.generate.side_effect=[json.dumps({'action':'monthly','scope':{}}),*responses]
        async def fetch(*args,**kwargs):return e, {'transport':'test'}
        with patch('agent_system.conversation.monthly_evidence',side_effect=fetch):
            answer,_=reply_model(question,req,Path('/nonexistent/intent-synthetic'),lang,backend=backend,
                                 catalog={'months':['2018-05','2018-06'],'states':['SP'],'categories':['X']})
        return answer,backend

    def test_explicit_monthly_comparison_cannot_select_only_metric_trend(self):
        a,b=self.run_answer('比较2018-06销售额与上月',['overview','{"finding_ids":["metric_0_decline"]}','{"finding_ids":["metric_0_decline"]}'])
        self.assertEqual(a['reason'],'invalid_response');self.assertFalse(a['facts'])

    def test_bilingual_contribution_trend_rejected_then_repaired(self):
        for lang,q in [('zh','订单量对销售下降的贡献是多少？'),('fr','Quelle est la contribution du volume de commandes à la baisse des ventes ?')]:
            a,b=self.run_answer(q,['orders','{"finding_ids":["metric_0_unchanged"]}','{"finding_ids":["orders_zero"]}'],lang)
            self.assertEqual(a['source'],'model');self.assertEqual(a['model_calls'],4)
            self.assertIn('贡献为零' if lang=='zh' else 'est nulle',a['text'].split('\n\n|')[0])

    def test_aov_contribution_not_order_trend(self):
        a,b=self.run_answer('客单价对下降的贡献呢？',['aov','{"finding_ids":["metric_0_decline"]}','{"finding_ids":["aov_negative"]}'])
        self.assertEqual(a['source'],'model');self.assertIn('−',a['text'].replace('-','−'))

    def test_missing_decomposition_cannot_answer_requested_contribution(self):
        e=evidence();e['decomposition']=None
        a,b=self.run_answer('订单量对下降贡献多少？',['orders'],e=e)
        self.assertEqual(a['reason'],'invalid_response');self.assertFalse(a['facts'])

    def test_warning_requires_coverage_limit_instead_of_contribution(self):
        e=evidence();e['warnings']=['synthetic coverage warning']
        a,b=self.run_answer('订单量对下降贡献多少？',['orders','{"finding_ids":["coverage_limit"]}'],e=e)
        self.assertEqual(a['source'],'model');self.assertIn('警告',a['text'])

    def test_regular_trend_does_not_require_contribution(self):
        a,b=self.run_answer('订单数变多了吗？',['orders','{"finding_ids":["metric_0_unchanged"]}'])
        self.assertEqual(a['source'],'model');self.assertEqual(a['model_calls'],3)

    def test_category_ranking_not_overridden_by_previous_month(self):
        a,b=self.run_answer('Comparez les ventes par catégorie au mois précédent',['categories','{"finding_ids":["groups_descriptive"]}'],'fr')
        self.assertEqual(a['source'],'model');self.assertEqual(a['topics'],['categories'])

    def test_place_filter_monthly_wrong_topic_exhausts_retry(self):
        a,b=self.run_answer('Comparez les ventes de 2018-06 à São Paulo, catégorie X, au mois précédent.',['regions','regions'],'fr')
        self.assertEqual(a['reason'],'invalid_response');self.assertEqual(a['model_calls'],3)

    def test_both_components_require_both_evidence_ids(self):
        a,b=self.run_answer('订单量和客单价对销售下降的贡献？',['overview','{"finding_ids":["orders_zero"]}','{"finding_ids":["orders_zero","aov_negative"]}'])
        self.assertEqual(a['source'],'model');self.assertIn('订单量对销售额变化的算术贡献为零',a['text']);self.assertIn('客单价的算术贡献为负向',a['text'])

    def test_unrelated_profit_impact_keeps_model_topic(self):
        self.assertIsNone(answer_requirements('利润影响呢？')['topic'])
