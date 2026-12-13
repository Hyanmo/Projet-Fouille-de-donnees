"""Preserve nuanced human labels and exclude blank/unmapped annotations."""
import unittest
import pandas as pd
from olist_analysis.manual_audit import normalize_annotation,annotation_table,audit_stored_predictions,same_review_text


class ManualAuditTests(unittest.TestCase):
    def test_source_check_allows_line_ending_conversion_but_not_text_edits(self):
        self.assertTrue(same_review_text('bom\r\nproduto','bom\nproduto'))
        self.assertFalse(same_review_text('bom produto','ruim produto'))

    def test_primary_neutral_is_not_silently_changed_to_negative(self):
        value = normalize_annotation('中性，但是偏向负面，情绪不大')
        self.assertEqual(value['manual_primary'],'neutral')
        self.assertEqual(value['secondary_label'],'negative')
        self.assertEqual(set(value['allowed_labels']),{'negative','neutral'})
        self.assertEqual(normalize_annotation('负面，但是估计买家人好')['manual_primary'],'negative')
        self.assertEqual(normalize_annotation('偏负面')['manual_primary'],'negative')
        self.assertEqual(normalize_annotation('')['status'],'missing')
        self.assertEqual(normalize_annotation('无法确定')['status'],'unmapped')

    def test_audit_denominators_and_ambiguity_policies(self):
        data = pd.DataFrame([
            {'order_id':'a','manual_label':'中性，但偏负面','sentiment_label':'neutral',
             'baseline_prediction':'negative','prediction':'neutral'},
            {'order_id':'b','manual_label':'负面','sentiment_label':'neutral',
             'baseline_prediction':'negative','prediction':'neutral'},
            {'order_id':'c','manual_label':'','sentiment_label':'neutral',
             'baseline_prediction':'neutral','prediction':'neutral'}])
        annotations = annotation_table(data)
        metrics,_,details = audit_stored_predictions(annotations)
        primary = metrics.query("policy == 'primary'")
        self.assertTrue(primary['rows'].eq(2).all())
        self.assertTrue(primary['accuracy'].eq(0.5).all())
        clear = metrics.query("policy == 'clear_only'")
        self.assertEqual(clear.query("model == 'original_svm'")['accuracy'].iloc[0],1.)
        self.assertEqual(clear.query("model == 'neutral_adjusted'")['accuracy'].iloc[0],0.)
        allowed = metrics.query("policy == 'allow_primary_or_secondary'")
        self.assertEqual(allowed.query("model == 'original_svm'")['accuracy'].iloc[0],1.)
        self.assertEqual(len(details),2)
        self.assertEqual(annotations['differs_from_rating_label'].sum(),1)


if __name__ == '__main__':
    unittest.main()
