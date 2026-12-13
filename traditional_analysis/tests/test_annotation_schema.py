"""Intensity is distinct from polarity, ratings and confidence; preserve user data."""
from pathlib import Path
import tempfile
import unittest
import pandas as pd
from olist_analysis.annotation_schema import derive_fields,upgrade_annotations


class AnnotationSchemaTests(unittest.TestCase):
    def test_explicit_weak_polarity_is_not_neutral(self):
        value = derive_fields('中性，但是偏向负面，情绪不大')
        self.assertEqual(value['manual_polarity_v2'],'negative')
        self.assertEqual(value['sentiment_intensity'],'weak')
        self.assertEqual(derive_fields('中性，但偏正面，情绪不大')['manual_polarity_v2'],'positive')
        self.assertEqual(derive_fields('正负混合')['mixed_or_uncertain'],'mixed')
        self.assertEqual(derive_fields('无法判断')['mixed_or_uncertain'],'uncertain')

    def test_unspecified_strength_is_not_invented(self):
        self.assertEqual(derive_fields('中性')['sentiment_intensity'],'none')
        self.assertEqual(derive_fields('偏负面')['sentiment_intensity'],'unspecified')
        self.assertEqual(derive_fields('正面')['sentiment_intensity'],'unspecified')
        self.assertEqual(derive_fields('')['annotation_status_v2'],'unlabeled')

    def test_upgrade_preserves_old_values_and_exact_backup(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/'reviews.csv'
            original = pd.DataFrame([{'sample_number':1,'order_id':'a','review_score':5,
                'translation_zh':'不错','manual_label':'正面','reviewer_note':'5'},
                {'sample_number':2,'order_id':'b','review_score':3,'translation_zh':'有点介意',
                 'manual_label':'中性，但偏负面，情绪不大','reviewer_note':'2～3'}])
            original.to_csv(source,index=False,encoding='utf-8-sig')
            old_bytes = source.read_bytes()
            old_values = pd.read_csv(source,keep_default_na=False)
            result,manifest = upgrade_annotations(source,root/'v2')
            pd.testing.assert_frame_equal(result[old_values.columns],old_values)
            self.assertEqual((root/'v2/review_samples_before.csv').read_bytes(),old_bytes)
            self.assertEqual(result['sentiment_intensity'].iloc[0],'unspecified')
            self.assertEqual(result['sentiment_intensity'].iloc[1],'weak')
            self.assertFalse(manifest['models_retrained'])
            current = source.read_bytes()
            with self.assertRaises(ValueError):
                upgrade_annotations(source,root/'v2')
            self.assertEqual(source.read_bytes(),current)


if __name__ == '__main__':
    unittest.main()
