"""V2 direction is explicit, intensity is independent, and test labels cannot enter training."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from olist_analysis.retrain_v2 import parse_v2_annotations,apply_v2_labels,run_retrain_v2
from olist_analysis.annotation_schema import VERSION


def annotations():
    return pd.DataFrame([
        {'order_id':'a','manual_label':'中性，但偏负面，情绪不大','manual_polarity_v2':'negative',
         'sentiment_intensity':'weak','mixed_or_uncertain':'none','annotation_schema':VERSION},
        {'order_id':'b','manual_polarity_v2':'positive','sentiment_intensity':'unspecified',
         'mixed_or_uncertain':'none','annotation_schema':VERSION},
        {'order_id':'c','manual_polarity_v2':'','sentiment_intensity':'',
         'mixed_or_uncertain':'mixed','annotation_schema':VERSION}])


class RetrainV2Tests(unittest.TestCase):
    def test_incomplete_annotation_export_explains_missing_review_text(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "labels.csv"
            annotations().to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "review_comment_message"):
                run_retrain_v2(None, path, Path(directory) / "output")

    def test_explicit_v2_direction_overrides_legacy_text_and_keeps_pending_intensity(self):
        result=parse_v2_annotations(annotations())
        self.assertEqual(result['manual_polarity_v2'].iloc[0],'negative')
        self.assertTrue(result['eligible_for_polarity'].iloc[1])
        self.assertFalse(result['eligible_for_polarity'].iloc[2])

    def test_apply_changes_only_allowed_training_ids_and_preserves_input(self):
        original=pd.DataFrame({'order_id':['a','b','c'],'sentiment_label':['neutral','positive','neutral']})
        before=original.copy(deep=True)
        result=apply_v2_labels(original,parse_v2_annotations(annotations()),{'test'})
        self.assertEqual(result['training_label_v2'].tolist(),['negative','positive'])
        self.assertEqual(result['manual_intensity'].tolist(),['weak','unspecified'])
        pd.testing.assert_frame_equal(original,before)
        with self.assertRaises(ValueError):
            apply_v2_labels(original,parse_v2_annotations(annotations()),{'a'})
        with self.assertRaises(ValueError):
            apply_v2_labels(original,parse_v2_annotations(annotations()),{'c'})

    def test_rejects_neutral_with_weak_intensity_or_unknown_label(self):
        data=annotations()
        data.loc[0,'manual_polarity_v2']='neutral'
        with self.assertRaises(ValueError):
            parse_v2_annotations(data)
        data=annotations()
        data.loc[0,'manual_polarity_v2']='negativ'
        with self.assertRaises(ValueError):
            parse_v2_annotations(data)


if __name__=='__main__':
    unittest.main()
