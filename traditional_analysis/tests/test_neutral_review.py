"""Neutral decision rules must preserve class order, baseline and selection guards."""
import unittest
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from olist_analysis.neutral_rules import neutral_bias_predict
from olist_analysis.neutral_review import choose_rules,render_samples
from olist_analysis.sentiment import predict_sentiment_bundle


class NeutralReviewTests(unittest.TestCase):
    def test_bias_uses_neutral_name_instead_of_fixed_column(self):
        classes = np.array(['positive','negative','neutral'])
        values = np.array([[0.8,0.2,0.6],[0.2,0.8,0.1]])
        original = values.copy()
        np.testing.assert_array_equal(neutral_bias_predict(values,classes,0.3),['neutral','negative'])
        permutation = [2,0,1]
        np.testing.assert_array_equal(neutral_bias_predict(values[:,permutation],classes[permutation],0.3),['neutral','negative'])
        np.testing.assert_array_equal(values,original)

    def test_zero_bias_bundle_matches_existing_classifier(self):
        texts = ['produto bom','produto ruim','produto normal']*3
        labels = ['positive','negative','neutral']*3
        features = TfidfVectorizer().fit(texts)
        x = features.transform(texts)
        model = LinearSVC(random_state=42).fit(x,labels)
        bundle = {'input_kind':'tfidf','classifier':model,'vectorizer':features,
                  'decision_rule':{'kind':'neutral_bias','bias':0.}}
        np.testing.assert_array_equal(predict_sentiment_bundle(bundle,texts),model.predict(x))

    def test_reading_refresh_preserves_manual_annotations(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            row = {'sample_number':1,'sample_group':'检查','review_score':3,
                   'sentiment_label':'neutral','baseline_prediction':'positive',
                   'prediction':'neutral','order_id':'review1','review_comment_message':'bom mas atrasou',
                   'translation_zh':'','manual_label':'mixed','reviewer_note':'人工备注，保留'}
            pd.DataFrame([row]).to_csv(root/'review_samples.csv',index=False)
            (root/'review_translations_zh.json').write_text(json.dumps({'review1':'不错，但延误了'}))
            result = render_samples(root)
            self.assertEqual(result['manual_label'].iloc[0],'mixed')
            self.assertEqual(result['reviewer_note'].iloc[0],'人工备注，保留')
            self.assertEqual(result['translation_zh'].iloc[0],'不错，但延误了')
            original = (root/'review_samples.csv').read_bytes()
            (root/'review_translations_zh.json').write_text(json.dumps({'unknown':'wrong review'}))
            with self.assertRaises(ValueError):
                render_samples(root)
            self.assertEqual(original,(root/'review_samples.csv').read_bytes())

    def test_neutral_f1_search_respects_global_validation_guards(self):
        grid = pd.DataFrame([
            {'trial_id':'base','neutral_multiplier':1.,'bias':0.,'accuracy':0.83,'macro_f1':0.67,'neutral_f1':0.27},
            {'trial_id':'good','neutral_multiplier':1.5,'bias':0.2,'accuracy':0.81,'macro_f1':0.675,'neutral_f1':0.34},
            {'trial_id':'bad','neutral_multiplier':3.,'bias':0.8,'accuracy':0.70,'macro_f1':0.62,'neutral_f1':0.50}])
        scored,choices = choose_rules(grid)
        self.assertEqual(choices['neutral_focused']['trial_id'],'good')
        self.assertFalse(scored.loc[scored['trial_id'].eq('bad'),'eligible'].iloc[0])


if __name__ == '__main__':
    unittest.main()
