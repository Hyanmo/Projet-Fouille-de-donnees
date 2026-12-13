"""Guard against look-ahead in lagged features, recursive forecasts, and text splits."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from olist_analysis.forecasting import features, rolling_backtest
from olist_analysis.sentiment import prepare_comments, chronological_split, analyze_sentiment, predict_sentiment_bundle


class ModelValidationTests(unittest.TestCase):
    def test_features_do_not_use_current_or_future_target(self):
        y = pd.Series(np.arange(100, dtype=float), index=pd.date_range('2017-01-01', periods=100))
        changed = y.copy()
        changed.iloc[60:] = 999999.
        original_x, changed_x = features(y), features(changed)
        pd.testing.assert_series_equal(original_x.iloc[60], changed_x.iloc[60])
        self.assertNotEqual(original_x.iloc[61]['lag_1'], changed_x.iloc[61]['lag_1'])

    def test_recursive_block_does_not_read_actuals_inside_block(self):
        y = pd.Series(1000 + np.sin(np.arange(140))*100,
                      index=pd.date_range('2017-01-01', periods=140))
        changed = y.copy()
        changed.iloc[-14:-7] += 100000.
        first = rolling_backtest(y, validation_days=7, test_days=14, names=['random_forest'])
        second = rolling_backtest(changed, validation_days=7, test_days=14, names=['random_forest'])
        a = first.query("split == 'test'").iloc[:7]
        b = second.query("split == 'test'").iloc[:7]
        # Parallel tree reductions can differ by a few floating-point ulps.
        np.testing.assert_allclose(a['predicted_brl'], b['predicted_brl'], rtol=1e-12, atol=1e-10)
        self.assertTrue((first['training_end'] < first['date']).all())
        self.assertTrue((a['actual_brl'].to_numpy() != b['actual_brl'].to_numpy()).all())

    def test_text_splits_keep_dates_and_normalized_comments_separate(self):
        n = 300
        frame = pd.DataFrame({'order_id': [f'o{i}' for i in range(n)],
            'review_score': np.tile([1, 3, 5], 100),
            'review_comment_message': [f'Comentário {i}' for i in range(n)],
            'purchase_date': pd.date_range('2017-01-01', periods=n),
            'review_answer_timestamp': pd.date_range('2017-01-03', periods=n)})
        duplicate = frame.iloc[[0]].copy()
        duplicate['order_id'] = 'another_order'
        duplicate['review_comment_message'] = '  COMENTÁRIO   0 '
        duplicate['review_answer_timestamp'] = pd.Timestamp('2018-01-01')
        prepared = prepare_comments(pd.concat([frame, duplicate], ignore_index=True))
        self.assertEqual(len(prepared), n)
        train, validation, test = chronological_split(prepared)
        self.assertLess(train['text_date'].max(), validation['text_date'].min())
        self.assertLess(validation['text_date'].max(), test['text_date'].min())
        self.assertFalse(set(train['normalized_text']) & set(test['normalized_text']))
        self.assertEqual(prepared['text_date'].iloc[0], pd.Timestamp('2017-01-03'))

    def test_submission_sentiment_generates_one_loadable_model(self):
        n = 240
        frame = pd.DataFrame({
            'order_id': [f'o{i}' for i in range(n)],
            'review_score': np.tile([1, 3, 5], n // 3),
            'review_comment_message': [
                f"{['péssimo produto', 'regular produto', 'excelente produto'][i % 3]} {i}"
                for i in range(n)
            ],
            'purchase_date': pd.date_range('2017-01-01', periods=n),
        })
        with TemporaryDirectory() as folder:
            results, _ = analyze_sentiment(frame, folder)
            metrics = results['sentiment_model_comparison']
            self.assertEqual(set(metrics.model), {'logistic_regression', 'linear_svm', 'majority_baseline'})
            self.assertEqual(int(metrics.selected.sum()), 1)
            self.assertIn('neutral_f1', metrics)
            self.assertNotIn('review_comment_message', results['sentiment_test_predictions'])
            paths = list(Path(folder).iterdir())
            self.assertEqual([p.name for p in paths], ['sentiment_selected.joblib'])
            bundle = joblib.load(paths[0])
            self.assertEqual(bundle['model_name'], metrics.loc[metrics.selected, 'model'].item())
            self.assertEqual(list(predict_sentiment_bundle(bundle, ['excelente produto'])), ['positive'])


if __name__ == '__main__':
    unittest.main()
