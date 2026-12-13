"""CPU-friendly text models with chronological validation and a held-out test.
Labels are derived from ratings; they are not independent sentiment annotations.
"""
from pathlib import Path
from time import perf_counter
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             f1_score, balanced_accuracy_score)
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

LABELS = ['negative', 'neutral', 'positive']


def prepare_comments(orders):
    s = orders.loc[orders['review_score'].between(1, 5)
                   & orders['review_comment_message'].fillna('').str.strip().ne('')].copy()
    s['sentiment_label'] = np.select([s['review_score'].le(2), s['review_score'].ge(4)],
                                     ['negative', 'positive'], default='neutral')
    # Prefer the time the review was actually submitted, rather than order time.
    s['text_date'] = pd.to_datetime(s.get('review_answer_timestamp', s['purchase_date']),
                                    errors='coerce', format='mixed')
    s['text_date'] = s['text_date'].fillna(s['purchase_date']).dt.normalize()
    s = s.loc[s['text_date'].notna()].copy()
    s['normalized_text'] = s['review_comment_message'].str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()
    return s.sort_values(['text_date', 'order_id'], kind='stable').drop_duplicates('normalized_text')


def chronological_split(comments):
    """Never split a calendar day across sets, and never shuffle the test set."""
    validation_date = comments['text_date'].iloc[int(len(comments)*0.6)]
    test_date = comments['text_date'].iloc[int(len(comments)*0.8)]
    return (comments.loc[comments['text_date'] < validation_date],
            comments.loc[comments['text_date'].between(validation_date, test_date, inclusive='left')],
            comments.loc[comments['text_date'] >= test_date])


def vectorizer():
    return TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2,
                           sublinear_tf=True, strip_accents='unicode', dtype=np.float32)


def make_classifier(name):
    if name == 'logistic_regression':
        return LogisticRegression(max_iter=500, random_state=42)
    if name == 'linear_svm':
        return LinearSVC(C=1.0, max_iter=3000, random_state=42)
    if name == 'mlp':  # Used by the optional tuning workflow, not the default fit.
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(hidden_layer_sizes=(32,), alpha=0.01, batch_size=256,
                             learning_rate_init=0.001, max_iter=60,
                             early_stopping=False, n_iter_no_change=6,
                             tol=1e-3, random_state=42)
    raise ValueError(f'Unknown classifier: {name}')


def fit_classifier(name, x, y):
    model = make_classifier(name)
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(x, y, sample_weight=compute_sample_weight('balanced', y))
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, perf_counter()-start, converged


def scores(actual, predicted):
    return {'accuracy': accuracy_score(actual, predicted),
            'macro_f1': f1_score(actual, predicted, labels=LABELS, average='macro', zero_division=0),
            'neutral_f1': f1_score(actual, predicted, labels=['neutral'], average='macro', zero_division=0),
            'weighted_f1': f1_score(actual, predicted, labels=LABELS, average='weighted', zero_division=0),
            'balanced_accuracy': balanced_accuracy_score(actual, predicted)}


def analyze_sentiment(orders, artifact_dir=None):
    s = prepare_comments(orders)
    if len(s) < 200:
        return {}, '跳过：去重后的有效文本不足200条。'
    train, validation, test = chronological_split(s)
    if min(len(train), len(validation), len(test)) == 0 or train['sentiment_label'].nunique() < 2:
        return {}, '跳过：按日期划分后类别或样本不足。'
    names = ['logistic_regression', 'linear_svm']
    vocab = vectorizer()
    x_train = vocab.fit_transform(train['normalized_text'])
    x_validation = vocab.transform(validation['normalized_text'])
    validation_rows = []
    for name in names:
        model, seconds, converged = fit_classifier(name, x_train, train['sentiment_label'])
        print(f'Text validation: {name}, {seconds:.1f}s, converged={converged}', flush=True)
        validation_rows.append({'model': name, **scores(validation['sentiment_label'], model.predict(x_validation)),
                                'fit_seconds': seconds, 'converged': converged})
    validation_metrics = pd.DataFrame(validation_rows).sort_values('macro_f1', ascending=False)
    chosen = validation_metrics['model'].iloc[0]
    validation_metrics['selected'] = validation_metrics['model'].eq(chosen)
    # Freeze model choice before test evaluation.
    combined = pd.concat([train, validation])
    vocab = vectorizer()
    x_train = vocab.fit_transform(combined['normalized_text'])
    x_test = vocab.transform(test['normalized_text'])
    comparisons, reports, confusions, predictions, fitted = [], [], [], [], {}

    def record(name, predicted, seconds, converged):
        comparisons.append({'model': name, **scores(test['sentiment_label'], predicted),
                            'fit_seconds': seconds, 'converged': converged,
                            'selected': name == chosen})
        report = pd.DataFrame(classification_report(test['sentiment_label'], predicted, labels=LABELS,
                              output_dict=True, zero_division=0)).T.reset_index(names='label')
        report.insert(0, 'model', name)
        reports.append(report)
        confusion = pd.DataFrame(confusion_matrix(test['sentiment_label'], predicted, labels=LABELS),
                                  index=LABELS, columns=LABELS).reset_index(names='actual')
        confusion.insert(0, 'model', name)
        confusions.append(confusion)
        prediction = test[['order_id', 'text_date', 'sentiment_label']].copy()
        prediction['model'] = name
        prediction['predicted_sentiment'] = predicted
        predictions.append(prediction)

    for name in names:
        model, seconds, converged = fit_classifier(name, x_train, combined['sentiment_label'])
        print(f'Text refit: {name}, {seconds:.1f}s, converged={converged}', flush=True)
        fitted[name] = model
        record(name, model.predict(x_test), seconds, converged)
    majority = combined['sentiment_label'].mode().iloc[0]
    majority_prediction = np.repeat(majority, len(test))
    comparisons.append({'model': 'majority_baseline', **scores(test['sentiment_label'], majority_prediction),
                        'fit_seconds': 0., 'converged': True, 'selected': False})
    comparison = pd.DataFrame(comparisons).sort_values('macro_f1', ascending=False)
    selected_predictions = next(p for p in predictions if p['model'].iloc[0] == chosen)
    baseline = pd.DataFrame([{'train_rows': len(train), 'validation_rows': len(validation),
        'refit_train_rows': len(combined), 'test_rows': len(test),
        'validation_start': validation['text_date'].min(), 'test_start': test['text_date'].min(),
        'selected_model': chosen, 'majority_class': majority,
        'majority_baseline_accuracy': accuracy_score(test['sentiment_label'], majority_prediction),
        'model_accuracy': accuracy_score(test['sentiment_label'], selected_predictions['predicted_sentiment'])}])
    if artifact_dir is not None:
        import joblib
        folder = Path(artifact_dir)
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump({'vectorizer': vocab, 'classifier': fitted[chosen], 'model_name': chosen,
                     'input_kind': 'tfidf',
                     'labels': LABELS, 'test_start': str(test['text_date'].min()),
                     'training_end': str(combined['text_date'].max())}, folder / 'sentiment_selected.joblib')
    return {'sentiment_validation': validation_metrics,
            'sentiment_model_comparison': comparison,
            'sentiment_metrics': pd.concat(reports, ignore_index=True),
            'sentiment_confusion': pd.concat(confusions, ignore_index=True),
            'sentiment_test_predictions': pd.concat(predictions, ignore_index=True),
            'sentiment_baseline': baseline}, (
                f'比较 TF-IDF + 逻辑回归、线性SVM及多数类基线；'
                f'按时间切分，并以验证集宏平均F1选择 {chosen}，再以前80%重训后评估留出测试集。'
                '使用评分弱标签，不代表独立人工标注的情感准确率。')


def predict_sentiment_bundle(bundle, texts):
    texts = pd.Series(texts, dtype=str).str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()
    if bundle.get('input_kind') == 'sequence':
        return bundle['classifier'].predict(texts)
    features = bundle['vectorizer'].transform(texts)
    rule = bundle.get('decision_rule', {})
    if rule.get('kind') == 'neutral_bias':
        from .neutral_rules import neutral_bias_predict
        return neutral_bias_predict(bundle['classifier'].decision_function(features),
                                    bundle['classifier'].classes_, rule['bias'])
    return bundle['classifier'].predict(features)
