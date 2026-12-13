"""Neutral-class margin adjustment. SVM decision margins are not probabilities."""
import numpy as np


def neutral_bias_predict(decision_scores, classes, bias=0.):
    classes = np.asarray(classes)
    values = np.asarray(decision_scores, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(classes) or len(classes) != 3:
        raise ValueError('Expected three-class decision scores')
    matches = np.flatnonzero(classes == 'neutral')
    if len(matches) != 1 or not np.isfinite(bias) or not np.isfinite(values).all():
        raise ValueError('Expected one neutral class and finite margins/bias')
    adjusted = values.copy()
    adjusted[:, matches[0]] += bias
    return classes[adjusted.argmax(axis=1)]
