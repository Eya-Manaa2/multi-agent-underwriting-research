"""Statistical tools for the final comparison (numpy / scipy / scikit-learn only).

* ``bootstrap_ci``        percentile bootstrap confidence interval of any metric;
* ``paired_bootstrap``    CI of the *difference* of a metric between two systems
                          scored on the same cases (paired resampling);
* ``delong_test``         DeLong test for two correlated ROC-AUCs (same cases);
* ``mcnemar_exact``       exact McNemar test on two paired binary decisions;
* ``probability_ece``     expected calibration error of predicted probabilities
                          (reliability on bins of p, not the top-label ECE);
* ``risk_coverage``       selective-prediction curve: drop the most uncertain
                          cases first and measure a loss on what is kept.

Every function is deterministic for a given ``seed`` and is unit-tested in
``tests/test_final_stats.py``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as scipy_stats
from sklearn.metrics import average_precision_score, roc_auc_score


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def roc_auc(y_true, scores):
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float('nan')
    return float(roc_auc_score(y_true, scores))


def pr_auc(y_true, scores):
    y_true = np.asarray(y_true)
    if y_true.sum() == 0:
        return float('nan')
    return float(average_precision_score(y_true, scores))


def brier(y_true, probabilities):
    y_true = np.asarray(y_true, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    return float(np.mean((probabilities - y_true) ** 2))


def flag_recall(y_true, flags):
    y_true = np.asarray(y_true).astype(bool)
    flags = np.asarray(flags).astype(bool)
    return float(flags[y_true].mean()) if y_true.any() else float('nan')


def flag_precision(y_true, flags):
    y_true = np.asarray(y_true).astype(bool)
    flags = np.asarray(flags).astype(bool)
    return float(y_true[flags].mean()) if flags.any() else float('nan')


def probability_ece(y_true, probabilities, n_bins=10, strategy='quantile'):
    """ECE on the predicted probability itself.

    With a rare event (about 5 % of claims), uniform bins put almost every case
    in the first bin; quantile bins (default) give every bin the same weight.
    Returns ``(ece, bins)`` where ``bins`` lists mean predicted / observed rate.
    """
    y_true = np.asarray(y_true, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    if strategy == 'quantile':
        edges = np.unique(np.quantile(probabilities, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    if len(edges) < 2:
        edges = np.array([probabilities.min(), probabilities.max() + 1e-12])
    ids = np.clip(np.searchsorted(edges, probabilities, side='right') - 1,
                  0, len(edges) - 2)
    total = len(probabilities)
    ece, bins = 0.0, []
    for b in range(len(edges) - 1):
        mask = ids == b
        if not mask.any():
            continue
        predicted = float(probabilities[mask].mean())
        observed = float(y_true[mask].mean())
        ece += mask.sum() / total * abs(predicted - observed)
        bins.append({'count': int(mask.sum()), 'mean_predicted': predicted,
                     'observed_rate': observed})
    return float(ece), bins


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #
def _stratified_resample(rng, y_true):
    """Indices of a bootstrap resample keeping the number of positives fixed.

    With a rare positive class a plain resample can draw (almost) no positive,
    which makes ROC-AUC undefined; stratifying is the standard remedy.
    """
    y_true = np.asarray(y_true)
    pos = np.flatnonzero(y_true == 1)
    neg = np.flatnonzero(y_true != 1)
    parts = []
    if len(pos):
        parts.append(rng.choice(pos, len(pos), replace=True))
    if len(neg):
        parts.append(rng.choice(neg, len(neg), replace=True))
    return np.concatenate(parts)


def bootstrap_ci(metric, y_true, values, n_boot=1000, alpha=0.05, seed=42):
    """Point estimate and percentile CI of ``metric(y_true, values)``."""
    y_true = np.asarray(y_true)
    values = np.asarray(values)
    rng = np.random.RandomState(seed)
    point = metric(y_true, values)
    draws = []
    for _ in range(n_boot):
        idx = _stratified_resample(rng, y_true)
        value = metric(y_true[idx], values[idx])
        if not math.isnan(value):
            draws.append(value)
    if not draws:
        return {'value': point, 'ci_low': None, 'ci_high': None, 'n_boot': 0}
    low, high = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {'value': float(point), 'ci_low': float(low), 'ci_high': float(high),
            'n_boot': len(draws)}


def paired_bootstrap(metric, y_true, values_a, values_b, n_boot=1000, alpha=0.05,
                     seed=42):
    """CI and two-sided bootstrap p-value of ``metric(a) - metric(b)``."""
    y_true = np.asarray(y_true)
    values_a = np.asarray(values_a)
    values_b = np.asarray(values_b)
    rng = np.random.RandomState(seed)
    point = metric(y_true, values_a) - metric(y_true, values_b)
    diffs = []
    for _ in range(n_boot):
        idx = _stratified_resample(rng, y_true)
        d = metric(y_true[idx], values_a[idx]) - metric(y_true[idx], values_b[idx])
        if not math.isnan(d):
            diffs.append(d)
    diffs = np.asarray(diffs)
    if diffs.size == 0:
        return {'difference': point, 'ci_low': None, 'ci_high': None, 'p_value': None}
    low, high = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    # Two-sided p-value: share of resamples on the other side of zero.
    p = 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
    return {'difference': float(point), 'ci_low': float(low), 'ci_high': float(high),
            'p_value': float(min(1.0, p))}


# --------------------------------------------------------------------------- #
# DeLong test (Sun & Xu 2014 fast implementation)
# --------------------------------------------------------------------------- #
def _midrank(x):
    order = np.argsort(x, kind='mergesort')
    sorted_x = x[order]
    n = len(x)
    ranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=float)
    out[order] = ranks
    return out


def _delong_components(y_true, scores):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    pos = scores[y_true == 1]
    neg = scores[y_true != 1]
    m, n = len(pos), len(neg)
    tx, ty, tz = _midrank(pos), _midrank(neg), _midrank(np.concatenate([pos, neg]))
    auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    v01 = (tz[:m] - tx) / n
    v10 = 1.0 - (tz[m:] - ty) / m
    return auc, v01, v10


def delong_test(y_true, scores_a, scores_b):
    """Two-sided DeLong test of AUC(a) == AUC(b) on the same cases."""
    auc_a, v01_a, v10_a = _delong_components(y_true, scores_a)
    auc_b, v01_b, v10_b = _delong_components(y_true, scores_b)
    m, n = len(v01_a), len(v10_a)
    s01 = np.cov(np.vstack([v01_a, v01_b]))
    s10 = np.cov(np.vstack([v10_a, v10_b]))
    cov = s01 / m + s10 / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = auc_a - auc_b
    if var <= 0:
        p = 1.0 if diff == 0 else 0.0
        z = 0.0 if diff == 0 else float('inf')
    else:
        z = diff / math.sqrt(var)
        p = 2 * scipy_stats.norm.sf(abs(z))
    return {'auc_a': float(auc_a), 'auc_b': float(auc_b), 'difference': float(diff),
            'z': float(z), 'p_value': float(p)}


def mcnemar_exact(correct_a, correct_b):
    """Exact McNemar test on paired binary outcomes (e.g. "flag was right")."""
    correct_a = np.asarray(correct_a).astype(bool)
    correct_b = np.asarray(correct_b).astype(bool)
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    p = 1.0 if n == 0 else float(min(1.0, 2 * scipy_stats.binom.cdf(min(b, c), n, 0.5)))
    return {'a_only_correct': b, 'b_only_correct': c, 'p_value': p}


# --------------------------------------------------------------------------- #
# Selective prediction
# --------------------------------------------------------------------------- #
def risk_coverage(y_true, probabilities, uncertainty, loss='brier', n_points=20):
    """Loss on retained cases when the most uncertain ones are escalated first.

    ``uncertainty``: larger means less trustworthy. Returns a list of points
    ``{'coverage', 'escalation_rate', 'loss', 'auc'}`` and the area under the
    risk-coverage curve (AURC, lower is better).
    """
    y_true = np.asarray(y_true, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    order = np.argsort(np.asarray(uncertainty, dtype=float), kind='mergesort')
    total = len(y_true)
    points = []
    for coverage in np.linspace(1.0, 1.0 / n_points, n_points):
        keep = order[: max(1, int(round(coverage * total)))]
        y_k, p_k = y_true[keep], probabilities[keep]
        if loss == 'brier':
            value = float(np.mean((p_k - y_k) ** 2))
        elif loss == 'logloss':
            eps = 1e-12
            value = float(-np.mean(y_k * np.log(p_k + eps)
                                   + (1 - y_k) * np.log(1 - p_k + eps)))
        else:
            raise ValueError(f'unknown loss {loss}')
        # Brier skill score on the retained cases: escalating risky cases mechanically
        # lowers the raw Brier of a rare event (fewer positives remain), so the skill
        # relative to the retained base rate is the fair comparison across rankings.
        rate = float(y_k.mean())
        reference = rate * (1 - rate)
        skill = (1 - float(np.mean((p_k - y_k) ** 2)) / reference
                 if reference > 0 else float('nan'))
        points.append({
            'coverage': float(len(keep) / total),
            'escalation_rate': float(1 - len(keep) / total),
            'loss': value,
            'retained_claim_rate': rate,
            'brier_skill': skill,
            'auc': roc_auc(y_k, p_k),
        })
    cov = np.array([pt['coverage'] for pt in points])[::-1]
    los = np.array([pt['loss'] for pt in points])[::-1]
    aurc = float(np.sum(np.diff(cov) * (los[1:] + los[:-1]) / 2))
    return {'points': points, 'aurc': aurc}
