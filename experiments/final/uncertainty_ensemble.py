"""Epistemic uncertainty and risk-coverage curves (hypothesis H2).

The uncertainty agent uses the normalised binary entropy of the claim
probability. With a ~5 % base rate the entropy is a monotone function of p on
the relevant range, so "uncertain" is in practice "risky": it does not tell how
much the *model* can be trusted on a case.

This experiment adds an epistemic signal: K bootstrap replicas of the shipped
XGBoost configuration are trained on the training partition only, and the
standard deviation of their predictions on each hold-out case measures how much
the estimate depends on the training sample. Three escalation rankings are then
compared on the hold-out with a risk-coverage curve:

* ``entropy``         the current uncertainty agent;
* ``ensemble_std``    epistemic disagreement of the K replicas;
* ``random``          reference.

Loss on retained cases: Brier skill score relative to the retained claim rate
(escalating risky cases mechanically lowers the raw Brier of a rare event, so
the raw Brier would flatter the entropy ranking).
"""

from __future__ import annotations

import numpy as np

from experiments.baselines.evaluation import RANDOM_STATE, holdout_partition
from experiments.final import stats

DEFAULT_REPLICAS = 5
DEFAULT_EVAL_SIZE = 30000


def _entropy(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def run(replicas=DEFAULT_REPLICAS, eval_size=DEFAULT_EVAL_SIZE, seed=RANDOM_STATE,
        log=print):
    from xgboost import XGBClassifier

    from agents.risk_agent import RiskAgent

    holdout = holdout_partition()
    x, y = holdout['features'], holdout['targets']
    train, test = holdout['train_indices'], holdout['test_indices']
    rng = np.random.RandomState(seed)
    if eval_size and eval_size < len(test):
        test = np.sort(rng.choice(test, eval_size, replace=False))

    shipped = RiskAgent().model.predict_proba(x[test])[:, 1]
    predictions = []
    for k in range(replicas):
        log(f'  réplique bootstrap {k + 1}/{replicas} ...')
        boot = rng.choice(train, len(train), replace=True)
        model = XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.8,
            colsample_bytree=0.8, objective='binary:logistic', eval_metric='logloss',
            tree_method='hist', random_state=seed + k + 1, n_jobs=-1)
        model.fit(x[boot], y[boot])
        predictions.append(model.predict_proba(x[test])[:, 1])
    predictions = np.asarray(predictions)
    ensemble_mean = predictions.mean(axis=0)
    ensemble_std = predictions.std(axis=0)
    y_test = y[test]

    rankings = {
        'entropy': _entropy(shipped),
        'ensemble_std': ensemble_std,
        'relative_ensemble_std': ensemble_std / np.maximum(ensemble_mean, 1e-6),
        'random': rng.rand(len(test)),
    }
    curves = {name: stats.risk_coverage(y_test, shipped, u) for name, u in rankings.items()}
    for name, curve in curves.items():
        skills = np.array([pt['brier_skill'] for pt in curve['points']])
        cov = np.array([pt['coverage'] for pt in curve['points']])
        curve['mean_brier_skill'] = float(np.nanmean(skills))
        # Skill at the agent's operating point (share escalated by entropy >= 0.5)
        curve['coverage_grid'] = cov.tolist()

    agent_escalated = rankings['entropy'] >= 0.5
    corr = float(np.corrcoef(rankings['entropy'], shipped)[0, 1])
    corr_std = float(np.corrcoef(ensemble_std, shipped)[0, 1])
    return {
        'experiment': 'uncertainty_ensemble',
        'replicas': replicas,
        'eval_size': int(len(test)),
        'shipped_model': {
            'roc_auc': stats.roc_auc(y_test, shipped),
            'brier': stats.brier(y_test, shipped),
            'probability_ece': stats.probability_ece(y_test, shipped)[0],
        },
        'ensemble_mean': {
            'roc_auc': stats.roc_auc(y_test, ensemble_mean),
            'brier': stats.brier(y_test, ensemble_mean),
        },
        'entropy_vs_probability_correlation': corr,
        'ensemble_std_vs_probability_correlation': corr_std,
        'agent_threshold': {
            'escalation_rate_entropy_ge_0_5': float(agent_escalated.mean()),
            'claim_rate_escalated': float(y_test[agent_escalated].mean())
            if agent_escalated.any() else None,
            'claim_rate_kept': float(y_test[~agent_escalated].mean()),
        },
        'ensemble_std_quantiles': {
            q: float(np.quantile(ensemble_std, q)) for q in (0.5, 0.9, 0.99)},
        'risk_coverage': curves,
    }
