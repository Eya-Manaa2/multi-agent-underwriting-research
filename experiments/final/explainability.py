"""Explainability evaluation (hypothesis H4, quantitative part).

* **Global importance**: mean |TreeSHAP| per feature on a hold-out sample.
* **Fidelity**: TreeSHAP contributions + bias must sum to the model margin
  (local accuracy). Reported as the max absolute gap; ~1e-6 means the
  explanation shown to the underwriter is exactly the model's reasoning.
* **Stability**: rank agreement (Spearman) of the per-case top factors under
  a small perturbation of density (+/-5 %), a variable with no actuarial
  meaning at that scale.
* **Counterfactual coverage**: share of adverse recommendations for which a
  bonus-malus counterfactual exists, and its median size.

The human-evaluation part of H4 (usefulness judged by underwriters) is out of
reach without a panel; it is listed as a limitation, not estimated.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from experiments.baselines.evaluation import RANDOM_STATE, holdout_partition, stratified_sample
from utils.actuarial_features import CLASS_LABELS, FEATURE_NAMES, decision_from_probability

DEFAULT_SIZE = 2000


def run(size=DEFAULT_SIZE, seed=RANDOM_STATE, log=print):
    from agents.risk_agent import RiskAgent

    log('Explicabilité (TreeSHAP exact) ...')
    agent = RiskAgent()
    holdout = holdout_partition()
    sample = stratified_sample(holdout['test_indices'], holdout['targets'], size, seed)
    x = holdout['features'][sample]

    contributions = agent.feature_contributions(x)
    margin = agent.model.get_booster().predict(
        __import__('xgboost').DMatrix(x), output_margin=True)
    fidelity_gap = float(np.max(np.abs(contributions.sum(axis=1) - margin)))

    shap_values = contributions[:, :-1]
    importance = dict(zip(FEATURE_NAMES, np.abs(shap_values).mean(axis=0).tolist()))
    signed = dict(zip(FEATURE_NAMES, shap_values.mean(axis=0).tolist()))

    perturbed = x.copy()
    density_col = FEATURE_NAMES.index('density')
    rng = np.random.RandomState(seed)
    perturbed[:, density_col] *= 1 + rng.uniform(-0.05, 0.05, len(x))
    contrib_p = agent.feature_contributions(perturbed)[:, :-1]
    rhos, top1 = [], []
    for a, b in zip(shap_values, contrib_p):
        rho = spearmanr(np.abs(a), np.abs(b)).correlation
        rhos.append(rho if np.isfinite(rho) else 1.0)
        top1.append(int(np.argmax(np.abs(a)) == np.argmax(np.abs(b))))

    probabilities = agent.model.predict_proba(x)[:, 1]
    adverse, found, sizes = 0, 0, []
    for position, p in zip(sample, probabilities):
        decision = decision_from_probability(float(p))
        if decision == CLASS_LABELS[0]:
            continue
        adverse += 1
        cf = agent.counterfactual(holdout['records'][position], decision)
        if cf:
            found += 1
            sizes.append(cf['from'] - cf['to'])

    return {
        'experiment': 'explainability',
        'sample_size': int(len(sample)),
        'method': 'TreeSHAP exact (xgboost pred_contribs), log-odds',
        'fidelity_max_abs_gap': fidelity_gap,
        'global_mean_abs_shap': dict(sorted(importance.items(), key=lambda kv: -kv[1])),
        'global_mean_signed_shap': signed,
        'stability_density_5pct': {
            'mean_spearman': float(np.mean(rhos)),
            'top1_unchanged_rate': float(np.mean(top1)),
        },
        'counterfactual': {
            'adverse_cases': adverse,
            'with_bonus_malus_counterfactual': found,
            'coverage': found / adverse if adverse else None,
            'median_bonus_malus_decrease': float(np.median(sizes)) if sizes else None,
        },
    }
