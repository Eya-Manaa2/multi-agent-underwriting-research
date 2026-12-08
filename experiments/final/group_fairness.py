"""Group fairness on the real hold-out, measured against the observed claim.

The mid-term report only gave a selection-rate parity. Because freMTPL2 does
carry the real claim outcome, three more informative views are possible:

* **flag rate** (demographic parity of adverse recommendations);
* **error rates of the flag against the observed claim** -- true-positive rate
  (claimants flagged) and false-positive rate (non-claimants flagged): an
  equalised-odds view *relative to the claim outcome*, not to an acceptance
  decision (which freMTPL2 does not contain);
* **calibration within groups** -- mean predicted probability vs observed claim
  rate: a group whose risk is over-predicted pays for it in surcharges.

Groups: driver age (<25, 25-64, >=65), bonus-malus (<=100 = no malus, >100) and
area (A-C vs D-F). Age and area are proxies examined for fairness; bonus-malus
is a regulated actuarial factor and is reported for transparency, not as a
protected attribute.

None of this is a legal discrimination test.
"""

from __future__ import annotations

import numpy as np

from experiments.baselines.baseline_b1_rules import RulesBaseline
from experiments.baselines.evaluation import ACCEPT_STANDARD, holdout_partition
from utils.actuarial_features import decision_from_probability

GROUPINGS = {
    'driver_age': lambda r: '<25' if r['driver_age'] < 25 else (
        '>=65' if r['driver_age'] >= 65 else '25-64'),
    'bonus_malus': lambda r: '>100 (malus)' if r['bonus_malus'] > 100 else '<=100',
    'area': lambda r: 'D-F (dense)' if r['area'] in ('D', 'E', 'F') else 'A-C',
}


def group_table(records, y, decisions, probabilities=None):
    y = np.asarray(y)
    flags = np.asarray([d != ACCEPT_STANDARD for d in decisions])
    out = {}
    for grouping, key in GROUPINGS.items():
        labels = np.asarray([key(r) for r in records])
        table = {}
        for group in sorted(set(labels)):
            m = labels == group
            yg, fg = y[m], flags[m]
            row = {
                'n': int(m.sum()),
                'observed_claim_rate': float(yg.mean()),
                'flag_rate': float(fg.mean()),
                'tpr_flag_given_claim': float(fg[yg == 1].mean()) if (yg == 1).any() else None,
                'fpr_flag_given_no_claim': float(fg[yg == 0].mean()) if (yg == 0).any() else None,
            }
            if probabilities is not None:
                pg = np.asarray(probabilities)[m]
                row['mean_predicted'] = float(pg.mean())
                row['calibration_gap'] = float(pg.mean() - yg.mean())
            table[group] = row
        rates = [v['flag_rate'] for v in table.values()]
        tprs = [v['tpr_flag_given_claim'] for v in table.values() if v['tpr_flag_given_claim'] is not None]
        fprs = [v['fpr_flag_given_no_claim'] for v in table.values() if v['fpr_flag_given_no_claim'] is not None]
        out[grouping] = {
            'groups': table,
            'flag_rate_ratio_min_max': (min(rates) / max(rates)) if max(rates) > 0 else None,
            'tpr_gap': (max(tprs) - min(tprs)) if tprs else None,
            'fpr_gap': (max(fprs) - min(fprs)) if fprs else None,
        }
    return out


def run(log=print):
    from agents.risk_agent import RiskAgent

    log('Équité par groupe (hold-out complet) ...')
    holdout = holdout_partition()
    test = holdout['test_indices']
    records = [holdout['records'][i] for i in test]
    y = holdout['targets'][test]
    prob = RiskAgent().model.predict_proba(holdout['features'][test])[:, 1]
    rules = RulesBaseline()
    return {
        'experiment': 'group_fairness',
        'note': ('Flag = any recommendation other than Accept_Standard. Error rates '
                 'are relative to the observed claim, not to an acceptance decision.'),
        'B1_rules': group_table(records, y, [rules.decide(r) for r in records]),
        'B2_ml': group_table(records, y,
                             [decision_from_probability(float(p)) for p in prob], prob),
    }
