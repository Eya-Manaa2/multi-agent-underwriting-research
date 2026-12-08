"""Render the final JSON results as Markdown tables (RESULTS.md)."""

from __future__ import annotations

import json
from pathlib import Path


def _load(directory, name):
    path = Path(directory) / f'{name}.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def _f(value, digits=3):
    if value is None:
        return '—'
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def _ci(block):
    if not isinstance(block, dict) or block.get('value') is None:
        return '—'
    if block.get('ci_low') is None:
        return _f(block['value'])
    return f"{block['value']:.3f} [{block['ci_low']:.3f} ; {block['ci_high']:.3f}]"


def _pct(value):
    return '—' if value is None else f'{100 * value:.1f} %'


def write_results_markdown(directory) -> Path:
    directory = Path(directory)
    lines = ['# Résultats finaux — système multi-agents de souscription', '',
             'Généré par `python -m experiments.final.run_all`. Cible : survenance '
             'd’au moins un sinistre (freMTPL2, hold-out stratifié 80/20, graine 42). '
             'Intervalles : bootstrap stratifié à 95 %.', '']

    bench = _load(directory, 'benchmark')
    if bench:
        lines += ['## 1. Benchmark comparable B1–B4', '']
        sd = bench.get('sample_definition', {})
        lines += [f"Échantillon commun : {sd.get('size')} dossiers ({sd.get('claims')} "
                  'avec sinistre), tirés une seule fois.', '']
        lines += ['| Système | ROC-AUC [IC 95 %] | PR-AUC [IC 95 %] | Taux de signalement | '
                  'Précision | Rappel | Brier | ECE (proba) |',
                  '|---|---|---|---|---|---|---|---|']
        for name, b in bench['sample'].items():
            if 'roc_auc' not in b:
                lines.append(f"| {name} | {b.get('status')} : {b.get('reason', '')} "
                             '| | | | | | |')
                continue
            label = name + (f" (n={b['subsample_size']})" if b.get('subsample_size') else '')
            lines.append(
                f"| {label} | {_ci(b['roc_auc'])} | {_ci(b['pr_auc'])} | "
                f"{_pct(b['flag_rate'])} | {_f(b['flag_precision'])} | "
                f"{_f(b['flag_recall'])} | {_f(b.get('brier'), 4)} | "
                f"{_f(b.get('probability_ece'), 4)} |")
        lines += ['', '**Tests appariés contre B2 (modèle seul)**', '',
                  '| Système | ΔROC-AUC (DeLong p) | ΔPR-AUC [IC] (p) | McNemar p | '
                  'Accord des décisions |', '|---|---|---|---|---|']
        for name, c in bench['comparisons_vs_B2'].items():
            d, pb, mc = (c['delong_roc_auc'], c['paired_bootstrap_pr_auc'],
                         c['mcnemar_flag_correct'])
            pr = (f"{pb['difference']:+.3f} [{_f(pb['ci_low'])} ; {_f(pb['ci_high'])}] "
                  f"(p={_f(pb['p_value'])})")
            lines.append(f"| {name} | {d['difference']:+.3f} (p={_f(d['p_value'])}) | "
                         f"{pr} | {_f(mc['p_value'])} | {_pct(c['decision_agreement'])} |")
        full = bench.get('full_holdout', {})
        if full:
            lines += ['', f"**Hold-out complet** ({full['B2']['n']:,} polices) : "
                      f"B1 ROC-AUC {_ci(full['B1']['roc_auc'])} ; "
                      f"B2 ROC-AUC {_ci(full['B2']['roc_auc'])}, PR-AUC "
                      f"{_ci(full['B2']['pr_auc'])}, Brier {_f(full['B2'].get('brier'), 4)}, "
                      f"ECE probabiliste {_f(full['B2'].get('probability_ece'), 4)}."]
        gov = bench['sample'].get('B4_hitl', {}).get('governance')
        if gov:
            hitl = bench['sample']['B4_hitl']
            lines += ['', '**Mode pilote (revue humaine)** : '
                      f"taux d’escalade {_pct(gov['escalation_rate'])}, "
                      f"refus automatiques {gov['automated_reject_count_in_hitl']}, "
                      f"refus transmis à un humain {_pct(gov['rejects_routed_to_human'])}, "
                      f"taux de sinistre parmi les escaladés {_pct(gov['claim_rate_among_escalated'])} "
                      f"vs non escaladés {_pct(gov['claim_rate_among_not_escalated'])}, "
                      f"revue équité demandée {_pct(hitl.get('fairness_review_rate'))}, "
                      f"latence {_f(1000 * hitl.get('latency_seconds_per_case', 0), 1)} ms/dossier."]
        lines.append('')

    scen = _load(directory, 'governance_scenarios')
    if scen:
        lines += ['## 2. Scénarios de gouvernance (comportement attendu fixé a priori)', '',
                  '| Scénario | n | B2 modèle seul | B4 automatisé | B4 pilote (HITL) |',
                  '|---|---|---|---|---|']
        for code, s in scen['summary'].items():
            if not s.get('n'):
                continue
            lines.append(f"| {code} — {s['description']} | {s['n']} | {_pct(s['B2_ml'])} | "
                         f"{_pct(s['B4_automated'])} | {_pct(s['B4_hitl'])} |")
        o = scen['overall_conformity']
        lines += [f"| **Conformité moyenne** | | **{_pct(o['B2_ml'])}** | "
                  f"**{_pct(o['B4_automated'])}** | **{_pct(o['B4_hitl'])}** |", '']

    fair = _load(directory, 'group_fairness')
    if fair:
        lines += ['## 3. Équité par groupe (B2, hold-out complet)', '',
                  '| Groupe | n | Sinistres observés | Proba moyenne prédite | Écart de calibration | '
                  'Taux de signalement | TPR | FPR |', '|---|---|---|---|---|---|---|---|']
        for grouping, g in fair['B2_ml'].items():
            for group, r in g['groups'].items():
                lines.append(
                    f"| {grouping} {group} | {r['n']:,} | {_pct(r['observed_claim_rate'])} | "
                    f"{_pct(r.get('mean_predicted'))} | {_f(r.get('calibration_gap'), 4)} | "
                    f"{_pct(r['flag_rate'])} | {_f(r['tpr_flag_given_claim'])} | "
                    f"{_f(r['fpr_flag_given_no_claim'])} |")
        lines += ['', 'Ratio min/max des taux de signalement — ' + ', '.join(
            f"{k} : {_f(v['flag_rate_ratio_min_max'])} (écart TPR {_f(v['tpr_gap'])}, "
            f"écart FPR {_f(v['fpr_gap'])})" for k, v in fair['B2_ml'].items()), '']

    unc = _load(directory, 'uncertainty_ensemble')
    if unc:
        lines += ['## 4. Incertitude (H2)', '',
                  f"Corrélation entropie / probabilité : "
                  f"{_f(unc['entropy_vs_probability_correlation'])} ; écart-type de "
                  f"l’ensemble / probabilité : {_f(unc['ensemble_std_vs_probability_correlation'])}. "
                  f"Seuil de l’agent (entropie ≥ 0,5) : "
                  f"{_pct(unc['agent_threshold']['escalation_rate_entropy_ge_0_5'])} escaladés.", '',
                  '| Classement d’escalade | AURC (Brier, ↓) | Skill de Brier moyen (↑) |',
                  '|---|---|---|']
        for name, c in unc['risk_coverage'].items():
            lines.append(f"| {name} | {_f(c['aurc'], 5)} | {_f(c['mean_brier_skill'], 4)} |")
        lines.append('')

    exp = _load(directory, 'explainability')
    if exp:
        imp = ', '.join(f"{k} {v:.3f}" for k, v in exp['global_mean_abs_shap'].items())
        cf = exp['counterfactual']
        lines += ['## 5. Explicabilité (H4, partie quantitative)', '',
                  f"- Fidélité (écart max SHAP vs marge du modèle) : "
                  f"{exp['fidelity_max_abs_gap']:.2e}",
                  f"- Importance globale (|SHAP| moyen, log-odds) : {imp}",
                  f"- Stabilité (densité ±5 %) : Spearman moyen "
                  f"{_f(exp['stability_density_5pct']['mean_spearman'])}, facteur principal "
                  f"inchangé {_pct(exp['stability_density_5pct']['top1_unchanged_rate'])}",
                  f"- Contrefactuel bonus-malus disponible pour {_pct(cf['coverage'])} des "
                  f"recommandations défavorables (baisse médiane "
                  f"{_f(cf['median_bonus_malus_decrease'], 0)} points)", '']

    col = _load(directory, 'collaboration_llm')
    if col:
        lines += ['## 6. Schémas de collaboration (H1)', '',
                  f"Échantillon : {col.get('sample_size')} dossiers ; fournisseur : "
                  f"{col.get('provider', '—')} / {col.get('model', '—')}.", '',
                  '| Schéma | Statut | ROC-AUC | Taux de signalement | Rappel | Latence (s/dossier) |',
                  '|---|---|---|---|---|---|']
        for name, s in col['schemes'].items():
            if s.get('status') in ('unavailable', 'refused'):
                lines.append(f"| {name} | {s['status']} | | | | |")
                continue
            lines.append(f"| {name} | ok | {_f(s.get('roc_auc'))} | {_pct(s.get('flagged_rate'))} | "
                         f"{_f(s.get('flag_recall'))} | {_f(s.get('latency_seconds_per_case'), 2)} |")
        lines.append('')

    path = directory / 'RESULTS.md'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path
