"""Comparable B1-B4 benchmark with confidence intervals and paired tests.

Answers the mid-term remark "B1-B4 identiques, intervalles": every system is
scored on the *same* fixed stratified sample of the real freMTPL2 hold-out, and
B1/B2 are also reported on the full hold-out (135,603 policies) for context.

For each system: ROC-AUC, PR-AUC (95 % stratified bootstrap CI), adverse-flag
rate / precision / recall, and, for probabilistic systems, Brier score and the
probability ECE (quantile bins). Every system is compared with B2 (the ML model
alone) with a DeLong test on ROC-AUC, a paired bootstrap on PR-AUC and an exact
McNemar test on "the flag matches the observed claim".

B4 is run three ways on the same cases: ``sequential`` and ``parallel``
collaboration (automated decisions, so the score is comparable) and
``human_in_the_loop`` (the pilot's real mode: escalation and review metrics).

B3 (single LLM agent) is optional (``with_llm``) and runs on a nested stratified
sub-sample, because of the provider cost; its comparison with B2 is made on
that same sub-sample only.

freMTPL2 has no accept/reject ground truth: decision metrics are proxies against
the real observed claim outcome.
"""

from __future__ import annotations

import contextlib
import csv
import io
import time
from collections import Counter

import numpy as np

from experiments.baselines.baseline_b1_rules import RulesBaseline
from experiments.baselines.evaluation import (
    ACCEPT_STANDARD,
    RANDOM_STATE,
    holdout_partition,
    stratified_sample,
)
from experiments.final import stats
from utils.actuarial_features import decision_from_probability

DEFAULT_SAMPLE_SIZE = 1000
DEFAULT_LLM_SAMPLE = 200
DEFAULT_BOOT = 1000


def admissible_indices(indices, records):
    """Hold-out rows the intake agent accepts (pipeline refuses the others)."""
    from agents.intake_agent import IntakeAgent

    intake = IntakeAgent()
    keep = [int(i) for i in indices
            if intake.process({'application_id': 'chk', 'product_line': 'auto',
                               **records[int(i)]})['status'] == 'validated']
    return np.asarray(keep, dtype=int)


def _flags(decisions):
    return np.asarray([d != ACCEPT_STANDARD for d in decisions], dtype=bool)


def _system_block(y, scores, decisions, probabilistic, n_boot, seed):
    flags = _flags(decisions)
    block = {
        'n': int(len(y)),
        'claims': int(np.sum(y)),
        'roc_auc': stats.bootstrap_ci(stats.roc_auc, y, scores, n_boot, seed=seed),
        'pr_auc': stats.bootstrap_ci(stats.pr_auc, y, scores, n_boot, seed=seed),
        'flag_rate': float(flags.mean()),
        'flag_precision': stats.flag_precision(y, flags),
        'flag_recall': stats.flag_recall(y, flags),
        'decision_counts': dict(Counter(decisions)),
    }
    if probabilistic:
        block['brier'] = stats.brier(y, scores)
        ece, bins = stats.probability_ece(y, scores)
        block['probability_ece'] = ece
        block['calibration_bins'] = bins
    return block


def _comparison(y, scores_a, dec_a, scores_b, dec_b, n_boot, seed):
    correct_a = _flags(dec_a) == (np.asarray(y) == 1)
    correct_b = _flags(dec_b) == (np.asarray(y) == 1)
    return {
        'delong_roc_auc': stats.delong_test(y, scores_a, scores_b),
        'paired_bootstrap_pr_auc': stats.paired_bootstrap(
            stats.pr_auc, y, scores_a, scores_b, n_boot, seed=seed),
        'mcnemar_flag_correct': stats.mcnemar_exact(correct_a, correct_b),
        'decision_agreement': float(np.mean(
            [a == b for a, b in zip(dec_a, dec_b)])),
    }


def _b2_probabilities(features):
    from agents.risk_agent import RiskAgent  # heavy import kept local

    model = RiskAgent().model
    return model.predict_proba(features)[:, 1]


def _run_b4(records, positions, graph_mode, decision_mode):
    from orchestrator.langgraph_orchestrator import LangGraphOrchestrator

    orchestrator = LangGraphOrchestrator()
    decisions, scores, fairness_review, uncertainty_esc, complete = [], [], [], [], []
    started = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        for record, position in zip(records, positions):
            application = {'application_id': f'FINAL-{int(position)}',
                           'product_line': 'auto', **record}
            state = orchestrator.run_workflow(
                application, mode=graph_mode, decision_mode=decision_mode)
            result = state['decision_result']
            decisions.append(result['final_decision'])
            scores.append(float(result['final_risk_score']) / 100.0)
            fairness_review.append(bool(
                state.get('fairness_result', {}).get('review_required')))
            uncertainty_esc.append(bool(
                state.get('uncertainty_result', {}).get('escalation_recommended')))
            report = state.get('report_result') or {}
            complete.append(bool(report))
    elapsed = time.perf_counter() - started
    return {
        'decisions': decisions,
        'scores': np.asarray(scores, dtype=float),
        'fairness_review': np.asarray(fairness_review, dtype=bool),
        'uncertainty_escalation': np.asarray(uncertainty_esc, dtype=bool),
        'report_complete_rate': float(np.mean(complete)) if complete else None,
        'latency_seconds_per_case': elapsed / max(1, len(records)),
    }


def _run_b3(records, seed, runs, calls_per_minute):
    from experiments.baselines.baseline_b3_llm_agent import (
        GeoRiskTool,
        SingleLLMAgentBaseline,
        _majority,
    )

    agent = SingleLLMAgentBaseline()
    ready, detail = agent.probe()
    if not ready:
        return {'status': 'unavailable', 'reason': detail}
    tool = GeoRiskTool()
    interval = 60.0 / calls_per_minute if calls_per_minute else 0.0
    decisions_runs, risks_runs = [], []
    started = time.perf_counter()
    calls = 0
    invalid = 0
    try:
        for _ in range(runs):
            decisions, risks = [], []
            for record in records:
                if calls and interval:
                    time.sleep(interval)
                outcome = agent.complete_or_fallback(
                    agent._build_prompt(record, tool.risk_for(record['area'])))
                calls += 1
                invalid += int(not outcome.get('valid_output', True))
                decisions.append(outcome['decision'])
                risks.append(outcome['claim_risk'])
            decisions_runs.append(decisions)
            risks_runs.append(risks)
    except (ValueError, RuntimeError) as error:
        return {'status': 'error', 'reason': f'{error} ({calls} appels réussis)'}
    provider = agent.provider or agent._detect_provider()
    stability = float(np.mean([
        len({run[i] for run in decisions_runs}) == 1 for i in range(len(records))]))
    return {
        'status': 'ok',
        'provider': provider,
        'model': agent.model or agent._default_model(provider),
        'runs': runs,
        'llm_calls': calls + 1,
        'invalid_outputs': invalid,
        'invalid_output_rate': invalid / max(1, calls),
        'decision_stability': stability,
        'latency_seconds_per_case': (time.perf_counter() - started) / max(1, calls),
        'decisions': _majority(decisions_runs),
        'scores': np.mean(np.asarray(risks_runs, dtype=float), axis=0),
    }


def run(sample_size=DEFAULT_SAMPLE_SIZE, seed=RANDOM_STATE, n_boot=DEFAULT_BOOT,
        with_llm=False, llm_sample=DEFAULT_LLM_SAMPLE, llm_runs=1,
        llm_calls_per_minute=0, cases_csv=None, log=print):
    holdout = holdout_partition()
    targets = holdout['targets']
    test_idx = holdout['test_indices']
    features = holdout['features']
    records = holdout['records']
    rules = RulesBaseline()

    report = {
        'benchmark': 'freMTPL2freq hold-out (stratified 80/20, seed 42)',
        'target': 'real observed outcome: at least one claim',
        'seed': seed,
        'n_boot': n_boot,
        'full_holdout': {},
        'sample': {},
        'comparisons_vs_B2': {},
    }

    # ---------------- Full hold-out: B1 and B2 --------------------------- #
    log(f'[1/4] B1 + B2 sur le hold-out complet ({len(test_idx):,} polices) ...')
    y_full = targets[test_idx]
    test_records = [records[i] for i in test_idx]
    b1_scores_full = np.asarray([rules.score(r) for r in test_records])
    b1_dec_full = [rules.decide(r) for r in test_records]
    b2_prob_full = _b2_probabilities(features[test_idx])
    b2_dec_full = [decision_from_probability(float(p)) for p in b2_prob_full]
    boot_full = max(200, n_boot // 5)  # 135k cases: fewer resamples are enough
    report['full_holdout']['B1'] = _system_block(
        y_full, b1_scores_full, b1_dec_full, False, boot_full, seed)
    report['full_holdout']['B2'] = _system_block(
        y_full, b2_prob_full, b2_dec_full, True, boot_full, seed)
    report['full_holdout']['B1_vs_B2'] = _comparison(
        y_full, b1_scores_full, b1_dec_full, b2_prob_full, b2_dec_full, boot_full, seed)

    # ---------------- Fixed sample: B1, B2, B4 x3 ------------------------ #
    admissible = admissible_indices(test_idx, records)
    report['intake'] = {
        'holdout_size': int(len(test_idx)),
        'admissible': int(len(admissible)),
        'refused_by_intake': int(len(test_idx) - len(admissible)),
        'note': ('Rows outside the intake bounds are refused by the pipeline '
                 '(fail-closed) and excluded from the shared sample for every system.'),
    }
    sample = stratified_sample(admissible, targets, sample_size, seed)
    position = {int(i): k for k, i in enumerate(test_idx)}
    y = targets[sample]
    sample_records = [records[i] for i in sample]
    report['sample_definition'] = {
        'size': int(len(sample)), 'claims': int(y.sum()), 'seed': seed,
        'method': 'stratified on the claim indicator, drawn from the hold-out'}

    systems = {
        'B1_rules': (np.asarray([rules.score(r) for r in sample_records]),
                     [rules.decide(r) for r in sample_records], False),
    }
    b2_prob = b2_prob_full[[position[int(i)] for i in sample]]
    systems['B2_ml'] = (b2_prob, [decision_from_probability(float(p)) for p in b2_prob],
                        True)

    b4_runs = {}
    for name, graph_mode, decision_mode in (
        ('B4_sequential', 'sequential', 'automated'),
        ('B4_parallel', 'parallel', 'automated'),
        ('B4_hitl', 'sequential', 'human_in_the_loop'),
    ):
        log(f'[2/4] {name} sur {len(sample)} dossiers ...')
        out = _run_b4(sample_records, sample, graph_mode, decision_mode)
        b4_runs[name] = out
        systems[name] = (out['scores'], out['decisions'], False)

    for name, (scores, decisions, probabilistic) in systems.items():
        report['sample'][name] = _system_block(y, scores, decisions, probabilistic,
                                               n_boot, seed)
        if name in b4_runs:
            out = b4_runs[name]
            report['sample'][name].update({
                'latency_seconds_per_case': out['latency_seconds_per_case'],
                'report_complete_rate': out['report_complete_rate'],
                'fairness_review_rate': float(out['fairness_review'].mean()),
                'uncertainty_escalation_rate': float(out['uncertainty_escalation'].mean()),
            })
    hitl = b4_runs['B4_hitl']['decisions']
    auto = b4_runs['B4_sequential']['decisions']
    report['sample']['B4_hitl']['governance'] = {
        'escalation_rate': float(np.mean([d == 'Escalate_to_Human' for d in hitl])),
        'automated_reject_count_in_hitl': int(sum(d == 'Reject' for d in hitl)),
        'rejects_routed_to_human': (
            float(np.mean([h == 'Escalate_to_Human'
                           for a, h in zip(auto, hitl) if a == 'Reject']))
            if 'Reject' in auto else None),
        'claim_rate_among_escalated': (
            float(np.mean(y[[d == 'Escalate_to_Human' for d in hitl]]))
            if 'Escalate_to_Human' in hitl else None),
        'claim_rate_among_not_escalated': float(np.mean(
            y[[d != 'Escalate_to_Human' for d in hitl]])),
    }

    b2_scores, b2_dec, _ = systems['B2_ml']
    for name, (scores, decisions, _) in systems.items():
        if name == 'B2_ml':
            continue
        report['comparisons_vs_B2'][name] = _comparison(
            y, scores, decisions, b2_scores, b2_dec, n_boot, seed)

    # ---------------- Optional B3 (nested sub-sample) -------------------- #
    b3 = None
    if with_llm:
        sub = stratified_sample(sample, targets, llm_sample, seed)
        sub_pos = [int(np.flatnonzero(sample == i)[0]) for i in sub]
        log(f'[3/4] B3 (agent LLM unique) sur {len(sub)} dossiers x {llm_runs} run(s) ...')
        b3 = _run_b3([records[i] for i in sub], seed, llm_runs, llm_calls_per_minute)
        if b3['status'] == 'ok':
            y_sub = targets[sub]
            report['sample']['B3_llm'] = {
                **_system_block(y_sub, b3['scores'], b3['decisions'], True, n_boot, seed),
                **{k: b3[k] for k in ('provider', 'model', 'runs', 'llm_calls',
                                      'decision_stability', 'latency_seconds_per_case',
                                      'invalid_outputs', 'invalid_output_rate')},
                'subsample_size': int(len(sub)),
            }
            b2_sub = b2_scores[sub_pos]
            b2_sub_dec = [b2_dec[k] for k in sub_pos]
            report['comparisons_vs_B2']['B3_llm (sous-échantillon)'] = _comparison(
                y_sub, b3['scores'], b3['decisions'], b2_sub, b2_sub_dec, n_boot, seed)
        else:
            report['sample']['B3_llm'] = {k: b3[k] for k in ('status', 'reason')}
    else:
        report['sample']['B3_llm'] = {'status': 'not_requested'}

    # ---------------- Per-case export ------------------------------------ #
    if cases_csv is not None:
        log('[4/4] Export des prédictions par dossier ...')
        with open(cases_csv, 'w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            header = ['row', 'claim'] + list(sample_records[0].keys())
            for name in systems:
                header += [f'{name}_score', f'{name}_decision']
            writer.writerow(header)
            for k, i in enumerate(sample):
                row = [int(i), int(y[k])] + list(sample_records[k].values())
                for name, (scores, decisions, _) in systems.items():
                    row += [float(scores[k]), decisions[k]]
                writer.writerow(row)
    return report
