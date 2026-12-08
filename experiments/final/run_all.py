"""Run every final experiment and write the results used in the final report.

    python -m experiments.final.run_all                 # everything except LLMs (~10-20 min)
    python -m experiments.final.run_all --with-llm      # + B3 and debate/vote (Ollama)
    python -m experiments.final.run_all --only benchmark,scenarios

Outputs (experiments/final/results/):
    benchmark.json, cases.csv, governance_scenarios.json, group_fairness.json,
    uncertainty_ensemble.json, explainability.json, collaboration_llm.json,
    RESULTS.md (human-readable summary, numbers ready for the report)
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS = PROJECT_ROOT / 'experiments' / 'final' / 'results'
STEPS = ('benchmark', 'scenarios', 'fairness', 'uncertainty', 'explainability',
         'collaboration')


def _to_jsonable(obj):
    import numpy as np

    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _save(name, payload):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f'{name}.json'
    path.write_text(json.dumps(_to_jsonable(payload), ensure_ascii=False, indent=2)
                    + '\n', encoding='utf-8')
    print(f'  -> {path.relative_to(PROJECT_ROOT)}')
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', default=','.join(STEPS[:-1]),
                        help=f'comma-separated steps among {STEPS}')
    parser.add_argument('--sample-size', type=int, default=2000,
                        help='fixed stratified sample shared by B1, B2 and B4')
    parser.add_argument('--n-boot', type=int, default=1000)
    parser.add_argument('--per-scenario', type=int, default=30)
    parser.add_argument('--replicas', type=int, default=5)
    parser.add_argument('--with-llm', action='store_true',
                        help='run B3 and the LLM collaboration schemes')
    parser.add_argument('--llm-sample', type=int, default=200, help='B3 sub-sample')
    parser.add_argument('--collab-sample', type=int, default=50,
                        help='cases for single agent / weighted vote / debate')
    parser.add_argument('--llm-rpm', type=int, default=0,
                        help='max LLM calls per minute (0 = no pacing, e.g. Ollama)')
    args = parser.parse_args(argv)

    steps = [s.strip() for s in args.only.split(',') if s.strip()]
    if args.with_llm and 'collaboration' not in steps:
        steps.append('collaboration')
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        parser.error(f'unknown step(s): {unknown}')

    meta = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'python': platform.python_version(), 'platform': platform.platform(),
        'arguments': vars(args),
    }
    started = time.perf_counter()

    if 'benchmark' in steps:
        print('\n=== Benchmark comparable B1-B4 ===')
        from experiments.final import benchmark
        RESULTS.mkdir(parents=True, exist_ok=True)
        result = benchmark.run(sample_size=args.sample_size, n_boot=args.n_boot,
                               with_llm=args.with_llm, llm_sample=args.llm_sample,
                               llm_calls_per_minute=args.llm_rpm,
                               cases_csv=RESULTS / 'cases.csv')
        _save('benchmark', {**meta, **result})

    if 'scenarios' in steps:
        print('\n=== Scénarios de gouvernance ===')
        from experiments.final import governance_scenarios
        _save('governance_scenarios',
              {**meta, **governance_scenarios.run(per_scenario=args.per_scenario)})

    if 'fairness' in steps:
        print('\n=== Équité par groupe ===')
        from experiments.final import group_fairness
        _save('group_fairness', {**meta, **group_fairness.run()})

    if 'uncertainty' in steps:
        print('\n=== Incertitude épistémique (ensemble bootstrap) ===')
        from experiments.final import uncertainty_ensemble
        _save('uncertainty_ensemble',
              {**meta, **uncertainty_ensemble.run(replicas=args.replicas)})

    if 'explainability' in steps:
        print('\n=== Explicabilité ===')
        from experiments.final import explainability
        _save('explainability', {**meta, **explainability.run()})

    if 'collaboration' in steps:
        print('\n=== Collaboration LLM (agent unique / vote pondéré / débat) ===')
        from experiments.collaboration import collaboration_schemes
        result = collaboration_schemes.run(
            sample_size=args.collab_sample, calls_per_minute=args.llm_rpm,
            allow_large=True)
        _save('collaboration_llm', {**meta, **result})

    from experiments.final.report_tables import write_results_markdown
    path = write_results_markdown(RESULTS)
    print(f'\nRésumé : {path.relative_to(PROJECT_ROOT)}')
    print(f'Durée totale : {(time.perf_counter() - started) / 60:.1f} min')


if __name__ == '__main__':
    main()
