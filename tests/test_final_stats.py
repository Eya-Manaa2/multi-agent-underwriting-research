"""Unit tests for the final-evaluation statistics (no xgboost / langgraph needed)."""

import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from experiments.final import stats


class FinalStatsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        self.y = (rng.rand(2000) < 0.1).astype(int)
        self.good = self.y * 0.6 + rng.rand(2000) * 0.7
        self.bad = self.y * 0.1 + rng.rand(2000)

    def test_delong_matches_sklearn_auc(self):
        result = stats.delong_test(self.y, self.good, self.bad)
        self.assertAlmostEqual(result['auc_a'], roc_auc_score(self.y, self.good), 9)
        self.assertAlmostEqual(result['auc_b'], roc_auc_score(self.y, self.bad), 9)
        self.assertLess(result['p_value'], 1e-6)

    def test_delong_identical_scores(self):
        result = stats.delong_test(self.y, self.good, self.good)
        self.assertEqual(result['difference'], 0.0)
        self.assertEqual(result['p_value'], 1.0)

    def test_bootstrap_ci_contains_point(self):
        ci = stats.bootstrap_ci(stats.roc_auc, self.y, self.good, n_boot=200)
        self.assertLessEqual(ci['ci_low'], ci['value'])
        self.assertGreaterEqual(ci['ci_high'], ci['value'])

    def test_paired_bootstrap_detects_difference(self):
        res = stats.paired_bootstrap(stats.roc_auc, self.y, self.good, self.bad,
                                     n_boot=200)
        self.assertGreater(res['ci_low'], 0)
        self.assertLess(res['p_value'], 0.05)

    def test_mcnemar(self):
        a = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
        b = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        res = stats.mcnemar_exact(a, b)
        self.assertEqual(res['a_only_correct'], 8)
        self.assertLess(res['p_value'], 0.01)
        self.assertEqual(stats.mcnemar_exact(a, a)['p_value'], 1.0)

    def test_probability_ece_perfect_calibration(self):
        rng = np.random.RandomState(1)
        p = rng.rand(50000) * 0.3
        y = (rng.rand(50000) < p).astype(int)
        ece, bins = stats.probability_ece(y, p)
        self.assertLess(ece, 0.01)
        self.assertEqual(sum(b['count'] for b in bins), 50000)

    def test_risk_coverage_shape(self):
        p = np.clip(self.good, 0, 1)
        curve = stats.risk_coverage(self.y, p, -p, n_points=10)
        self.assertEqual(len(curve['points']), 10)
        self.assertAlmostEqual(curve['points'][0]['coverage'], 1.0)
        self.assertIn('brier_skill', curve['points'][0])
        self.assertGreaterEqual(curve['aurc'], 0)


if __name__ == '__main__':
    unittest.main()
