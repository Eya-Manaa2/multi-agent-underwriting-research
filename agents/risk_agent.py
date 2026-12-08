"""Risk Agent: real freMTPL2 claim-occurrence model.

Loads the model trained on 678,013 real public French motor policies
(``experiments/real_data/train_fremtpl2_model.py``) and turns a validated
application into a predicted claim probability. The probability is mapped onto the
pilot recommendation vocabulary through the documented business thresholds, so the
encoding can never drift from training (both use ``utils.actuarial_features``).
"""

import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from agents.intake_agent import IntakeAgent
from utils.actuarial_features import (
    CLASS_LABELS,
    FEATURE_NAMES,
    REVIEW_THRESHOLD,
    SURCHARGE_THRESHOLD,
    decision_from_probability,
    feature_vector,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT / 'models' / 'fremtpl2_underwriting_model.json'
FREQUENCY_MODEL_FILE = ROOT / 'models' / 'fremtpl2_frequency_model.json'
SEVERITY_MODEL_FILE = ROOT / 'models' / 'fremtpl2_severity_model.json'
PRICING_POLICY_FILE = ROOT / 'data' / 'underwriting' / 'pricing_policy_v1.json'
FEATURE_LABELS_FR = {
    'driver_age': 'Âge du conducteur',
    'bonus_malus': 'Coefficient bonus-malus',
    'vehicle_age': 'Âge du véhicule',
    'vehicle_power': 'Puissance du véhicule',
    'vehicle_gas': 'Carburant',
    'density': 'Densité de la commune',
    'area': 'Zone géographique',
}
NEGATIVE_LABEL = 'no_claim'
POSITIVE_LABEL = 'claim_occurred'


class RiskAgent:
    """Evaluates risk using the trained ML model"""

    def __init__(self):
        self.model = None
        self.feature_names = FEATURE_NAMES
        self._load_model()
        self._pricing = None  # loaded lazily (frequency, severity, policy)

    def _load_model(self):
        """Load the trained XGBoost claim model."""
        if not MODEL_FILE.is_file():
            raise FileNotFoundError(f'Trained model not found: {MODEL_FILE}')

        self.model = xgb.XGBClassifier()
        self.model.load_model(str(MODEL_FILE))
        if self.model.n_features_in_ != len(FEATURE_NAMES):
            raise ValueError(
                f'Model expects {self.model.n_features_in_} features; '
                f'the application pipeline provides {len(FEATURE_NAMES)}'
            )

    # ------------------------------------------------------------------ #
    # Pricing: annual pure premium = expected frequency x expected severity
    # ------------------------------------------------------------------ #
    def _load_pricing(self):
        if self._pricing is None:
            frequency = xgb.XGBRegressor()
            frequency.load_model(str(FREQUENCY_MODEL_FILE))
            severity = xgb.XGBRegressor()
            severity.load_model(str(SEVERITY_MODEL_FILE))
            policy = json.loads(PRICING_POLICY_FILE.read_text(encoding='utf-8'))
            self._pricing = (frequency, severity, policy)
        return self._pricing

    def price(self, features) -> dict:
        """Pure and technical premium for one year of exposure (EUR).

        Frequency: Poisson-objective XGBoost trained with log(exposure) as offset,
        so a zero margin offset = one policy-year. Severity: Gamma-objective
        XGBoost on observed claim amounts. Never blocks the risk evaluation.
        """
        try:
            frequency, severity, policy = self._load_pricing()
            x = np.asarray(features, dtype=np.float32)
            expected_claims = float(max(frequency.predict(x, base_margin=np.zeros(len(x)))[0], 0.0))
            expected_cost = float(max(severity.predict(x)[0], 1e-6))
        except Exception as error:  # pragma: no cover - defensive
            return {'status': f'unavailable ({type(error).__name__})'}
        params = policy.get('parameters', {})
        thresholds = policy.get('calibrated_thresholds', {})
        loss_ratio = float(params.get('target_loss_ratio', 0.7))
        pure = expected_claims * expected_cost
        surcharge_at = float(thresholds.get('surcharge_threshold_eur', 0))
        reject_at = float(thresholds.get('reject_threshold_eur', float('inf')))
        economic = (CLASS_LABELS[2] if pure >= reject_at else
                    CLASS_LABELS[1] if pure >= surcharge_at else CLASS_LABELS[0])
        return {
            'status': 'ok',
            'currency': policy.get('currency', 'EUR'),
            'policy': f"{policy.get('policy_id')} v{policy.get('version')}",
            'expected_claims_per_year': expected_claims,
            'expected_cost_per_claim_eur': expected_cost,
            'pure_premium_eur': pure,
            'target_loss_ratio': loss_ratio,
            'technical_premium_eur': pure / loss_ratio,
            'baseline_pure_premium_eur': thresholds.get('baseline_pure_premium_eur'),
            'economic_recommendation': economic,
        }

    # ------------------------------------------------------------------ #
    # Explainability: exact TreeSHAP contributions + simple counterfactual
    # ------------------------------------------------------------------ #
    def feature_contributions(self, features) -> np.ndarray:
        """Exact TreeSHAP contributions (log-odds), last column = bias.

        Computed natively by XGBoost (``pred_contribs=True``), so the
        contributions sum exactly to the model margin (local accuracy): the
        explanation is faithful to the model by construction.
        """
        booster = self.model.get_booster()
        matrix = xgb.DMatrix(np.asarray(features, dtype=np.float32))
        return booster.predict(matrix, pred_contribs=True)

    def counterfactual(self, application, decision):
        """Smallest bonus-malus decrease that moves the case to a lower band.

        Only the bonus-malus coefficient is searched: age, area and density are
        not actionable (and age/area are fairness proxies), so a counterfactual on
        them would be neither useful nor appropriate. Returns ``None`` when the
        case is already in the most favourable band or no change suffices.
        """
        if decision == CLASS_LABELS[0]:
            return None
        current = float(application['bonus_malus'])
        if current <= 50.0:
            return None
        candidates = [float(v) for v in np.arange(current - 5, 49.0, -5.0) if v >= 50.0]
        if not candidates or candidates[-1] > 50.0:
            candidates.append(50.0)
        rows = []
        for value in candidates:
            changed = dict(application)
            changed['bonus_malus'] = float(value)
            rows.append(feature_vector(changed))
        probabilities = self.model.predict_proba(np.asarray(rows, dtype=np.float32))[:, 1]
        rank = {label: position for position, label in enumerate(CLASS_LABELS)}
        for value, probability in zip(candidates, probabilities):
            new_decision = decision_from_probability(float(probability))
            if rank[new_decision] < rank[decision]:
                return {
                    'feature': 'bonus_malus',
                    'from': current,
                    'to': float(value),
                    'new_decision': new_decision,
                    'new_claim_probability': float(probability),
                }
        return None

    def explain(self, features, application, decision) -> dict:
        """Explanation block; never blocks the risk evaluation if it fails."""
        try:
            contributions = self.feature_contributions(features)[0]
        except Exception as error:  # pragma: no cover - defensive
            return {'explanation_status': f'unavailable ({type(error).__name__})'}
        per_feature = {
            name: float(value)
            for name, value in zip(self.feature_names, contributions[:-1])
        }
        ranked = sorted(per_feature.items(), key=lambda item: -abs(item[1]))
        factors = []
        for name, value in ranked[:3]:
            label = FEATURE_LABELS_FR.get(name, name)
            direction = 'augmente' if value > 0 else 'diminue'
            factors.append(
                f"{label} = {application.get(name)} : {direction} le risque "
                f"({value:+.3f} log-odds)"
            )
        try:
            counterfactual = self.counterfactual(application, decision)
        except Exception:  # pragma: no cover - defensive
            counterfactual = None
        return {
            'explanation_status': 'ok',
            'explanation_method': 'TreeSHAP exact (xgboost pred_contribs)',
            'feature_contributions': per_feature,
            'base_value_log_odds': float(contributions[-1]),
            'risk_factors': factors,
            'counterfactual': counterfactual,
        }

    @staticmethod
    def _risk_score(probability: float) -> float:
        """Map the real claim probability onto a 0-100 index aligned with the bands."""
        if probability >= REVIEW_THRESHOLD:
            return 70 + (probability - REVIEW_THRESHOLD) / (1 - REVIEW_THRESHOLD) * 30
        if probability >= SURCHARGE_THRESHOLD:
            return (
                40
                + (probability - SURCHARGE_THRESHOLD)
                / (REVIEW_THRESHOLD - SURCHARGE_THRESHOLD)
                * 30
            )
        return probability / SURCHARGE_THRESHOLD * 40

    def process(self, application, intake_result, customer_result):
        """Evaluate risk using the real claim-probability model."""
        validation = IntakeAgent().process(application)
        if validation['status'] != 'validated':
            raise ValueError(
                'Risk evaluation requires a valid application: '
                + '; '.join(validation['errors'])
            )

        features = np.asarray([feature_vector(application)], dtype=np.float32)
        probability = float(self.model.predict_proba(features)[0][1])
        decision = decision_from_probability(probability)
        confidence = max(probability, 1 - probability)
        explanation = self.explain(features, application, decision)
        pricing = self.price(features)

        return {
            **explanation,
            'pricing': pricing,
            'agent': 'Risk',
            'decision': decision,
            'risk_score': float(self._risk_score(probability)),
            'confidence': confidence,
            'claim_probability': probability,
            'ml_probabilities': {
                NEGATIVE_LABEL: 1 - probability,
                POSITIVE_LABEL: probability,
            },
        }
