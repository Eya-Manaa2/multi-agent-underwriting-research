"""Structured reading of the pieces and its effect on the decision."""

import contextlib
import io
import unittest
from datetime import date
from pathlib import Path

from agents.claims_agent import ClaimsAgent
from agents.decision_agent_enhanced import EnhancedDecisionAgent
from utils.document_extraction import compare_with_application, extract_fields

DEMO = Path(__file__).resolve().parents[1] / 'examples' / 'dossiers_demo'
TODAY = date(2026, 12, 7)


def _bundle_text(folder):
    return '\n\n'.join(
        f'--- {p.name} ---\n' + p.read_text(encoding='utf-8')
        for p in sorted((DEMO / folder).glob('*.txt')))


class ExtractionTests(unittest.TestCase):
    def test_reads_every_field_of_a_complete_file(self):
        fields = extract_fields(_bundle_text('2_malus_sous_declare'))
        self.assertEqual(fields['bonus_malus']['value'], 125)
        self.assertEqual(fields['vehicle_power']['value'], 11)
        self.assertEqual(fields['birth_date']['value'], '2002-01-05')
        self.assertEqual(fields['registration']['value'], 'GH-789-JK')
        self.assertEqual(fields['bonus_malus']['source'], 'releve_information.txt')
        responsible = [c for c in fields['claims'] if c['responsibility'] == 'responsible']
        self.assertEqual(len(responsible), 2)
        self.assertEqual(responsible[0]['amount_eur'], 4300.0)

    def test_detects_resiliation_for_false_declaration(self):
        fields = extract_fields(_bundle_text('3_resiliation_fausse_declaration'))
        self.assertEqual(fields['resiliation']['value'],
                         {'status': 'resiliated', 'reason': 'fausse_declaration'})

    def test_states_nothing_the_text_does_not_say(self):
        fields = extract_fields('Une page sans rapport avec un véhicule.')
        self.assertEqual(fields, {'claims': []})

    def test_understated_malus_is_a_material_discrepancy_and_is_corrected(self):
        application = dict(driver_age=24, bonus_malus=50, vehicle_age=7, vehicle_power=8,
                           vehicle_gas='Regular', density=3000, area='D')
        discrepancies, verified = compare_with_application(
            application, extract_fields(_bundle_text('2_malus_sous_declare')), TODAY)
        material = {d['field'] for d in discrepancies if d['material']}
        self.assertEqual(material, {'bonus_malus', 'vehicle_power'})
        self.assertEqual(verified['bonus_malus'], 125.0)
        self.assertEqual(verified['vehicle_power'], 11)

    def test_consistent_file_has_no_discrepancy(self):
        application = dict(driver_age=40, bonus_malus=68, vehicle_age=6, vehicle_power=5,
                           vehicle_gas='Regular', density=1500, area='C')
        discrepancies, _ = compare_with_application(
            application, extract_fields(_bundle_text('1_dossier_conforme')), TODAY)
        self.assertEqual(discrepancies, [])


class ClaimsMergeTests(unittest.TestCase):
    def test_counts_responsible_claims_from_the_releve(self):
        document = {'extracted_fields': extract_fields(_bundle_text('2_malus_sous_declare'))}
        with contextlib.redirect_stdout(io.StringIO()):
            result = ClaimsAgent().process({'application_id': 'X'}, document_result=document, today=TODAY)
        self.assertEqual(result['claims_analysis']['responsible_claims_3y'], 2)
        self.assertAlmostEqual(result['claims_loading'], 0.30)
        self.assertIn('Relevé d’information (pièce du dossier)', result['sources_used'])


class DecisionUsesTheAnalysesTests(unittest.TestCase):
    RISK = {'decision': 'Accept_Standard', 'confidence': 0.96, 'risk_score': 20,
            'pricing': {'status': 'ok', 'technical_premium_eur': 400.0,
                        'pure_premium_eur': 280.0, 'economic_recommendation': 'Accept_with_Surcharge'}}

    def _decide(self, mode, **results):
        with contextlib.redirect_stdout(io.StringIO()):
            return EnhancedDecisionAgent(mode=mode).process({}, {'risk': self.RISK, **results})

    def test_severe_resiliation_proposes_reject_and_pilot_sends_it_to_a_human(self):
        document = {'document_alerts': [{'code': 'resiliation_fausse_declaration', 'severe': True,
                                         'label': 'Résiliation : fausse_declaration'}]}
        self.assertEqual(self._decide('automated', document=document)['final_decision'], 'Reject')
        self.assertEqual(self._decide('human_in_the_loop', document=document)['final_decision'],
                         'Escalate_to_Human')

    def test_material_discrepancy_goes_to_a_human_in_pilot_mode(self):
        document = {'discrepancies': [{'field': 'bonus_malus', 'declared': 50, 'documented': 125,
                                       'material': True}]}
        self.assertEqual(self._decide('human_in_the_loop', document=document)['final_decision'],
                         'Escalate_to_Human')

    def test_recent_responsible_claim_adds_surcharge_and_loading(self):
        claims = {'claims_analysis': {'responsible_claims_3y': 1}, 'claims_loading': 0.15}
        result = self._decide('automated', claims=claims)
        self.assertEqual(result['final_decision'], 'Accept_with_Surcharge')
        self.assertAlmostEqual(result['premium']['proposed_premium_eur'], 460.0)

    def test_agira_resiliation_for_non_payment_requires_review(self):
        external = {'alerts': [{'code': 'agira_resiliation_non_paiement', 'severe': False,
                                'label': 'Résiliation AGIRA : non_paiement'}]}
        self.assertEqual(self._decide('automated', external=external)['final_decision'],
                         'Accept_with_Surcharge')
        self.assertEqual(self._decide('human_in_the_loop', external=external)['final_decision'],
                         'Escalate_to_Human')


if __name__ == '__main__':
    unittest.main()
