"""Governance rules of the decision agent added in the final phase."""

import contextlib
import io
import unittest

from agents.decision_agent_enhanced import EnhancedDecisionAgent

RISK = {'decision': 'Accept_Standard', 'confidence': 0.96, 'risk_score': 20}


def _decide(mode, **results):
    with contextlib.redirect_stdout(io.StringIO()):
        agent = EnhancedDecisionAgent(mode=mode)
    return agent.process({}, {'risk': RISK, **results})['final_decision']


class DecisionGovernanceTest(unittest.TestCase):
    def test_missing_mandatory_piece_requests_more_info(self):
        document = {
            'document_checklist': {'missing_mandatory': ['permis_conduire']},
            'documents': [{'filename': 'carte.pdf', 'extraction_status': 'text_extracted'}],
        }
        for mode in ('automated', 'human_in_the_loop'):
            self.assertEqual(_decide(mode, document=document), 'Request_More_Info')

    def test_unreadable_piece_escalates(self):
        document = {
            'document_checklist': {'missing_mandatory': []},
            'documents': [{'filename': 'scan.png',
                           'extraction_status': 'attached_ocr_unavailable'}],
        }
        self.assertEqual(_decide('automated', document=document), 'Escalate_to_Human')

    def test_complete_readable_file_keeps_model_recommendation(self):
        document = {
            'document_checklist': {'missing_mandatory': []},
            'documents': [{'filename': 'p.pdf', 'extraction_status': 'text_extracted'}],
        }
        self.assertEqual(_decide('human_in_the_loop', document=document), 'Accept_Standard')

    def test_single_prior_claims_indicator_escalates_in_pilot_mode_only(self):
        claims = {'fraud_indicators': ['Antécédents multiples (3)']}
        self.assertEqual(_decide('human_in_the_loop', claims=claims), 'Escalate_to_Human')
        self.assertEqual(_decide('automated', claims=claims), 'Accept_Standard')


if __name__ == '__main__':
    unittest.main()
