"""
Decision Agent: combines every specialist's analysis into one recommendation.

Inputs it actually uses:
* risk       claim probability (on document-verified values) and pricing;
* document   scope, checklist, readable pieces, material discrepancies between
             declaration and pieces, alerts (résiliation, permis), exclusions;
* claims     merged history (relevé + AGIRA + reference): responsible claims,
             indicators, claims loading;
* external   AGIRA alerts (résiliation, non-assurance);
* customer   profile flags (licence/age inconsistency);
* uncertainty  escalation recommendation.

Decision types: Accept_Standard, Accept_with_Surcharge, Accept_with_Exclusion,
Reject, Escalate_to_Human, Request_More_Info. Modes: ``automated`` (research
comparison) and ``human_in_the_loop`` (the pilot: every Reject and every
ambiguous file goes to a human). The proposed premium = technical premium x
(1 + claims loading); it is indicative and never binding.
"""

RANK = {'Accept_Standard': 0, 'Accept_with_Surcharge': 1, 'Accept_with_Exclusion': 2, 'Reject': 3}


class EnhancedDecisionAgent:
    """Enhanced decision agent with all decision types and modes"""

    def __init__(self, mode="automated"):
        if mode not in {"automated", "human_in_the_loop"}:
            raise ValueError(f"Unknown decision mode: {mode}")
        self.mode = mode
        self.escalation_thresholds = {'confidence': 0.7, 'risk_score': 80}
        print(f"[OK] Enhanced Decision Agent initialized (mode: {self.mode})")

    @staticmethod
    def _at_least(current, floor):
        """Raise an acceptance decision to at least ``floor`` (never lowers it)."""
        if current in RANK and RANK[floor] > RANK[current]:
            return floor
        return current

    def process(self, application, all_agent_results):
        risk_result = all_agent_results.get('risk', {})
        if risk_result.get('error'):
            raise RuntimeError(f"Risk evaluation failed: {risk_result['error']}")
        if risk_result.get('decision') not in {'Accept_Standard', 'Accept_with_Surcharge', 'Reject'}:
            raise ValueError('Risk evaluation did not return a valid underwriting recommendation')
        document_result = all_agent_results.get('document', {}) or {}
        uploaded_document = document_result.get('uploaded_document', {}) or {}
        claims_result = all_agent_results.get('claims', {}) or {}
        customer_result = all_agent_results.get('customer', {}) or {}
        uncertainty_result = all_agent_results.get('uncertainty', {}) or {}
        external_result = all_agent_results.get('external', {}) or {}

        ml_decision = risk_result.get('decision', 'Accept_Standard')
        confidence = risk_result.get('confidence', 0.5)
        risk_score = risk_result.get('risk_score', 50)
        reasons = [f"Recommandation du modèle de risque : {ml_decision} (probabilité de sinistre {float(risk_result.get('claim_probability') or 0) * 100:.1f} %)"]
        final_decision = ml_decision
        human_review_reasons = []  # what makes the file ambiguous for a human

        # --- 1. Can the file be decided at all? (scope, completeness, legibility)
        if uploaded_document.get('provided') and uploaded_document.get('scope_status', 'not_provided') != 'supported':
            final_decision = 'Escalate_to_Human'
            reasons.append('Pièce hors périmètre ou non vérifiable : aucune recommandation ne peut être tirée de ce dossier')
        checklist = document_result.get('document_checklist') or {}
        missing_mandatory = checklist.get('missing_mandatory') or []
        unreadable = [item.get('filename') for item in document_result.get('documents', []) or []
                      if item.get('extraction_status') not in {'text_extracted', 'ocr_extracted'}]
        if final_decision != 'Escalate_to_Human' and missing_mandatory:
            final_decision = 'Request_More_Info'
            reasons.append('Pièce(s) obligatoire(s) manquante(s) : ' + ', '.join(missing_mandatory)
                           + ' → demande de pièces')
        elif final_decision != 'Escalate_to_Human' and unreadable:
            final_decision = 'Escalate_to_Human'
            reasons.append('Pièce(s) illisible(s) : ' + ', '.join(str(u) for u in unreadable)
                           + ' → revue humaine de l’original')
        decidable = final_decision not in {'Escalate_to_Human', 'Request_More_Info'}

        # --- 2. Facts from the pieces and from external sources
        alerts = list(document_result.get('document_alerts') or []) + list(external_result.get('alerts') or [])
        severe = [a for a in alerts if a.get('severe')]
        other = [a for a in alerts if not a.get('severe') and a.get('code') != 'agira_not_insured']
        if decidable and severe:
            final_decision = 'Reject'
            reasons.extend(f"{a['label']} → refus proposé" for a in severe)
        elif decidable and other:
            final_decision = self._at_least(final_decision, 'Accept_with_Surcharge')
            reasons.extend(f"{a['label']} → au moins une surprime" for a in other)
            human_review_reasons.extend(a['label'] for a in other)

        material = [d for d in document_result.get('discrepancies') or [] if d.get('material')]
        if material:
            reasons.append(
                'Écarts matériels entre la déclaration et les pièces ('
                + ', '.join(f"{d['field']} : déclaré {d['declared']} / pièce {d['documented']}" for d in material)
                + ') → risque recalculé sur les valeurs des pièces')
            human_review_reasons.append('Écarts matériels entre la déclaration et les pièces')

        if decidable and document_result.get('exclusions') and final_decision != 'Reject':
            final_decision = 'Accept_with_Exclusion'
            reasons.append(f"Exclusions : {', '.join(document_result['exclusions'])} → acceptation avec exclusion")

        # --- 3. Claims history (relevé + AGIRA + reference)
        analysis = claims_result.get('claims_analysis') or {}
        responsible_3y = analysis.get('responsible_claims_3y') or 0
        indicators = claims_result.get('fraud_indicators') or []
        if decidable:
            # Always stated, even when the decision is already a Reject.
            if responsible_3y >= 1:
                if final_decision != 'Reject':
                    final_decision = self._at_least(final_decision, 'Accept_with_Surcharge')
                reasons.append(f'{responsible_3y} sinistre(s) responsable(s) sur 3 ans → surprime '
                               f'(chargement {float(claims_result.get("claims_loading") or 0) * 100:.0f} %)')
            if indicators:
                reasons.append('Indicateurs d’antécédents : ' + ', '.join(indicators))
                human_review_reasons.append('Indicateurs d’antécédents de sinistres')
            if len(indicators) >= 2 and final_decision != 'Reject':
                final_decision = 'Reject'
                reasons.append('Plusieurs indicateurs d’antécédents → refus proposé')

        # --- 4. Profile consistency
        if 'licence_age_inconsistent' in (customer_result.get('flags') or []):
            human_review_reasons.append('Ancienneté du permis incohérente avec l’âge')

        # --- 5. Pilot mode: a human decides every Reject and every ambiguous file
        if self.mode == "human_in_the_loop" and final_decision not in {'Escalate_to_Human', 'Request_More_Info'}:
            if final_decision == 'Reject':
                final_decision = 'Escalate_to_Human'
                reasons.append('Un refus proposé est toujours transmis à un souscripteur (revue humaine)')
            elif human_review_reasons:
                final_decision = 'Escalate_to_Human'
                reasons.append('Revue humaine requise : ' + ' ; '.join(dict.fromkeys(human_review_reasons)))
            elif confidence < self.escalation_thresholds['confidence']:
                final_decision = 'Escalate_to_Human'
                reasons.append(f"Confiance faible ({confidence:.2f} < {self.escalation_thresholds['confidence']}) → revue humaine")
            elif risk_score > self.escalation_thresholds['risk_score']:
                final_decision = 'Escalate_to_Human'
                reasons.append(f"Indice de risque élevé ({risk_score:.1f} > {self.escalation_thresholds['risk_score']}) → revue humaine")
            elif uncertainty_result.get('escalation_recommended'):
                final_decision = 'Escalate_to_Human'
                uncertainty = uncertainty_result.get('predictive_uncertainty')
                if isinstance(uncertainty, (int, float)):
                    reasons.append(f"Incertitude du modèle trop élevée ({uncertainty:.2f}, niveau "
                                   f"{uncertainty_result.get('level')}) → revue humaine")
                else:
                    reasons.append('Incertitude du modèle impossible à établir → revue humaine')
            elif ml_decision == 'Reject' and customer_result.get('bonus_malus_band') == 'Excellent':
                final_decision = 'Escalate_to_Human'
                reasons.append('Refus proposé malgré un excellent bonus-malus → revue humaine')

        # --- 6. Risk index and indicative premium
        final_risk_score = risk_score
        if final_decision == 'Escalate_to_Human':
            final_risk_score = max(final_risk_score, 75)
        elif final_decision == 'Accept_with_Exclusion':
            final_risk_score += 10
        elif final_decision == 'Reject':
            final_risk_score += 20
        final_risk_score = min(final_risk_score, 100)

        premium = None
        pricing = risk_result.get('pricing') or {}
        if pricing.get('status') == 'ok':
            loading = float(claims_result.get('claims_loading') or 0.0)
            premium = {
                'technical_premium_eur': pricing['technical_premium_eur'],
                'claims_loading': loading,
                'proposed_premium_eur': pricing['technical_premium_eur'] * (1 + loading),
                'pure_premium_eur': pricing['pure_premium_eur'],
                'economic_recommendation': pricing.get('economic_recommendation'),
                'binding': False,
                'note': ('Prime indicative : prime pure / ratio sinistres-primes cible, '
                         'chargée des sinistres responsables récents. Non contractuelle.'),
            }

        return {
            'agent': 'Decision_Enhanced',
            'final_decision': final_decision,
            'final_risk_score': final_risk_score,
            'confidence': confidence,
            'reasons': reasons,
            'ml_decision': ml_decision,
            'customer_band': customer_result.get('bonus_malus_band'),
            'exclusions_found': len(document_result.get('exclusions', [])),
            'fraud_indicators': len(indicators),
            'material_discrepancies': len(material),
            'alerts': [a.get('label') for a in alerts],
            'premium': premium,
            'predictive_uncertainty': uncertainty_result.get('predictive_uncertainty'),
            'uncertainty_level': uncertainty_result.get('level'),
            'mode': self.mode,
            'escalation_triggered': final_decision == 'Escalate_to_Human',
        }
