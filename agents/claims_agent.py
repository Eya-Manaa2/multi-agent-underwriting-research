"""Claims Agent: historical claims from every available source.

Three sources are merged, each with its provenance:

* the claims listed on the relevé d'information (read by the Document agent);
* the AGIRA connector's 5-year history for the vehicle (fixture in this demo);
* the versioned claims-history reference derived from freMTPL2 (by policy id).

The agent computes the responsible-claims count over 3 and 5 years and the total
cost, raises vigilance indicators, and proposes a claims loading used by the
Decision agent for the premium. When no source is available it says so and
invents nothing.
"""

from datetime import date

from connectors.agira import lookup_vehicle
from connectors.reference_data import load_reference_dataset

SEVERITY_BUCKETS = (
    (5000, 'Low severity'),
    (15000, 'Medium severity'),
    (50000, 'High severity'),
)
MULTI_CLAIM_COUNT = 3
RESPONSIBLE_3Y_ALERT = 2
HIGH_COST_EUR = 15000
LOADING_PER_RESPONSIBLE_CLAIM = 0.15   # research convention, capped below
MAX_CLAIMS_LOADING = 0.60


class ClaimsAgent:
    """Analyzes prior claims history and patterns"""

    def __init__(self):
        print("[OK] Claims Agent initialized")

    def process(self, application, document_result=None, document_bundle=None, today=None):
        today = today or date.today()
        document_result = document_result or {}
        result = {
            'agent': 'Claims',
            'claims_analysis': {},
            'fraud_indicators': [],
            'severity_assessment': 'No claims',
            'similarity_score': 0.0,
            'claims': [],
            'sources_used': [],
            'claims_loading': 0.0,
        }

        # 1. Relevé d'information (documented claims).
        for claim in (document_result.get('extracted_fields') or {}).get('claims') or []:
            result['claims'].append({**claim, 'origin': 'releve_information'})
        if result['claims']:
            result['sources_used'].append('Relevé d’information (pièce du dossier)')

        # 2. AGIRA (vehicle history), registration from the pieces or the form.
        plate = ((document_result.get('extracted_fields') or {}).get('registration') or {}).get('value') \
            or application.get('registration') or application.get('immatriculation')
        agira = lookup_vehicle(plate) if plate else None
        if agira is not None and agira.available and agira.claims_history:
            documented_years = {c['date'][:4] for c in result['claims'] if c.get('date')}
            for item in agira.claims_history:
                year = str(item.get('year'))
                result['claims'].append({
                    'date': f'{year}-07-01', 'year_only': True,
                    'responsibility': 'responsible' if item.get('role') == 'responsible' else 'non_responsible',
                    'amount_eur': item.get('cost_eur'),
                    'origin': 'agira_fixture' if not agira.real_data else 'agira',
                    'also_on_releve': year in documented_years,
                })
            result['sources_used'].append(
                'AGIRA (fixture de démonstration)' if not agira.real_data else 'AGIRA')

        # 3. Reference dataset (freMTPL2-derived), keyed by policy id.
        dataset = load_reference_dataset('claims_history')
        result['history_source'] = dataset.descriptor()
        result['history_source_status'] = 'ok' if dataset.available else 'unavailable'
        if dataset.available:
            record = (dataset.payload.get('records') or {}).get(str(application.get('application_id')))
            if record:
                for item in record.get('prior_claims') or []:
                    result['claims'].append({
                        'date': None, 'responsibility': 'unknown',
                        'amount_eur': float(item.get('claim_amount', 0) or 0),
                        'origin': 'reference_freMTPL2',
                    })
                result['sources_used'].append('Jeu de référence freMTPL2')

        # Unique claims: AGIRA entries already on the relevé are not double-counted.
        unique = [c for c in result['claims'] if not c.get('also_on_releve')]
        total_amount = sum(float(c.get('amount_eur') or 0) for c in unique)

        def within(claim, years):
            if not claim.get('date'):
                return False
            return (today - date.fromisoformat(claim['date'])).days <= 365.25 * years

        responsible = [c for c in unique if c['responsibility'] in ('responsible', 'partial')]
        responsible_3y = [c for c in responsible if within(c, 3)]
        responsible_5y = [c for c in responsible if within(c, 5)]

        analysis = result['claims_analysis']
        analysis['prior_claims_count'] = len(unique)
        analysis['prior_claims_total_amount'] = total_amount
        analysis['responsible_claims_3y'] = len(responsible_3y)
        analysis['responsible_claims_5y'] = len(responsible_5y)
        if not result['sources_used'] and not dataset.available:
            analysis['prior_claims_count'] = None
        result['severity_assessment'] = self._severity(total_amount)

        if len(unique) >= MULTI_CLAIM_COUNT:
            result['fraud_indicators'].append(
                f"Antécédents multiples ({len(unique)}) toutes sources confondues")
        if len(responsible_3y) >= RESPONSIBLE_3Y_ALERT:
            result['fraud_indicators'].append(
                f"{len(responsible_3y)} sinistres responsables sur 3 ans")
        if total_amount >= HIGH_COST_EUR:
            result['fraud_indicators'].append(
                f"Coût cumulé élevé ({total_amount:,.0f} €)".replace(',', ' '))

        frequency = min(len(unique), 4) / 4
        severity = min(total_amount, 30000) / 30000
        result['similarity_score'] = round(min(0.7 * frequency + 0.3 * severity, 1.0), 2)
        result['claims_loading'] = min(
            MAX_CLAIMS_LOADING, LOADING_PER_RESPONSIBLE_CLAIM * len(responsible_3y))
        return result

    @staticmethod
    def _severity(total_amount):
        if total_amount <= 0:
            return 'No claims'
        for bound, label in SEVERITY_BUCKETS:
            if total_amount < bound:
                return label
        return 'Severe'
