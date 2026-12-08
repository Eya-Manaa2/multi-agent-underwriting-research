"""
Customer Agent: driver and vehicle profile.

Built on the real freMTPL2 rating variables (bonus-malus coefficient, driver age,
vehicle age and power) and, when the pieces were read, on the documented facts:
licence seniority from the permis, and the values the documents established
(the orchestrator passes the document-verified application).
"""

from utils.document_extraction import licence_years

YOUNG_LICENCE_YEARS = 3


class CustomerAgent:
    """Analyzes the driver and vehicle profile"""

    def process(self, application, intake_result, document_result=None):
        """Analyze the driver/vehicle profile (verified values when available)."""
        driver_age = application.get('driver_age', 40)
        bonus_malus = application.get('bonus_malus', 100)
        vehicle_age = application.get('vehicle_age', 5)
        vehicle_power = application.get('vehicle_power', 6)
        document_result = document_result or {}
        extracted = document_result.get('extracted_fields') or {}

        result = {
            'agent': 'Customer',
            'risk_factors': [],
            'bonus_malus_band': 'Medium',
            'licence_years': None,
            'profile_source': 'documents' if document_result.get('verified_application') else 'declaration',
            'flags': [],
        }

        # Bonus-malus coefficient (CRM): the lower, the better the driver.
        if bonus_malus <= 60:
            result['bonus_malus_band'] = 'Excellent'
        elif bonus_malus <= 100:
            result['bonus_malus_band'] = 'Good'
        elif bonus_malus <= 150:
            result['bonus_malus_band'] = 'Medium'
        else:
            result['bonus_malus_band'] = 'Poor'
        if bonus_malus > 100:
            result['risk_factors'].append(f'Malus ({bonus_malus:.0f})')

        # Driver-age risk (real freMTPL2 DrivAge).
        if driver_age < 25:
            result['risk_factors'].append('Jeune conducteur (< 25 ans)')
        elif driver_age > 65:
            result['risk_factors'].append('Conducteur senior (> 65 ans)')

        # Licence seniority (permis): a young licence is a classic loading factor.
        years = licence_years(extracted)
        result['licence_years'] = years
        if years is not None and years < YOUNG_LICENCE_YEARS:
            result['risk_factors'].append(f'Jeune permis ({years} an(s))')
            result['flags'].append('young_licence')
        if years is not None and driver_age - years < 16:
            result['flags'].append('licence_age_inconsistent')
            result['risk_factors'].append(
                'Ancienneté du permis incohérente avec l’âge déclaré')

        # Vehicle characteristics (real freMTPL2 VehAge / VehPower).
        if vehicle_age > 15:
            result['risk_factors'].append(f'Véhicule ancien ({vehicle_age} ans)')
        if vehicle_power >= 10:
            result['risk_factors'].append(f'Véhicule puissant ({vehicle_power} CV)')

        return result
