"""Structured extraction from French motor-insurance documents (deterministic).

Reads the text of the pieces of a file (relevé d'information, carte grise,
permis de conduire, conditions particulières / devis) and returns the facts an
underwriter checks, each with the piece it came from and the matched passage
as evidence. Nothing is guessed: a field the text does not state is absent.

Extracted facts:
    birth_date, licence_date, licence_status       (permis)
    registration, first_registration_date,
    vehicle_power, vehicle_gas                      (carte grise)
    bonus_malus, claims[], resiliation              (relevé d'information)
    usage                                           (conditions / devis)

``compare_with_application`` then checks the declared application against the
documents and returns discrepancies (material or minor) plus a *verified*
application in which material fields are replaced by the documented values.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from typing import Any

from utils.actuarial_features import FIELD_BOUNDS

DATE = r'(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})'
PLATE = re.compile(r'\b([A-Z]{2})[\s\-.]?([0-9]{3})[\s\-.]?([A-Z]{2})\b')

RESILIATION_REASONS = {
    'fraude': 'fraude',
    'fausse declaration': 'fausse_declaration',
    'non paiement': 'non_paiement',
    'non-paiement': 'non_paiement',
    'defaut de paiement': 'non_paiement',
    'sinistralite': 'sinistralite',
    'aggravation du risque': 'aggravation_du_risque',
}
SEVERE_RESILIATIONS = {'fraude', 'fausse_declaration'}


def _fold(text: str) -> str:
    """Lower-case, accent-free copy keeping character positions comparable."""
    normalized = unicodedata.normalize('NFKD', text or '')
    return ''.join(c for c in normalized if not unicodedata.combining(c)).lower()


def _date(day, month, year) -> str | None:
    try:
        return date(int(year), int(month), int(day)).isoformat()
    except ValueError:
        return None


def _years_between(iso: str, today: date) -> int:
    born = date.fromisoformat(iso)
    years = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
    return years


def _pieces(text: str) -> list[tuple[str, str]]:
    """Split a bundle's combined text into (filename, text) pieces."""
    parts = re.split(r'^--- (.+?) ---$', text or '', flags=re.MULTILINE)
    if len(parts) == 1:
        return [('document', text or '')]
    pieces = []
    for index in range(1, len(parts), 2):
        pieces.append((parts[index].strip(), parts[index + 1]))
    return pieces


def _amount(raw: str) -> float | None:
    cleaned = re.sub(r'[\s  ]', '', raw).replace(',', '.')
    try:
        return float(cleaned)
    except ValueError:
        return None


def _evidence(text: str, match: re.Match) -> str:
    """The whole line(s) of the piece holding the match, as written."""
    start = text.rfind('\n', 0, match.start()) + 1
    end = text.find('\n', match.end())
    end = len(text) if end == -1 else end
    return ' '.join(text[start:end].split())[:200]


def extract_fields(combined_text: str) -> dict[str, Any]:
    """Return ``{field: {'value', 'source', 'evidence'}}`` plus ``claims``."""
    found: dict[str, Any] = {}
    claims: list[dict[str, Any]] = []

    def put(name, value, source, text, match):
        if value is None or name in found:
            return
        found[name] = {'value': value, 'source': source, 'evidence': _evidence(text, match)}

    for source, text in _pieces(combined_text):
        folded = _fold(text)

        m = re.search(r'(?:date de naissance|ne\(?e?\)? le|nee? le)\s*[:\-]?\s*' + DATE, folded)
        if m:
            put('birth_date', _date(*m.groups()), source, text, m)

        m = re.search(
            r"(?:date d'?obtention(?: du permis)?(?: categorie b)?|permis (?:b )?(?:obtenu|delivre) le|"
            r"categorie b\s*(?:obtenue|delivree)?\s*(?:le)?)\s*[:\-]?\s*" + DATE, folded)
        if m:
            put('licence_date', _date(*m.groups()), source, text, m)

        m = re.search(r'permis[^\n.]{0,60}\b(suspendu|suspension|annule|annulation|invalide)\b', folded)
        if m:
            put('licence_status', 'suspended_or_cancelled', source, text, m)

        m = PLATE.search(text.upper())
        if m and re.search(r'immatricul|carte grise|certificat', folded):
            put('registration', '-'.join(m.groups()), source, text, m)

        m = re.search(r'(?:premiere immatriculation|1ere immatriculation|\(b\))\s*[:\-]?\s*' + DATE, folded)
        if m:
            put('first_registration_date', _date(*m.groups()), source, text, m)

        m = re.search(r'puissance fiscale(?:\s*\(p\.?6\))?\s*[:\-]?\s*(\d{1,2})', folded)
        if m:
            put('vehicle_power', int(m.group(1)), source, text, m)

        m = re.search(r'(?:energie|carburant)(?:\s*\(p\.?3\))?\s*[:\-]?\s*(go|es|gazole|diesel|essence|el|electrique)\b', folded)
        if m:
            fuel = m.group(1)
            gas = 'Diesel' if fuel in ('go', 'gazole', 'diesel') else (
                'Regular' if fuel in ('es', 'essence') else 'Electric')
            put('vehicle_gas', gas, source, text, m)

        m = re.search(
            r'(?:coefficient (?:de )?(?:reduction[- ]majoration|bonus[- ]malus)|crm|bonus[- ]malus)'
            r'(?:\s*\(crm\))?\s*[:\-=]?\s*(\d+(?:[.,]\d+)?)', folded)
        if m:
            raw = float(m.group(1).replace(',', '.'))
            value = round(raw * 100) if raw <= 3.5 else round(raw)
            put('bonus_malus', int(value), source, text, m)

        m = re.search(r'resiliation\s*[:\-]?\s*(aucune|neant|non)\b', folded)
        if m:
            put('resiliation', {'status': 'none'}, source, text, m)
        m = re.search(r'resili[ea]\w*[^\n]{0,80}?(?:pour|motif\s*[:\-]?)\s*([a-z \-]+)', folded)
        if m:
            reason_text = m.group(1)
            reason = next((code for key, code in RESILIATION_REASONS.items() if key in reason_text), None)
            if reason:  # an explicit reason overrides an earlier "aucune"
                found['resiliation'] = {'value': {'status': 'resiliated', 'reason': reason},
                                        'source': source, 'evidence': _evidence(text, m)}

        m = re.search(r'usage\s*(?:du vehicule)?\s*[:\-]\s*([a-z \-/]+)', folded)
        if m:
            usage_text = m.group(1)
            usage = ('competition' if re.search(r'competition|course', usage_text) else
                     'commercial' if 'commercial' in usage_text else
                     'professionnel' if 'profession' in usage_text else
                     'prive' if re.search(r'priv|trajet', usage_text) else None)
            put('usage', usage, source, text, m)

        # Claims listed on a relevé d'information: one line per claim with a date.
        for line, folded_line in zip(text.splitlines(), folded.splitlines()):
            if 'sinistre' not in folded_line:
                continue
            dm = re.search(DATE, folded_line)
            if not dm:
                continue
            responsibility = (
                'non_responsible' if re.search(r'non[\s\-]responsable', folded_line) else
                'partial' if re.search(r'partiel|50 ?%', folded_line) else
                'responsible' if 'responsable' in folded_line else 'unknown')
            am = re.search(r'(\d[\d\s  ]*(?:[.,]\d{1,2})?)\s*(?:€|eur)', folded_line)
            claims.append({
                'date': _date(*dm.groups()),
                'responsibility': responsibility,
                'amount_eur': _amount(am.group(1)) if am else None,
                'source': source,
                'evidence': ' '.join(line.split()),
            })

    found['claims'] = [c for c in claims if c['date']]
    return found


def compare_with_application(application: dict, extracted: dict, today: date | None = None):
    """Check declared values against documented ones.

    Returns ``(discrepancies, verified_application)``. A discrepancy is
    *material* when the declared value is more favourable than the documented
    one on a rating factor (understated malus, wrong age or power).
    """
    today = today or date.today()
    discrepancies: list[dict[str, Any]] = []
    verified = dict(application)

    def field(name):
        item = extracted.get(name)
        return item.get('value') if isinstance(item, dict) else None

    def record(name, declared, documented, material, note):
        item = extracted.get(name) if name in extracted else None
        discrepancies.append({
            'field': name, 'declared': declared, 'documented': documented,
            'material': material, 'note': note,
            'source': (item or {}).get('source'), 'evidence': (item or {}).get('evidence'),
        })

    birth = field('birth_date')
    if birth and 'driver_age' in application:
        age = _years_between(birth, today)
        if abs(age - int(application['driver_age'])) > 1:
            record('birth_date', application['driver_age'], age, True,
                   'Âge déclaré différent de la date de naissance du permis')
            verified['driver_age'] = age

    bm = field('bonus_malus')
    if bm is not None and 'bonus_malus' in application:
        declared = float(application['bonus_malus'])
        if abs(bm - declared) >= 5:
            record('bonus_malus', declared, bm, bm > declared,
                   'Coefficient bonus-malus déclaré différent du relevé d’information')
            verified['bonus_malus'] = float(bm)

    power = field('vehicle_power')
    if power is not None and 'vehicle_power' in application and power != int(application['vehicle_power']):
        record('vehicle_power', application['vehicle_power'], power, power > int(application['vehicle_power']),
               'Puissance fiscale déclarée différente de la carte grise')
        verified['vehicle_power'] = power

    first = field('first_registration_date')
    if first and 'vehicle_age' in application:
        vehicle_age = max(0, _years_between(first, today))
        if abs(vehicle_age - int(application['vehicle_age'])) > 1:
            record('first_registration_date', application['vehicle_age'], vehicle_age, False,
                   'Âge du véhicule déclaré différent de la 1re immatriculation')
            verified['vehicle_age'] = vehicle_age

    gas = field('vehicle_gas')
    if gas in ('Diesel', 'Regular') and 'vehicle_gas' in application \
            and str(application['vehicle_gas']).lower() != gas.lower():
        record('vehicle_gas', application['vehicle_gas'], gas, False,
               'Carburant déclaré différent de la carte grise')
        verified['vehicle_gas'] = gas

    plate = field('registration')
    declared_plate = application.get('registration') or application.get('immatriculation')
    if plate and declared_plate and plate.replace('-', '') != str(declared_plate).upper().replace('-', '').replace(' ', ''):
        record('registration', declared_plate, plate, True,
               'Immatriculation déclarée différente de la carte grise')

    # Keep verified values inside the model's admissible bounds (fail-closed upstream).
    for name, (low, high) in FIELD_BOUNDS.items():
        if name in verified and isinstance(verified[name], (int, float)):
            if not low <= verified[name] <= high:
                verified[name] = application.get(name)

    return discrepancies, verified


def licence_years(extracted: dict, today: date | None = None) -> int | None:
    item = extracted.get('licence_date')
    if not isinstance(item, dict) or not item.get('value'):
        return None
    return max(0, _years_between(item['value'], today or date.today()))
