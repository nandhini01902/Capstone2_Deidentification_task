"""PHI categories (HIPAA Safe Harbor aligned) and shared helpers."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

TITLES = {"dr", "mr", "mrs", "ms", "miss", "mx", "prof", "md", "do", "np", "rn", "pa", "jr", "sr"}

# Canonical PHI categories used everywhere in the project.
PHI_CATEGORIES = [
    "PERSON",     # patient, relatives, clinicians
    "DATE",       # any date element more specific than the year
    "AGE",        # ages over 89 (Safe Harbor)
    "PHONE",      # phone and fax numbers
    "EMAIL",
    "SSN",
    "MRN",        # medical record numbers
    "ID",         # account, health plan, licence, NPI, device serials ...
    "ADDRESS",    # street address
    "LOCATION",   # city / town / county (smaller than a state)
    "ZIP",
    "HOSPITAL",   # facility names
    "URL",
    "IP",
]

# Map labels coming from Presidio / spaCy / clinical NER models to our categories.
LABEL_MAP = {
    # Presidio built-ins
    "PERSON": "PERSON", "EMAIL_ADDRESS": "EMAIL", "PHONE_NUMBER": "PHONE",
    "US_SSN": "SSN", "IP_ADDRESS": "IP", "URL": "URL", "LOCATION": "LOCATION",
    "CREDIT_CARD": "ID", "IBAN_CODE": "ID", "US_BANK_NUMBER": "ID",
    # obi/deid_roberta_i2b2 and StanfordAIMI de-identifier labels
    "PATIENT": "PERSON", "STAFF": "PERSON", "DOCTOR": "PERSON", "NAME": "PERSON",
    "HCW": "PERSON", "HOSP": "HOSPITAL", "HOSPITAL": "HOSPITAL", "PATORG": "HOSPITAL",
    "ORGANIZATION": "HOSPITAL", "VENDOR": "HOSPITAL",
    "LOC": "LOCATION", "CITY": "LOCATION", "STREET": "ADDRESS", "ZIP": "ZIP",
    "DATE": "DATE", "AGE": "AGE", "PHONE": "PHONE", "FAX": "PHONE",
    "CONTACT": "PHONE", "EMAIL": "EMAIL", "ID": "ID", "MEDICALRECORD": "MRN", "MRN": "MRN",
    "IDNUM": "ID", "OTHERPHI": "ID", "STATE": "LOCATION", "COUNTRY": "LOCATION",
    "PROFESSION": "PROFESSION", "USERNAME": "ID", "DEVICE": "ID", "BIOID": "ID",
    "ACCOUNT": "ID", "HEALTHPLAN": "ID", "LICENSE": "ID", "VEHICLE": "ID",
}

DATA_DIR = Path(__file__).resolve().parent


@dataclass(order=True)
class Span:
    start: int
    end: int
    label: str = field(compare=False)
    text: str = field(compare=False, default="")
    score: float = field(compare=False, default=1.0)
    source: str = field(compare=False, default="")

    def to_dict(self):
        return {"start": self.start, "end": self.end, "label": self.label,
                "text": self.text, "score": round(self.score, 3), "source": self.source}


def load_allowlist(path: Path | None = None) -> set[str]:
    """Clinical vocabulary that must never be treated as PHI (drug names etc.)."""
    path = path or DATA_DIR / "clinical_allowlist.txt"
    words: set[str] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                words.add(line.lower())
    return words
