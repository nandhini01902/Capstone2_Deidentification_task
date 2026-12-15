"""PHI detector = Presidio (spaCy NER + built-in pattern recognizers)
               + custom clinical recognizers
               + optional clinical transformer NER
               + post-processing (allow-list, span merge, in-document propagation).
"""
from __future__ import annotations

import logging
import re

from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider

from .clinical_ner import ClinicalNerRecognizer
from .labels import LABEL_MAP, TITLES, Span, load_allowlist
from .recognizers import build_custom_recognizers

log = logging.getLogger(__name__)

KEEP_PRESIDIO = {"SpacyRecognizer", "EmailRecognizer", "PhoneRecognizer", "UrlRecognizer",
                 "IpRecognizer", "UsSsnRecognizer", "CreditCardRecognizer", "IbanRecognizer",
                 "MedicalLicenseRecognizer"}
PRESIDIO_ENTITIES = ["PERSON", "LOCATION", "EMAIL_ADDRESS", "PHONE_NUMBER", "URL", "IP_ADDRESS",
                     "US_SSN", "CREDIT_CARD", "IBAN_CODE", "MEDICAL_LICENSE"]
CUSTOM_ENTITIES = ["PERSON", "DATE", "AGE", "MRN", "ID", "SSN", "PHONE", "ADDRESS",
                   "LOCATION", "ZIP", "HOSPITAL", "URL", "EMAIL"]
# Priority when overlapping spans of different labels are merged (higher wins on ties).
PRIORITY = {"URL": 9, "EMAIL": 9, "ADDRESS": 8, "HOSPITAL": 7, "SSN": 7, "MRN": 7, "ID": 6,
            "PHONE": 6, "DATE": 5, "ZIP": 5, "AGE": 5, "PERSON": 4, "LOCATION": 3, "IP": 6}
US_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN", "IA",
    "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM",
    "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA",
    "WV", "WI", "WY", "ALABAMA", "ALASKA", "ARIZONA", "ARKANSAS", "CALIFORNIA", "COLORADO",
    "CONNECTICUT", "DELAWARE", "FLORIDA", "GEORGIA", "HAWAII", "IDAHO", "ILLINOIS", "INDIANA",
    "IOWA", "KANSAS", "KENTUCKY", "LOUISIANA", "MAINE", "MARYLAND", "MASSACHUSETTS", "MICHIGAN",
    "MINNESOTA", "MISSISSIPPI", "MISSOURI", "MONTANA", "NEBRASKA", "NEVADA", "NEW HAMPSHIRE",
    "NEW JERSEY", "NEW MEXICO", "NEW YORK", "NORTH CAROLINA", "NORTH DAKOTA", "OHIO", "OKLAHOMA",
    "OREGON", "PENNSYLVANIA", "RHODE ISLAND", "SOUTH CAROLINA", "SOUTH DAKOTA", "TENNESSEE",
    "TEXAS", "UTAH", "VERMONT", "VIRGINIA", "WASHINGTON", "WEST VIRGINIA", "WISCONSIN", "WYOMING",
    "USA", "US", "UNITED STATES"}
NAME_PARTICLES = {"de", "da", "del", "della", "van", "von", "der", "den", "la", "le", "di", "du", "bin", "al"}


class PhiDetector:
    def __init__(self, spacy_model: str = "en_core_web_lg", clinical_model: str | None = "obi/deid_roberta_i2b2",
                 score_threshold: float = 0.35, allowlist_path=None, device: int = -1):
        self.score_threshold = score_threshold
        self.allow = load_allowlist(allowlist_path)
        try:
            nlp_engine = NlpEngineProvider(nlp_configuration={
                "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": spacy_model}],
            }).create_engine()
        except (OSError, ValueError) as exc:
            log.warning("spaCy model %s missing (%s); falling back to en_core_web_sm", spacy_model, exc)
            nlp_engine = NlpEngineProvider(nlp_configuration={
                "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
            }).create_engine()
        registry = RecognizerRegistry()
        registry.load_predefined_recognizers(nlp_engine=nlp_engine)
        for rec in list(registry.recognizers):
            if rec.name not in KEEP_PRESIDIO:
                registry.remove_recognizer(rec.name)
        for rec in build_custom_recognizers():
            registry.add_recognizer(rec)
        self.clinical = ClinicalNerRecognizer(clinical_model, device) if clinical_model else None
        if self.clinical:
            registry.add_recognizer(self.clinical)
        self.entities = sorted(set(PRESIDIO_ENTITIES + CUSTOM_ENTITIES +
                                   (self.clinical.supported_entities if self.clinical else [])))
        self.analyzer = AnalyzerEngine(registry=registry, nlp_engine=nlp_engine, supported_languages=["en"])

    @property
    def sources(self) -> list[str]:
        s = ["presidio+spacy", "custom-recognizers"]
        if self.clinical:
            s.append(f"clinical-ner:{self.clinical.model_name}")
        return s

    # ------------------------------------------------------------------ public
    def detect(self, text: str) -> list[Span]:
        if not text.strip():
            return []
        results = self.analyzer.analyze(text=text, language="en", entities=self.entities,
                                        score_threshold=self.score_threshold)
        spans = []
        for r in results:
            label = LABEL_MAP.get(r.entity_type, r.entity_type)
            s, e = r.start, r.end
            rec_name = (r.recognition_metadata or {}).get("recognizer_name", "")
            if self._is_false_positive(text[s:e], label, rec_name):
                continue
            spans.append(Span(s, e, label, text[s:e], r.score,
                              (r.recognition_metadata or {}).get("recognizer_name", "")))
        spans = self._merge(spans, text)
        spans = self._propagate(spans, text)
        return spans

    # ------------------------------------------------------------- internals
    def _is_false_positive(self, value: str, label: str, recognizer: str = "") -> bool:
        v = value.strip()
        if not v:
            return True
        # A state name is allowed under Safe Harbor - unless a context pattern says it is a city
        # ("Maryland, MA 02134" -> a town called Maryland).
        if label in ("LOCATION", "PERSON", "HOSPITAL") and v.upper() in US_STATES and recognizer != "CityRecognizer":
            return True  # states are allowed under Safe Harbor
        if v.replace(".", "").replace("-", "").upper() in {"MD", "DO", "NP", "PAC", "PA", "RN", "PHD", "MBBS"}:
            return True
        toks = [t for t in re.split(r"[\s,./-]+", v.lower()) if t]
        if label in ("PERSON", "LOCATION", "HOSPITAL") and toks and all(t in self.allow or t in TITLES for t in toks):
            return True
        if label in ("PERSON", "LOCATION") and any(ch.isdigit() for ch in v):
            return True
        if label == "AGE" and recognizer == "ClinicalNerRecognizer":
            age = re.search(r"\b\d{1,3}\b", v)
            if age and int(age.group()) < 90:
                return True
        if label in ("PERSON", "LOCATION") and recognizer == "SpacyRecognizer":
            # statistical NER on clinical text fires on lower-case words ("mcg daily");
            # real names in notes are capitalised. Lower-case names are left to the clinical NER model.
            words = [w for w in re.findall(r"[A-Za-z][A-Za-z'-]*", v) if w.lower() not in NAME_PARTICLES]
            if words and not all(w[0].isupper() for w in words):
                return True
        if label == "URL" and "@" not in v and "/" not in v and not v.lower().startswith(("http", "www")):
            return True  # bare "domain.com" fragments are handled by the EMAIL recognizer
        return False

    @staticmethod
    def _merge(spans: list[Span], text: str) -> list[Span]:
        """Union overlapping spans (redaction must cover everything any source found)."""
        spans = sorted(spans, key=lambda s: (s.start, -s.end))
        merged: list[Span] = []
        for sp in spans:
            if merged and sp.start < merged[-1].end:
                cur = merged[-1]
                a_len, b_len = cur.end - cur.start, sp.end - sp.start
                if (b_len, PRIORITY.get(sp.label, 0)) > (a_len, PRIORITY.get(cur.label, 0)):
                    cur.label = sp.label
                cur.end = max(cur.end, sp.end)
                cur.score = max(cur.score, sp.score)
                cur.source = ",".join(sorted(set((cur.source + "," + sp.source).strip(",").split(","))))
                cur.text = text[cur.start:cur.end]
            else:
                merged.append(Span(sp.start, sp.end, sp.label, text[sp.start:sp.end], sp.score, sp.source))
        return merged

    def _propagate(self, spans: list[Span], text: str) -> list[Span]:
        """If a value was found once, every other occurrence in the document is PHI too.
        Name parts are propagated individually ("John Smith" -> later "Mr. Smith")."""
        covered = bytearray(len(text))
        for sp in spans:
            covered[sp.start:sp.end] = b"\x01" * (sp.end - sp.start)
        targets: dict[str, str] = {}
        for sp in spans:
            if len(sp.text) >= 4:
                targets.setdefault(sp.text, sp.label)
            if sp.label == "PERSON":
                for tok in re.split(r"[\s,]+", sp.text):
                    tok = tok.strip(".")
                    if len(tok) >= 2 and tok.lower() not in TITLES and tok.lower() not in self.allow \
                            and tok[0].isupper():
                        for form in {tok, tok.upper(), tok.capitalize()}:
                            targets.setdefault(form, "PERSON")
        new = []
        for val, label in sorted(targets.items(), key=lambda kv: -len(kv[0])):
            for m in re.finditer(rf"(?<![\w]){re.escape(val)}(?![\w])", text):
                s, e = m.span()
                if not any(covered[s:e]):
                    new.append(Span(s, e, label, val, 0.7, "propagation"))
                    covered[s:e] = b"\x01" * (e - s)
        return self._merge(spans + new, text) if new else spans
