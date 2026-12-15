"""Custom Presidio recognizers for clinical PHI.

Presidio's PatternRecognizer scores the *whole* regex match. Clinical PHI is usually
announced by a label ("MRN:", "Dr.", "Lives in"), and we only want to redact the value,
so RegexGroupRecognizer scores a chosen capture group instead.
"""
from __future__ import annotations

import re

from presidio_analyzer import EntityRecognizer, RecognizerResult

MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
         r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?")
NAME = r"[A-Z][a-z]+(?:['-][A-Z]?[a-z]+)?"
FULLNAME = rf"{NAME}(?:\s+[A-Z]\.)?(?:\s+{NAME}){{1,2}}"
NAME_LABELS = (r"(?:Patient(?:\s+Name)?|Name|Pt|Attending|PCP|Primary care(?: physician)?|"
               r"Referring(?: physician)?|Resident|Fellow|Nurse|Signed by|Electronically signed by|"
               r"Dictated by|Emergency contact(?: is)?|Next of kin|NOK|cc|Seen by|Consultant)")
CREDS = r"(?:MD|M\.D\.|DO|D\.O\.|NP|PA-C|PA|RN|PhD|MBBS)"
STREET_SFX = (r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|"
              r"Place|Pl|Terrace|Ter|Circle|Cir|Parkway|Pkwy|Highway|Hwy|Square|Sq|Trail|Trl|"
              r"Crossing|Xing|Loop|Run|Path|Pike|Ridge|Port|Points?|Mills?|Springs?|Plains?|"
              r"Heights|Hills?|Gardens?|Glens?|Groves?|Lakes?|Landing|Manor|Meadows?|Park|"
              r"Pass|Shoals?|Stravenue|Summit|Unions?|Valleys?|Views?|Villages?|Ville|Vista|"
              r"Walks?|Wells?|Estates?|Expressway|Extensions?|Falls|Ferry|Fields?|Flats?|Fords?|"
              r"Forest|Forges?|Forks?|Fort|Freeway|Junctions?|Keys?|Knolls?|Burgs?|Bypass|Camp|"
              r"Canyon|Cape|Causeway|Centers?|Cliffs?|Club|Common|Corners?|Course|Courts|Coves?|"
              r"Creek|Crescent|Crest|Curve|Dale|Dam|Divide|Drives|Islands?|Isle|Lights?|Lodge|"
              r"Mall|Mission|Motorway|Mount|Mountains?|Neck|Orchard|Oval|Overpass|Plaza|Prairie|"
              r"Radial|Ranch|Rapids?|Rest|Roads|Route|Row|Rue|Shore|Shores|Skyway|Spur|Squares|"
              r"Station|Stream|Streets|Throughway|Trace|Track|Trafficway|Tunnel|Turnpike|"
              r"Underpass|Viaduct|Bluffs?|Bottom|Branch|Bridge|Brook|Brooks|Bayou|Beach|Bend)\.?")


class RegexGroupRecognizer(EntityRecognizer):
    """Regex recognizer that reports a specific capture group as the entity span."""

    def __init__(self, entity: str, patterns: list[tuple[str, int, float]], name: str, flags=0):
        self.patterns = [(re.compile(p, flags), g, s) for p, g, s in patterns]
        super().__init__(supported_entities=[entity], name=name)

    def load(self):  # nothing to load
        pass

    def analyze(self, text, entities, nlp_artifacts=None):
        out = []
        ent = self.supported_entities[0]
        for rx, group, score in self.patterns:
            for m in rx.finditer(text):
                s, e = m.span(group)
                if s >= 0 and e > s:
                    out.append(RecognizerResult(ent, s, e, score))
        return out


def build_custom_recognizers() -> list[EntityRecognizer]:
    R = RegexGroupRecognizer
    return [
        # ---------------- names ----------------
        R("PERSON", [
            (rf"\b(?:Dr|Mr|Mrs|Ms|Miss|Mx|Prof)\.?\s+({FULLNAME}|{NAME})", 1, 0.9),
            (rf"\b{NAME_LABELS}\s*[:\-]?\s+(?:Dr\.?\s+)?({FULLNAME})", 1, 0.9),
            (rf"\b{NAME_LABELS}\s*[:\-]\s*([A-Z]{{2,}}(?:[-'][A-Z]{{2,}})?,\s*{NAME}(?:\s+[A-Z]\.)?)", 1, 0.95),
            (rf"\b({FULLNAME}),?\s+{CREDS}\b", 1, 0.9),
            (rf"\b(?:wife|husband|daughter|son|sister|brother|mother|father|spouse|partner|"
             rf"friend|niece|nephew|aunt|uncle|grandson|granddaughter)\s+({FULLNAME}|{NAME})\b", 1, 0.8),
            (rf"\b(?:Mr|Mrs|Ms)\.\s+{NAME}\s+and\s+({NAME})\b", 1, 0.75),
        ], name="ClinicalNameRecognizer"),

        # ---------------- dates (everything but a bare year is PHI) ----------------
        R("DATE", [
            (r"\b(\d{1,2}[/-]\d{1,2}[/-](?:\d{4}|\d{2}))\b", 1, 0.9),
            (r"\b((?:19|20)\d{2}-\d{2}-\d{2})\b", 1, 0.95),
            (rf"\b({MONTH}\s*\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?)\b", 1, 0.9),
            # label-anchored date of birth, tolerant of OCR spacing ("DOB: Jul4, 2001")
            (r"\b(?:DOB|D\.O\.B\.?|Date of Birth|Birth\s?date)\s*:?\s*"
             r"([A-Za-z0-9][A-Za-z0-9/.,\- ]{2,18}?(?:\d{4}|\d{1,2}/\d{2}))(?!\d)", 1, 0.9),
            (rf"\b(\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{MONTH}(?:,?\s+\d{{4}})?)\b", 1, 0.9),
            (rf"\b({MONTH}\s+\d{{4}})\b", 1, 0.85),
            (r"\b(?:on|since|from|until|through|dated?|DOS|DOB|seen|admitted|discharged)\s*:?\s+"
             r"(\d{1,2}/\d{1,2})\b(?!/)", 1, 0.8),
        ], name="ClinicalDateRecognizer", flags=re.IGNORECASE),

        # ---------------- ages over 89 ----------------
        R("AGE", [
            (r"\b(9\d|1[0-2]\d)(?=\s*(?:-|\s)?\s*(?:year|yr|y/?o\b|yo\b|YO\b|M\b|F\b))", 1, 0.9),
            (r"\b(?:age|aged)\s*:?\s*(9\d|1[0-2]\d)\b", 1, 0.9),
        ], name="AgeOver89Recognizer", flags=re.IGNORECASE),

        # ---------------- identifiers ----------------
        R("MRN", [
            (r"\b(?:MRN|MR#|Med(?:ical)?\s+Rec(?:ord)?\s*(?:Number|No\.?|#)?)\s*[:#]?\s*([A-Z0-9][A-Z0-9-]{4,14})\b", 1, 0.95),
        ], name="MrnRecognizer", flags=re.IGNORECASE),
        R("ID", [
            (r"\b(?:Account|Acct|Member|Policy|Subscriber|Group|Health\s*Plan|Insurance(?:\s+Member)?|"
             r"Beneficiary|License|Licence|DEA|NPI|Serial|Device|Certificate|Claim|Encounter|"
             r"Visit|CSN|FIN|Case)\s*(?:ID|No\.?|Number|#)?\s*[:#]?\s*([A-Z]{0,4}\d[A-Z0-9-]{4,16})\b", 1, 0.9),
        ], name="ClinicalIdRecognizer", flags=re.IGNORECASE),
        R("SSN", [(r"\b(\d{3}-\d{2}-\d{4})\b", 1, 0.95)], name="SsnDashRecognizer"),
        R("PHONE", [
            (r"(\(\d{3}\)\s?\d{3}[-.\s]\d{4})\b", 1, 0.95),
            (r"\b(\d{3}[-.]\d{3}[-.]\d{4})\b", 1, 0.9),
            (r"\b(?:ext|extension)\.?\s?(\d{2,5})\b", 1, 0.6),
        ], name="PhoneRegexRecognizer"),

        # ---------------- geography ----------------
        R("ADDRESS", [
            (rf"\b(\d{{1,6}}\s+(?:[NSEW]\.?\s+)?(?:[A-Z][a-z]+\s+){{1,3}}{STREET_SFX}"
             rf"(?:,?\s+(?:Apt|Suite|Ste|Unit|#)\.?\s*#?\s*[A-Za-z0-9-]+)?)", 1, 0.9),
            (r"\b(P\.?\s?O\.?\s+Box\s+\d+)\b", 1, 0.9),
            (r"\b(?:Address|Addr|Home address|Mailing address|Lives at|Resides at)\s*:?\s*"
             r"(\d{1,6}\s+[A-Z][\w'-]*\.?(?:\s+(?!(?:Apt|Suite|Ste|Unit)\b)[A-Z][\w'-]*\.?){0,4}"
             r"(?:,?\s+(?:Apt|Suite|Ste|Unit|#)\.?\s*#?\s*[A-Za-z0-9-]+)?)", 1, 0.95),
        ], name="StreetAddressRecognizer"),
        R("LOCATION", [
            (r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}),\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?\b", 1, 0.9),
            (r"\b(?:[Ll]ives in|[Rr]esides in|[Mm]oved (?:here )?from|[Nn]ative of|[Rr]esident of|"
             r"[Hh]ometown(?: is)?|[Cc]ity of)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b", 1, 0.85),
        ], name="CityRecognizer"),
        R("ZIP", [
            (r",\s*[A-Z]{2}\s+(\d{5}(?:-\d{4})?)\b", 1, 0.95),
            # OCR often drops the comma or reads "MI" as "Ml": 2-letter token + 5 digits
            (r"\b[A-Z][A-Za-z]\.?\s+(\d{5}(?:-\d{4})?)\b(?!\s*(?:mg|mcg|units|mL))", 1, 0.6),
            (r"\b(?:zip|zipcode|postal code)\s*[:#]?\s*(\d{5}(?:-\d{4})?)\b", 1, 0.9),
        ], name="ZipRecognizer", flags=0),
        R("EMAIL", [
            # OCR inserts spaces inside e-mail addresses ("cody. moore13@gmail.com", "x27 @outlook.com")
            (r"\bE-?mail(?:\s+address)?\s*:?\s*([^\s@]+(?:\s[^\s@]+)?\s?@\s?[\w-]+(?:\.\s?[\w-]+)+)", 1, 0.95),
            (r"([\w.+-]+\s@\s?[\w-]+(?:\.[\w-]+)+|[\w.+-]+@\s[\w-]+(?:\.[\w-]+)+)", 1, 0.8),
        ], name="EmailOcrRecognizer", flags=re.IGNORECASE),
        R("URL", [
            # OCR frequently breaks URLs at the dot ("example. org/u/123"): absorb the broken tail
            (r"((?:https?://|www\.)\S+(?:\s+(?:[\w-]*\.?(?:org|com|net|edu|gov|io|us)\b\S*|/\S+|\d{1,8}(?![\w/.])))*)", 1, 0.9),
        ], name="UrlOcrRecognizer", flags=re.IGNORECASE),
        R("HOSPITAL", [
            (r"\b((?:St\.\s+)?(?:[A-Z][a-z]+\s+){1,4}(?:Memorial\s+)?(?:Regional\s+)?"
             r"(?:Hospital|Medical\s+Center|Health\s+(?:System|Center)|Clinic|Infirmary|"
             r"Rehabilitation\s+Center|Nursing\s+Home|Healthcare))\b", 1, 0.85),
        ], name="FacilityRecognizer"),
    ]
