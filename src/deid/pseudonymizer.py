"""Consistent, reversible pseudonymisation of detected PHI."""
from __future__ import annotations

import re
import hmac
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING

from .dates import shift_date_string
from .labels import TITLES, Span
from .vault import PseudonymVault

if TYPE_CHECKING:
    from .detector import PhiDetector

log = logging.getLogger(__name__)

@lru_cache(maxsize=1)
def _name_pools():
    """Surrogate name pools drawn from several English-language Faker locales (thousands of
    names), so the pool does not run out after the real names in the corpus are excluded."""
    import importlib
    from faker.providers.person.en_US import Provider as _PersonProvider
    first, last = set(_PersonProvider.first_names_male) | set(_PersonProvider.first_names_female), \
        set(_PersonProvider.last_names)
    for loc in ("en_GB", "en_IE", "en_AU", "en_CA", "en_NZ", "en_IN", "en_PH"):
        try:
            prov = importlib.import_module(f"faker.providers.person.{loc}").Provider
        except ImportError:
            continue
        for attr in ("first_names", "first_names_male", "first_names_female"):
            first |= set(getattr(prov, attr, ()) or ())
        last |= set(getattr(prov, "last_names", ()) or ())
    ok = lambda n: n.isascii() and n.replace("-", "").replace("'", "").isalpha() and len(n) > 1  # noqa: E731
    return sorted(n for n in first if ok(n)), sorted(n for n in last if ok(n)), {
        name.lower() for name in first if ok(name)
    }


_SYL = ["bar", "ven", "dor", "lin", "mar", "tel", "ros", "kan", "wil", "har", "son", "ley", "ford",
        "ton", "by", "wick", "more", "dale", "ridge", "well"]
UNIQUE_TYPES = {"PERSON", "PHONE", "EMAIL", "SSN", "MRN", "ID", "ADDRESS", "LOCATION",
                "ZIP", "HOSPITAL", "URL", "IP"}


class IntegrityError(ValueError):
    pass


@dataclass
class DeidResult:
    doc_id: str
    text: str
    manifest: dict
    spans: list[Span] = field(default_factory=list)   # detected spans in the ORIGINAL text
    alignment: list[dict] = field(default_factory=list)  # orig offsets -> entry id (in memory only)


def _norm(v: str) -> str:
    """Order-insensitive normal form: 'SMITH, John' == 'John Smith'."""
    return " ".join(sorted(re.findall(r"[a-z0-9]+", v.lower())))


def _match_case(src: str, out: str) -> str:
    if src.isupper() and len(src) > 1:
        return out.upper()
    if src.islower():
        return out.lower()
    return out


class Pseudonymizer:
    def __init__(self, vault: PseudonymVault, detector: PhiDetector | None = None):
        self.vault = vault
        self.detector = detector
        self._fake = None

    # ---------------------------------------------------------------- forward
    def register_originals(self, spans: list[Span]):
        """Record real values so they are never handed out as surrogates (a surrogate that equals
        a real person's name or address elsewhere in the corpus would point at that person)."""
        tokens = self.vault.used.setdefault("ORIGINAL_NAME_TOKEN", set())
        values = self.vault.used.setdefault("ORIGINAL_VALUE", set())
        for sp in spans:
            values.add(_norm(sp.text))
            if sp.label == "PERSON":
                tokens.update(t.lower() for t in re.findall(r"[A-Za-z][A-Za-z'-]+", sp.text))

    def deidentify_batch(self, docs: list[dict]) -> list[DeidResult]:
        """Detect in every document first, register all real names, then pseudonymise.
        docs: [{"id", "text", optional "patient_id"}]"""
        detected = []
        for index, doc in enumerate(docs, start=1):
            detected.append(self.detector.detect(doc["text"]))
            if index % 100 == 0:
                log.info("Detected PHI in %d/%d notes", index, len(docs))
        for spans in detected:
            self.register_originals(spans)
        return [self.deidentify(d["text"], d["id"], scope=d.get("patient_id"), spans=sp)
                for d, sp in zip(docs, detected)]

    def deidentify(self, text: str, doc_id: str, scope: str | None = None,
                   spans: list[Span] | None = None) -> DeidResult:
        scope = scope or doc_id
        if spans is None:
            spans = self.detector.detect(text)
            self.register_originals(spans)
        out, repl, align, cursor = [], [], [], 0
        pos = 0
        for sp in sorted(spans, key=lambda s: s.start):
            if sp.start < cursor:
                continue
            out.append(text[cursor:sp.start])
            pos += sp.start - cursor
            eid, pseudo = self._pseudonym_for(sp.text, sp.label, scope)
            out.append(pseudo)
            repl.append({"start": pos, "end": pos + len(pseudo), "entry_id": eid, "type": sp.label})
            align.append({"orig_start": sp.start, "orig_end": sp.end, "entry_id": eid})
            pos += len(pseudo)
            cursor = sp.end
        out.append(text[cursor:])
        manifest = {"doc_id": doc_id, "scope_hash": self.vault.entry_id("scope", "", scope),
                    "replacements": repl}
        deidentified = "".join(out)
        manifest["signature"] = self.vault.sign_document(deidentified, manifest)
        return DeidResult(doc_id, deidentified, manifest, spans, align)

    def _pseudonym_for(self, value: str, typ: str, scope: str) -> tuple[str, str]:
        # Dates are scoped per patient (each patient has its own shift). Everything else is global
        # and keyed on the value only, so "Hernandez" gets the same pseudonym even if one detector
        # labelled it PERSON and another LOCATION.
        scope_key = scope if typ == "DATE" else "global"
        eid = self.vault.entry_id(scope_key, "DATE" if typ == "DATE" else "ANY", value)
        if eid in self.vault.entries:
            return eid, self.vault.entries[eid]["pseudonym"]
        real_values = self.vault.used.get("ORIGINAL_VALUE", set())
        real_names = self.vault.used.get("ORIGINAL_NAME_TOKEN", set())
        for attempt in range(200):
            cand = self._surrogate(value, typ, scope, eid, attempt)
            if typ not in UNIQUE_TYPES:
                break
            # distinct originals must never share a pseudonym, and a pseudonym must differ from its source
            cand_norm = _norm(cand)
            if typ in {"ADDRESS", "HOSPITAL", "LOCATION"} and real_names.intersection(cand_norm.split()):
                continue
            if cand != value and cand_norm not in real_values and self.vault.reserve(typ, cand):
                break
        else:
            cand = f"[{typ}-{eid[:8]}]"
        self.vault.entries[eid] = {"type": typ, "scope": scope_key, "original": value, "pseudonym": cand}
        return eid, cand

    # ------------------------------------------------------------ surrogates
    def _rng_int(self, *parts) -> int:
        return self.vault.hmac_int(*map(str, parts))

    def _format_preserving(self, value: str, seed: int) -> str:
        import random
        r = random.Random(seed)
        out = []
        for i, ch in enumerate(value):
            if ch.isdigit():
                out.append(str(r.randint(1 if i == 0 else 0, 9)))
            elif ch.isalpha():
                c = chr(r.randint(65, 90))
                out.append(c if ch.isupper() else c.lower())
            else:
                out.append(ch)
        return "".join(out)

    def _name_token(self, tok: str) -> str:
        key = tok.lower()
        if key in self.vault.token_map:
            return _match_case(tok, self.vault.token_map[key])
        originals = self.vault.used.get("ORIGINAL_NAME_TOKEN", set())
        first_names, last_names, first_set = _name_pools()
        primary = first_names if key in first_set else last_names
        combined = last_names + first_names
        for attempt in range(3000):
            pool = primary if attempt < 200 else combined
            cand = pool[self._rng_int("name-token", key, attempt) % len(pool)]
            # never the source itself, never a real name seen in the data
            if cand.lower() == key or cand.lower() in originals:
                continue
            if self.vault.reserve("NAME_TOKEN", cand.lower()):  # prefer one surrogate per real token
                break
        else:
            # pools exhausted: build a synthetic, non-real-looking-but-plausible name from syllables
            n = self._rng_int("name-token-syl", key)
            while True:
                cand = "".join(_SYL[(n >> (5 * i)) % len(_SYL)] for i in range(3)).capitalize()
                if cand.lower() not in originals and self.vault.reserve("NAME_TOKEN", cand.lower()):
                    break
                n = self._rng_int("name-token-syl", key, n)
        self.vault.token_map[key] = cand
        return _match_case(tok, cand)

    def _surrogate(self, value: str, typ: str, scope: str, eid: str, attempt: int) -> str:
        seed = self._rng_int("surrogate", eid, attempt)
        if typ == "PERSON":
            parts = re.split(r"([\s,]+)", value)
            out = []
            for p in parts:
                core = p.strip(".")
                if not core or not core[0].isalpha():
                    out.append(p)
                elif core.lower() in TITLES:
                    out.append(p)
                elif len(core) == 1:  # initial
                    out.append(p.replace(core, chr(65 + seed % 26)))
                else:
                    out.append(p.replace(core, self._name_token(core)))
            cand = "".join(out)
            if attempt:  # rare collision of the whole name: add a disambiguating middle initial
                cand = f"{cand} {chr(65 + (seed % 26))}."
            return cand
        if typ == "DATE":
            offset = -(self._rng_int("date-shift", scope) % 335 + 30)
            shifted = shift_date_string(value, offset)
            return shifted if shifted else f"[DATE-{eid[:6]}]"
        if typ == "AGE":
            return "[AGE-OVER-89]"
        if typ in ("PHONE", "SSN", "MRN", "ID", "ZIP"):
            return self._format_preserving(value, seed)
        if self._fake is None:
            from faker import Faker
            self._fake = Faker("en_US")
        self._fake.seed_instance(seed)
        if typ == "EMAIL":
            return f"{self._fake.user_name()}{seed % 1000}@example.org"
        if typ == "URL":
            return f"https://example.org/r/{eid[:10]}"
        if typ == "IP":
            return f"10.{seed % 256}.{(seed >> 8) % 256}.{(seed >> 16) % 256}"
        if typ == "ADDRESS":
            return self._fake.street_address()
        if typ == "LOCATION":
            return self._fake.city()
        if typ == "HOSPITAL":
            return self._fake.random_element([
                f"{self._fake.last_name()} Memorial Hospital", f"{self._fake.city()} Medical Center",
                f"{self._fake.last_name()} General Hospital"])
        return f"[{typ}-{eid[:6]}]"

    # ---------------------------------------------------------------- reverse
    def reidentify(self, deid_text: str, manifest: dict, user: str, *, allow_unsigned: bool = False) -> str:
        """Authorised re-identification: needs the vault key AND an authorised user."""
        doc_id = manifest.get("doc_id", "")
        self.vault.authorize(user, doc_id)
        unsigned = {key: value for key, value in manifest.items() if key != "signature"}
        signature = manifest.get("signature")
        if "signature" in manifest:
            valid = isinstance(signature, str) and signature.isascii() and hmac.compare_digest(
                signature, self.vault.sign_document(deid_text, unsigned)
            )
        else:
            valid = allow_unsigned
        if not valid:
            self.vault._audit(user, doc_id, "INTEGRITY_ERROR")
            raise IntegrityError("Document text and manifest failed authentication.")

        text = deid_text
        previous_start = len(text)
        try:
            for r in sorted(manifest["replacements"], key=lambda r: -r["start"]):
                start, end = r["start"], r["end"]
                entry = self.vault.lookup(r["entry_id"], user, doc_id)
                if not 0 <= start < end <= previous_start or text[start:end] != entry["pseudonym"]:
                    raise IntegrityError("Manifest offsets or pseudonym do not match the document.")
                text = text[:start] + entry["original"] + text[end:]
                previous_start = start
        except (KeyError, TypeError, ValueError) as exc:
            self.vault._audit(user, doc_id, "INTEGRITY_ERROR")
            raise IntegrityError("Invalid replacement manifest.") from exc
        self.vault._audit(user, doc_id, "OK", len(manifest["replacements"]))
        return text
