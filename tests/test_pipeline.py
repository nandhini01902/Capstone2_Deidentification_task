"""Unit tests: run with `pytest -q`."""
import logging

import pandas as pd
import pytest

logging.getLogger("tldextract").setLevel(logging.CRITICAL)

from deid.dates import shift_date_string  # noqa: E402
from deid.detector import PhiDetector  # noqa: E402
from deid.pseudonymizer import Pseudonymizer  # noqa: E402
from deid.risk import k_anonymize, k_stats  # noqa: E402
from deid.synth import make_patients  # noqa: E402
from deid.vault import AccessDenied, PseudonymVault, generate_key  # noqa: E402

NOTE = ("Patient: John Smith    MRN: 4482913\nDOB: 03/14/1951  SSN: 123-45-6789\n"
        "Mr. Smith is a 93-year-old man seen on March 3, 2024 at Lakeside Memorial Hospital. "
        "Lives in Springfield. Call (617) 555-0199 or john.smith@gmail.com. "
        "Started metformin 500 mg daily. Follow up with Dr. Alice Wong on 04/02/2024.")


@pytest.fixture(scope="module")
def detector():
    return PhiDetector(spacy_model="en_core_web_sm", clinical_model=None)


@pytest.fixture()
def ps(tmp_path, detector):
    v = PseudonymVault(tmp_path / "v.enc", key=generate_key(), authorized_users=["alice"])
    return Pseudonymizer(v, detector)


def test_detects_all_phi(detector):
    found = " | ".join(s.text for s in detector.detect(NOTE))
    for phi in ["John Smith", "4482913", "03/14/1951", "123-45-6789", "Smith", "93",
                "March 3, 2024", "Lakeside Memorial Hospital", "Springfield", "(617) 555-0199",
                "john.smith@gmail.com", "Alice Wong", "04/02/2024"]:
        assert phi in found, phi
    assert "metformin" not in found


def test_consistency_and_round_trip(ps):
    a = ps.deidentify(NOTE, "d1", scope="p1")
    b = ps.deidentify(NOTE, "d2", scope="p1")
    assert a.text == b.text                      # same entity -> same pseudonym
    assert "John Smith" not in a.text and "123-45-6789" not in a.text
    assert "metformin 500 mg" in a.text          # clinical content untouched
    assert ps.reidentify(a.text, a.manifest, "alice") == NOTE


def test_unauthorised_and_wrong_key(ps, tmp_path):
    r = ps.deidentify(NOTE, "d1")
    with pytest.raises(AccessDenied):
        ps.reidentify(r.text, r.manifest, "mallory")
    ps.vault.save()
    with pytest.raises(AccessDenied):
        PseudonymVault(ps.vault.path, key=generate_key())


def test_date_shift_preserves_format_and_interval():
    assert shift_date_string("03/14/2024", -10) == "03/04/2024"
    assert shift_date_string("March 14, 2024", -10) == "March 4, 2024"
    assert shift_date_string("2024-03-14", 1) == "2024-03-15"


def test_k_anonymity():
    pts = pd.DataFrame([p.to_row() for p in make_patients(800)])
    rel, levels, info = k_anonymize(pts, k=5)
    assert k_stats(rel)["k_min"] >= 5
