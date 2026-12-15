"""Regression checks for privacy decisions independent of the detector model."""
import json

import pandas as pd
import pytest
from PIL import Image

from deid.cli import main
from deid.image_redaction import audit_residual, redact_image, render_page
from deid.labels import Span, load_allowlist
from deid.metrics import detection_metrics
from deid.pseudonymizer import IntegrityError, Pseudonymizer
from deid.risk import QI_COLS, linkage_attack, risk_report
from deid.utility import utility_check
from deid.vault import AccessDenied, PseudonymVault, generate_key


def test_partial_redaction_counts_as_missed():
    doc = {"text": "Ava-Patel", "spans": [{"start": 0, "end": 9, "label": "PERSON"}]}
    partial = detection_metrics([doc], [[Span(0, 2, "PERSON"), Span(4, 9, "PERSON")]])
    assert partial["recall_per_category"] == {"PERSON": 0.0}
    assert partial["fn_tokens"] == 1
    assert partial["leakage_per_1000_pages"] == 1000
    full = detection_metrics([doc], [[Span(0, 4, "PERSON"), Span(4, 9, "PERSON")]])
    assert full["entity_recall"] == full["precision"] == full["f2"] == 1


def test_signed_document_round_trip_and_fail_closed(tmp_path):
    path, key = tmp_path / "vault.enc", generate_key()
    vault = PseudonymVault(path, key)
    writer = Pseudonymizer(vault)
    original = "MRN: 123456\r\n"
    span = Span(5, 11, "MRN", "123456")
    a = writer.deidentify(original, "a", spans=[span])
    b = writer.deidentify(original, "b", spans=[span])
    empty = writer.deidentify("clinical text", "c", spans=[])
    assert a.text == b.text
    assert "123456" not in a.text
    vault.save()
    restricted = Pseudonymizer(PseudonymVault(path, key))
    for result in (a, empty):
        with pytest.raises(AccessDenied):
            restricted.reidentify(result.text, result.manifest, "alice")

    reader = Pseudonymizer(PseudonymVault(path, key, authorized_users=["alice"]))
    assert reader.reidentify(a.text, a.manifest, "alice") == original
    assert reader.reidentify(empty.text, empty.manifest, "alice") == "clinical text"
    with pytest.raises(IntegrityError):
        reader.reidentify(a.text + "!", a.manifest, "alice")
    with pytest.raises(IntegrityError):
        reader.reidentify(a.text, {**a.manifest, "replacements": []}, "alice")
    legacy = {k: v for k, v in a.manifest.items() if k != "signature"}
    with pytest.raises(IntegrityError):
        reader.reidentify(a.text, legacy, "alice")
    assert reader.reidentify(a.text, legacy, "alice", allow_unsigned=True) == original
    with pytest.raises(AccessDenied):
        PseudonymVault(path, generate_key())
    outcomes = [json.loads(line)["outcome"] for line in vault.audit_log.read_text().splitlines()]
    assert {"DENIED", "OK", "INTEGRITY_ERROR"} <= set(outcomes)


def test_concurrent_vault_writer_cannot_erase_new_mapping(tmp_path):
    path, key = tmp_path / "vault.enc", generate_key()
    first = PseudonymVault(path, key)
    stale = PseudonymVault(path, key)
    Pseudonymizer(first).deidentify("123456", "a", spans=[Span(0, 6, "MRN", "123456")])
    first.save()
    with pytest.raises(RuntimeError, match="Vault changed"):
        stale.save()
    assert PseudonymVault(path, key).entries == first.entries


def test_facility_surrogate_avoids_known_person_name(tmp_path, monkeypatch):
    vault = PseudonymVault(tmp_path / "vault.enc", generate_key())
    ps = Pseudonymizer(vault)
    ps.register_originals([Span(0, 8, "PERSON", "Williams")])
    choices = iter(["Williams General Hospital", "Pine General Hospital"])
    monkeypatch.setattr(ps, "_surrogate", lambda *args: next(choices))
    result = ps.deidentify("Hill Hospital", "a", spans=[Span(0, 13, "HOSPITAL", "Hill Hospital")])
    assert result.text == "Pine General Hospital"


def test_cli_reid_preserves_existing_output_on_failure(tmp_path, monkeypatch):
    from deid import cli

    key = generate_key()
    vault = PseudonymVault(tmp_path / "vault.enc", key)
    result = Pseudonymizer(vault).deidentify("MRN 123456", "a", spans=[Span(4, 10, "MRN", "123456")])
    vault.save()
    source, output = tmp_path / "input.jsonl", tmp_path / "restored.jsonl"
    valid = {"id": "a", "text": result.text, "manifest": result.manifest}
    source.write_text(json.dumps(valid) + "\n" + json.dumps({**valid, "text": "tampered"}) + "\n")
    output.write_text("previous output")
    monkeypatch.setenv("DEID_VAULT_KEY", key)
    monkeypatch.setenv("DEID_AUTHORIZED_USERS", "alice")
    monkeypatch.setattr(cli, "_local_user", lambda: "alice")
    args = ["reid", "--in", str(source), "--out", str(output), "--vault", str(vault.path), "--user", "alice"]
    with pytest.raises(AccessDenied):
        main([*args[:-1], "other"])
    with pytest.raises(IntegrityError):
        main(args)
    assert output.read_text() == "previous output"
    source.write_text(json.dumps(valid) + "\n")
    main(args)
    assert json.loads(output.read_text())["text"] == "MRN 123456"


def test_release_and_attack_include_leap_day_and_empty_release():
    patient = {"first": "Ava", "last": "Patel", "gender": "F", "zip": "01234", "dob": "1992-02-29"}
    patients = pd.DataFrame([
        {**patient, "patient_id": f"p{i}", "age": 32, "admit_date": "2024-02-29"}
        for i in range(5)
    ])
    report, released = risk_report(patients, patients.iloc[:0])
    assert list(released.columns) == QI_COLS
    assert report["after_generalisation"]["k_min"] == 5
    assert report["after_generalisation"]["linkage_success_rate"] == 0
    empty, released = risk_report(patients, patients.iloc[:0], k=6)
    assert released.empty and empty["after_generalisation"]["linkage_success_rate"] is None

    month_release = pd.DataFrame([{"patient_id": "p0", "age_g": "32", "zip_g": "01234",
                                   "gender_g": "F", "admit_g": "2024-02"}])
    monthly = linkage_attack(month_release, {"age": 0, "zip": 0, "gender": 0, "date": 1}, patients.iloc[:1])
    assert monthly["linkage_success_rate"] == 1


def test_image_redaction_maps_detected_ocr_words_without_gold(tmp_path, monkeypatch):
    import deid.image_redaction as images

    original, redacted = tmp_path / "original.png", tmp_path / "redacted.png"
    text = "Name: Patel"
    gold = render_page(text, [{"start": 6, "end": 11, "label": "PERSON"}], original)
    assert len(audit_residual(original, gold, original)) == 1
    x0, y0, x1, y1 = gold[0]["box"]
    words = [
        {"text": "Name:", "left": 60, "top": y0, "width": x0 - 65, "height": y1 - y0,
         "conf": 99, "line": (1, 1, 1)},
        {"text": "Patel", "left": x0, "top": y0, "width": x1 - x0, "height": y1 - y0,
         "conf": 99, "line": (1, 1, 1)},
    ]

    class Detector:
        def detect(self, text):
            assert text == "Name: Patel"
            return [Span(6, 11, "PERSON", "Patel")]

    monkeypatch.setattr(images, "ocr_words", lambda img: words)
    result = redact_image(original, Detector(), redacted, max_passes=1)
    assert len(result.boxes) == 1
    assert audit_residual(redacted, gold, original) == []
    with Image.open(redacted) as page:
        assert "exif" not in page.info


def test_utility_reports_gold_support_per_field():
    text = "metformin 500 mg"
    gold = [[("MEDICATION", "metformin"), ("DOSE", "metformin 500 mg")]]
    report = utility_check([text], ["metformin"], gold)
    assert report["before"]["f1"] == 1
    assert report["by_field"]["DOSE"]["after"]["f1"] == 0
    assert utility_check([text], [text], [[]])["utility_loss_points"] is None
    assert "metformin" in load_allowlist()


def test_evaluation_reports_unaudited_images_and_baseline(tmp_path, monkeypatch):
    from deid import cli, synth

    class Detector:
        clinical = None
        sources = ["test-fixture"]

        def detect(self, text):
            return [Span(5, 11, "MRN", "123456")]

    patient = {"first": "Ava", "last": "Patel", "gender": "F", "zip": "12345", "dob": "1990-01-01",
               "age": 34, "admit_date": "2024-01-01", "ssn": "123-45-6789", "mrn": "123456"}
    patients = [{**patient, "patient_id": f"p{i}"} for i in range(5)]

    class Decoy:
        def to_row(self):
            return {**patient, "patient_id": "decoy"}

    def generate(out, count, seed):
        out.mkdir()
        pd.DataFrame(patients).to_csv(out / "patients.csv", index=False)
        record = {"text": "MRN: 123456 metformin", "spans": [{"start": 5, "end": 11, "label": "MRN"}],
                  "key_fields": [["MEDICATION", "metformin"]]}
        rows = [{**record, "id": row["patient_id"], "patient_id": row["patient_id"]} for row in patients]
        (out / "notes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    monkeypatch.setattr(cli, "_detector", lambda args: Detector())
    monkeypatch.setattr(synth, "generate", generate)
    monkeypatch.setattr(synth, "make_patients", lambda count, seed: [Decoy()])
    monkeypatch.setenv("DEID_VAULT_KEY", generate_key())
    with pytest.raises(SystemExit) as exc:
        main(["evaluate", "--out", str(tmp_path), "-n", "5", "--images", "0", "--no-clinical-ner"])
    assert exc.value.code == 1
    report = json.loads((tmp_path / "validation_report.json").read_text(encoding="utf-8"))
    assert report["pseudonyms"]["round_trip_docs_ok"] == 5
    assert report["images"]["image_residual_rate"] is None
    assert report["clinical_ner_enabled"] is False
    assert report["all_targets_verified"] is False
