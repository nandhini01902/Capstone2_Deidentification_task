"""Command line interface.

  deid keygen                                   create a vault key
  deid synth     --out data/synthetic -n 500    synthetic notes + patients with gold labels
  deid deid      --in notes.jsonl --out out/    de-identify notes (text + manifest)
  deid reid      --in out/notes.deid.jsonl --vault out/vault.enc --out reid.jsonl
  deid redact    --in page.png --out page_redacted.png   (or a folder / .pdf)
  deid risk      --patients patients.csv --out out/
  deid evaluate  --out reports/                 run the full validation scorecard
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

logging.getLogger("tldextract").setLevel(logging.CRITICAL)
logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)
log = logging.getLogger("deid")

TARGETS = [  # metric key, label, comparison, target, display target
    ("recall", "PHI recall (overall entities)", ">=", 0.99, ">= 0.99"),
    ("recall_min_category", "PHI recall (worst category)", ">=", 0.99, ">= 0.99"),
    ("precision", "Precision", ">=", 0.90, ">= 0.90"),
    ("f2", "F2 score", ">=", 0.97, ">= 0.97"),
    ("leakage_per_1000_pages", "Leakage rate (PHI per 1,000 pages)", "==", 0, "Trending to 0 (run gate: 0)"),
    ("image_residual_rate", "Image residual rate (audited sample)", "==", 0.0, "0"),
    ("pseudonym_consistency", "Pseudonym consistency", ">=", 1.0, "100%"),
    ("round_trip_accuracy", "Round-trip accuracy", ">=", 1.0, "100%"),
    ("k_min", "k-anonymity (min class size)", ">=", 5, "k >= 5"),
    ("linkage_success_rate", "Linkage attack success rate", "<=", 0.01, "<= 1%"),
    ("utility_loss_points", "Utility loss (key-field F1 points)", "<=", 2.0, "<= 2 points"),
]


def _vault(path: Path, users=None, *, key=None):
    from .vault import PseudonymVault
    return PseudonymVault(path, key=key, authorized_users=users)


def _write_jsonl(path, rows, *, before_publish=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.close()
            if before_publish is not None:
                before_publish()
            temporary.replace(path)
        finally:
            f.close()
            temporary.unlink(missing_ok=True)


def _detector(args):
    from .detector import PhiDetector
    return PhiDetector(spacy_model=args.spacy_model,
                       clinical_model=None if args.no_clinical_ner else args.clinical_model,
                       device=args.clinical_device)


def _local_user():
    if os.name == "nt":
        return os.getlogin()
    import pwd
    return pwd.getpwuid(os.geteuid()).pw_name


# ----------------------------------------------------------------------------- commands
def cmd_keygen(args):
    from .vault import generate_key
    print(generate_key())
    print("\nStore this securely, then:  export DEID_VAULT_KEY=<key>   (PowerShell: $env:DEID_VAULT_KEY=\"<key>\")",
          file=sys.stderr)


def cmd_synth(args):
    from .synth import generate
    print(json.dumps(generate(args.out, args.n, args.seed), indent=2))


def cmd_deid(args):
    from .pseudonymizer import Pseudonymizer
    from .synth import load_notes
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vault = _vault(out / "vault.enc")
    ps = Pseudonymizer(vault, _detector(args))
    src = Path(args.inp)
    docs = load_notes(src) if src.suffix.lower() == ".jsonl" else [
        {"id": "document-1", "text": src.read_bytes().decode("utf-8")}
    ]
    results = ps.deidentify_batch(docs)
    _write_jsonl(out / "notes.deid.jsonl",
                 ({"id": r.doc_id, "text": r.text, "manifest": r.manifest} for r in results),
                 before_publish=vault.save)
    print(f"De-identified {len(docs)} document(s) -> {out / 'notes.deid.jsonl'} (vault: {out / 'vault.enc'})")


def cmd_reid(args):
    from .pseudonymizer import Pseudonymizer
    from .synth import load_notes
    from .vault import AccessDenied
    path = Path(args.vault)
    if not path.is_file():
        raise FileNotFoundError("Encrypted vault file was not found.")
    users = [user.strip() for user in os.environ.get("DEID_AUTHORIZED_USERS", "").split(",") if user.strip()]
    vault = _vault(path, users=users)
    user = _local_user()
    if args.user is not None and args.user != user:
        vault._audit(user, "", "DENIED")
        raise AccessDenied("The requested username does not match the operating-system account.")
    vault.authorize(user, "")
    ps = Pseudonymizer(vault)

    def restored():
        for d in load_notes(args.inp):
            manifest = d["manifest"]
            text = ps.reidentify(d["text"], manifest, user, allow_unsigned=args.allow_unsigned)
            yield {"id": manifest["doc_id"], "text": text}

    _write_jsonl(Path(args.out), restored())
    print(f"Re-identified -> {args.out} (audit log: {vault.audit_log})")


def cmd_redact(args):
    from .image_redaction import redact_image, redact_pdf
    det = _detector(args)
    src, out = Path(args.inp), Path(args.out)
    if src.suffix.lower() == ".pdf":
        if src.resolve() == out.resolve():
            raise ValueError("Redaction output must differ from the input PDF.")
        redact_pdf(src, det, out)
        print(f"Redacted PDF -> {out}")
        return
    files = sorted(p for p in src.iterdir()
                   if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff")) \
        if src.is_dir() else [src]
    if not files:
        raise ValueError("No supported images in the input directory.")
    if src.is_dir():
        stems = [file.stem.casefold() for file in files]
        if len(stems) != len(set(stems)):
            raise ValueError("Image input names must have distinct stems.")
    for f in files:
        dst = out / f"{f.stem}_redacted.png" if src.is_dir() else out
        if dst.resolve() == f.resolve():
            raise ValueError("Redaction output must differ from the input image.")
        r = redact_image(f, det, dst)
        print(f"{f.name}: {len(r.boxes)} boxes, {r.passes} pass(es) -> {dst}")


def cmd_risk(args):
    from .risk import risk_report
    from .synth import make_patients
    pts = pd.read_csv(args.patients, dtype={"zip": str})
    decoys = pd.DataFrame([p.to_row() for p in make_patients(len(pts) * args.decoy_factor, seed=args.seed + 99)],
                          columns=pts.columns)
    decoys["patient_id"] = "D" + decoys["patient_id"]
    report, released = risk_report(pts, decoys, k=args.k)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    released.to_csv(out / "release_k_anonymous.csv", index=False)
    (out / "risk_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


# ----------------------------------------------------------------------------- evaluate
def cmd_evaluate(args):
    from .image_redaction import audit_residual, redact_image, render_page
    from .labels import PHI_CATEGORIES
    from .metrics import detection_metrics, literal_survivors, pseudonym_consistency
    from .pseudonymizer import Pseudonymizer
    from .risk import risk_report
    from .synth import generate, load_notes, make_patients
    from .utility import utility_check
    from .vault import ENV_KEY, AccessDenied, PseudonymVault, generate_key

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    vault_path = out / "vault.enc"
    key = os.environ.get(ENV_KEY)
    if not key and vault_path.exists():
        raise ValueError("An existing evaluation vault requires its key or a new --out directory.")
    key = key or generate_key()
    vault = _vault(vault_path, users=["authorized_analyst"], key=key)
    data_dir = Path(args.data) if args.data else out / "synthetic"
    if args.data is None:
        log.info("Generating %d synthetic patients in %s", args.n, data_dir)
        generate(data_dir, args.n, args.seed)
    docs = load_notes(data_dir / "notes.jsonl")
    if not docs or not any(d["spans"] for d in docs):
        raise ValueError("Evaluation requires documents with annotated PHI spans.")

    # 1) detection + pseudonymisation -----------------------------------------------
    det = _detector(args)
    ps = Pseudonymizer(vault, det)
    log.info("De-identifying %d notes with %s", len(docs), det.sources)
    results = ps.deidentify_batch(docs)
    _write_jsonl(out / "notes.deid.jsonl",
                 ({"id": r.doc_id, "text": r.text, "manifest": r.manifest} for r in results),
                 before_publish=vault.save)
    det_m = detection_metrics(docs, [r.spans for r in results])
    det_m["categories_without_gold"] = sorted(set(PHI_CATEGORIES) - det_m["recall_per_category"].keys())
    survivors = literal_survivors(docs, [r.text for r in results])

    # 2) consistency + round trip ------------------------------------------------------
    vault2 = _vault(vault_path, users=["authorized_analyst"], key=key)
    ps2 = Pseudonymizer(vault2)
    cons = pseudonym_consistency(docs, results, vault2)
    rt_ok = sum(ps2.reidentify(r.text, r.manifest, "authorized_analyst") == d["text"]
                for d, r in zip(docs, results))
    try:
        ps2.reidentify(results[0].text, results[0].manifest, "intruder")
        access_control = "FAILED - unauthorised user could re-identify"
        access_denied = False
    except AccessDenied:
        access_control = "OK - unauthorised user denied and logged"
        access_denied = True
    try:
        PseudonymVault(vault_path, key=generate_key())
        wrong_key = "FAILED - vault opened with wrong key"
        wrong_key_denied = False
    except AccessDenied:
        wrong_key = "OK - wrong key cannot open vault"
        wrong_key_denied = True

    # 3) images ------------------------------------------------------------------------
    img_dir = out / "images"
    n_img = min(args.images, len(docs))
    residual_pages, residual_words, gold_words = 0, 0, 0
    image_audit = []
    for index, d in enumerate(docs[:n_img], start=1):
        page = img_dir / f"page-{index:04d}.png"
        gold = render_page(d["text"], d["spans"], page, max_lines=None)
        red = redact_image(page, det, img_dir / f"page-{index:04d}_redacted.png")
        res = audit_residual(red.out_path, gold, page)
        gold_words += len(gold)
        residual_words += len(res)
        residual_pages += bool(res)
        image_audit.append({"page": page.name, "gold_phi_words": len(gold),
                            "redaction_boxes": len(red.boxes), "residual_words": res})
        if index == n_img or index % 20 == 0:
            log.info("Audited %d/%d image pages", index, n_img)
    img_m = {"audited_pages": n_img, "gold_phi_words": gold_words, "residual_words": residual_words,
             "pages_with_residual": residual_pages,
             "pages": image_audit,
             "image_residual_rate": residual_pages / n_img if gold_words else None}

    # 4) re-identification risk ----------------------------------------------------------
    pts = pd.read_csv(data_dir / "patients.csv", dtype={"zip": str})
    decoys = pd.DataFrame([p.to_row() for p in make_patients(len(pts) * 3, seed=args.seed + 99)])
    decoys["patient_id"] = "D" + decoys["patient_id"]
    risk, released = risk_report(pts, decoys, k=args.k)
    released.to_csv(out / "release_k_anonymous.csv", index=False)
    deid_blob = "\n".join(r.text for r in results)
    import re as _re
    found = lambda v: _re.search(rf"(?<![\w-]){_re.escape(str(v))}(?![\w-])", deid_blob) is not None  # noqa: E731
    direct_hits = sum(1 for _, p in pts.iterrows()
                      if found(f"{p['first']} {p['last']}") or found(f"{str(p['last']).upper()}, {p['first']}")
                      or found(p["ssn"]) or found(p["mrn"]))
    risk["direct_identifier_linkage_on_notes"] = {
        "patients": len(pts), "patients_with_name_ssn_or_mrn_in_output": direct_hits}

    # 5) utility --------------------------------------------------------------------------
    util = utility_check([d["text"] for d in docs], [r.text for r in results],
                         [d.get("key_fields", []) for d in docs])

    # ----------------------------------------------------------------------- report
    values = {
        "recall": det_m["entity_recall"], "recall_min_category": min(det_m["recall_per_category"].values()),
        "precision": det_m["precision"], "f2": det_m["f2"],
        "leakage_per_1000_pages": det_m["leakage_per_1000_pages"],
        "image_residual_rate": img_m["image_residual_rate"],
        "pseudonym_consistency": cons["consistency"],
        "round_trip_accuracy": rt_ok / len(docs),
        "k_min": risk["after_generalisation"]["k_min"],
        "linkage_success_rate": risk["after_generalisation"]["linkage_success_rate"],
        "utility_loss_points": util["utility_loss_points"],
    }
    hist_path = out / "leakage_history.csv"
    rows = []
    for key, label, op, tgt, disp in TARGETS:
        v = values[key]
        if v is None:
            ok = None
        elif op == ">=":
            ok = v >= tgt
        elif op == "<=":
            ok = v <= tgt
        elif op == "==":
            ok = v == tgt
        else:
            ok = v == 0
        rows.append({"metric": label, "value": v, "target": disp, "pass": None if ok is None else bool(ok)})

    full = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "documents": len(docs), "detector_sources": det.sources,
            "configuration": {"seed": args.seed, "spaCy_model": args.spacy_model,
                              "clinical_device": args.clinical_device,
                              "corpus": "supplied" if args.data else "generated"},
            "runtime_seconds": round(time.time() - t0, 1), "scorecard": rows,
            "detection": det_m, "literal_phi_strings_surviving": survivors,
            "pseudonyms": {**cons, "round_trip_docs_ok": rt_ok, "access_control": access_control,
                           "wrong_key": wrong_key},
            "images": img_m, "risk": risk, "utility": util,
            "clinical_ner_enabled": bool(det.clinical),
            "all_targets_verified": bool(det.clinical and access_denied and wrong_key_denied and direct_hits == 0
                                         and risk["after_generalisation"]["suppression_limit_met"]
                                         and all(r["pass"] is True for r in rows))}
    (out / "validation_report.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    markdown = _markdown(full)
    (out / "validation_report.md").write_text(markdown, encoding="utf-8")
    encoding = sys.stdout.encoding or "utf-8"
    print(markdown.encode(encoding, errors="backslashreplace").decode(encoding))
    sys.exit(0 if full["all_targets_verified"] else 1)


def _fmt(v):
    if v is None:
        return "Unaudited"
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def _percent(value):
    return f"{value:.2%}" if value is not None else "Unverified"


def _markdown(r: dict) -> str:
    L = [f"# De-identification validation report", "",
         f"Run: {r['run_at']} · documents: {r['documents']} · sources: {', '.join(r['detector_sources'])} · "
         f"runtime: {r['runtime_seconds']} s", "",
         "## Scorecard", "", "| Metric | Value | Target | Result |", "|---|---|---|---|"]
    for row in r["scorecard"]:
        status = "UNVERIFIED" if row["pass"] is None else ("PASS" if row["pass"] else "FAIL")
        L.append(f"| {row['metric']} | {_fmt(row['value'])} | {row['target']} | {status} |")
    d = r["detection"]
    L += ["", "## Detection", "", f"Token-level TP/FP/FN: {d['tp_tokens']} / {d['fp_tokens']} / {d['fn_tokens']}",
          f"Leaked entities: {d['leaked_entities']} of {d['gold_entities']} {d['leaked_by_category'] or ''}",
          f"Gold PHI strings surviving verbatim in output: {r['literal_phi_strings_surviving']}", "",
          "| Category | Gold entities | Recall |", "|---|---:|---:|"]
    L += [f"| {c} | {d['gold_entities_per_category'][c]} | {v:.4f} |"
          for c, v in d["recall_per_category"].items()]
    if d["categories_without_gold"]:
        L += ["", "Categories without gold examples • " + ", ".join(d["categories_without_gold"])]
    p = r["pseudonyms"]
    L += ["", "## Pseudonyms and re-identification", "",
          f"Multi-mention entities checked: {p['entities_checked']} ({p['entities_consistent']} consistent); "
          f"name tokens checked: {p['name_tokens_checked']} ({p['name_tokens_consistent']} consistent)",
          f"Round trip: {p['round_trip_docs_ok']}/{r['documents']} documents restored exactly",
          f"Access control: {p['access_control']}", f"Vault encryption: {p['wrong_key']}"]
    i = r["images"]
    L += ["", "## Image redaction", "",
          f"Audited pages: {i['audited_pages']} · gold PHI words: {i['gold_phi_words']} · "
          f"residual words: {i['residual_words']} · pages with residual: {i['pages_with_residual']}"]
    rk = r["risk"]
    b, a = rk["before_generalisation"], rk["after_generalisation"]
    L += ["", "## Re-identification risk", "", f"Quasi-identifiers: {', '.join(rk['quasi_identifiers'])}", "",
          "| | Raw QIs | After k-anonymisation |", "|---|---|---|",
          f"| k (min class size) | {b['k_min']} | {a['k_min']} |",
          f"| Unique records | {b['records_unique']} | {a['records_unique']} |",
          f"| Max prosecutor risk | {b['prosecutor_risk_max']} | {a['prosecutor_risk_max']} |",
          f"| Linkage attack success | {_percent(b['linkage_success_rate'])} | {_percent(a['linkage_success_rate'])} |",
          f"| Expected random-guess linkage | {_percent(b['uniform_guess_expected_success_rate'])} | "
          f"{_percent(a['uniform_guess_expected_success_rate'])} |",
          f"| Attacker claims / correct | {b['attacker_claims']} / {b['correct_reidentifications']} | "
          f"{a['attacker_claims']} / {a['correct_reidentifications']} |",
          "", f"Generalisation levels: {a['levels']} · suppressed records: {a['suppressed_records']} "
          f"({a['suppression_rate']:.1%})",
          f"Direct-identifier scan of de-identified notes: "
          f"{rk['direct_identifier_linkage_on_notes']['patients_with_name_ssn_or_mrn_in_output']} patients found"]
    u = r["utility"]
    L += ["", "## Utility", "", "| | Precision | Recall | F1 |", "|---|---|---|---|",
          f"| Original text | {u['before']['precision']:.4f} | {u['before']['recall']:.4f} | {u['before']['f1']:.4f} |",
          f"| De-identified text | {u['after']['precision']:.4f} | {u['after']['recall']:.4f} | {u['after']['f1']:.4f} |",
          "", f"Utility loss (F1 points) {_fmt(u['utility_loss_points'])}",
          "", "Full capstone validation passed." if r["all_targets_verified"] else
          "Full capstone validation remains unverified."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="deid", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def det_args(p):
        p.add_argument("--spacy-model", default="en_core_web_sm")
        p.add_argument("--clinical-model", default="obi/deid_roberta_i2b2")
        p.add_argument("--no-clinical-ner", action="store_true", help="skip the transformer model")
        p.add_argument("--clinical-device", type=int, default=-1, help="-1 for CPU, 0 for the first GPU")

    sub.add_parser("keygen").set_defaults(fn=cmd_keygen)
    p = sub.add_parser("synth"); p.add_argument("--out", default="data/synthetic")
    p.add_argument("-n", type=int, default=500); p.add_argument("--seed", type=int, default=7); p.set_defaults(fn=cmd_synth)
    p = sub.add_parser("deid"); p.add_argument("--in", dest="inp", required=True); p.add_argument("--out", required=True)
    det_args(p); p.set_defaults(fn=cmd_deid)
    p = sub.add_parser("reid"); p.add_argument("--in", dest="inp", required=True); p.add_argument("--out", required=True)
    p.add_argument("--vault", required=True)
    p.add_argument("--user", help="assert the current operating-system account name")
    p.add_argument("--allow-unsigned", action="store_true", help="restore trusted legacy manifests")
    p.set_defaults(fn=cmd_reid)
    p = sub.add_parser("redact"); p.add_argument("--in", dest="inp", required=True); p.add_argument("--out", required=True)
    det_args(p); p.set_defaults(fn=cmd_redact)
    p = sub.add_parser("risk"); p.add_argument("--patients", required=True); p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=5); p.add_argument("--decoy-factor", type=int, default=3)
    p.add_argument("--seed", type=int, default=7); p.set_defaults(fn=cmd_risk)
    p = sub.add_parser("evaluate"); p.add_argument("--out", default="reports")
    p.add_argument("--data", help="folder with notes.jsonl + patients.csv (default: generate synthetic)")
    p.add_argument("-n", type=int, default=500); p.add_argument("--seed", type=int, default=7)
    p.add_argument("--images", type=int, default=25, help="pages in the audited image sample")
    p.add_argument("--k", type=int, default=5); det_args(p); p.set_defaults(fn=cmd_evaluate)

    args = ap.parse_args(argv)
    for field, minimum in (("n", 1), ("images", 0), ("k", 1), ("decoy_factor", 0)):
        if hasattr(args, field) and getattr(args, field) < minimum:
            ap.error(f"{field} must be at least {minimum}")
    logging.basicConfig(level=logging.INFO if args.verbose or args.cmd == "evaluate" else logging.WARNING,
                        format="%(levelname)s %(message)s")
    logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)
    args.fn(args)


if __name__ == "__main__":
    main()
