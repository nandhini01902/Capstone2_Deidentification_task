# Clinical de-identification capstone

The pipeline detects PHI with Presidio, spaCy, custom clinical recognizers, and a clinical transformer. It replaces detected text with stable pseudonyms, encrypts the reversible mapping, and redacts pixels on scanned pages using OCR word boxes. The benchmark measures text and image leakage, controlled restoration, linkage risk for a generalized patient table, and clinical extraction utility.

See [VALIDATION.md](VALIDATION.md) for the version comparison and observed verification results.

## Final acceptance benchmark

The final model-enabled benchmark was completed successfully on 300 synthetic clinical notes and 30 image pages using seed 41.

| Metric | Final result |
|---|---:|
| Overall PHI recall | 100% |
| Worst-category PHI recall | 100% |
| Precision | 99.65% |
| F2 score | 99.93% |
| PHI leakage | 0 |
| Image residual PHI words | 0 |
| Pseudonym consistency | 100% |
| Exact round-trip restoration | 100% |
| Minimum k-anonymity | 6 |
| Linkage attack success | 0% |
| Utility loss | 0.0606 F1 points |

All 11 validation scorecard checks passed. All 300 notes were restored exactly in the authorized round-trip test, and all 30 audited image pages had zero residual PHI words.

These results apply to the synthetic benchmark and tested configuration. They do not establish that the system is safe for releasing real clinical data without further independent evaluation.

## Included synthetic data

`data/benchmark/notes.jsonl` and `data/benchmark/patients.csv` are the exact inputs from the passing 300-note benchmark. `data/benchmark/pages` contains the 30 original and redacted image pairs from that run. These are generated examples. Evaluation renders the benchmark pages again from the notes with the Tesseract installation on your machine.

## Set up and run on Windows

Use Python 3.12 and install English Tesseract OCR on PATH. If Tesseract is installed elsewhere, set `TESSERACT_CMD` to the executable path. PDF input also requires Poppler on PATH. [Tesseract installation instructions](https://tesseract-ocr.github.io/tessdoc/Installation.html)

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m spacy download en_core_web_sm
& $python -m pytest -q
& $python -m deid.cli evaluate --out reports --data data/benchmark --images 30 --seed 41
```

The clinical model downloads on first use. Use `--clinical-model PATH` for a locally staged model, `--spacy-model PATH` for a local spaCy model, or `--clinical-device 0` with a CUDA-enabled PyTorch installation. CPU is the default. `--no-clinical-ner` and `--images 0` produce partial runs. Full validation needs a model-enabled run with an audited image sample. [Clinical NER model](https://huggingface.co/obi/deid_roberta_i2b2)

For a supplied benchmark, pass `--data DIRECTORY`. The directory needs `notes.jsonl` with original text, gold `spans` using half-open character offsets and labels, and `key_fields` with annotated diagnosis, medication, dose and lab values. It also needs `patients.csv` with one row per patient and the schema produced by `deid synth`. The benchmark renders one page-equivalent per note and audits the requested initial sample. Use a separate, independently annotated dataset to measure generalization beyond the synthetic templates.

The benchmark writes `validation_report.md` and `validation_report.json`. Exit code 0 means all gates passed. Run folders include original synthetic notes and images, pseudonymized results, manifests, audit logs, an encrypted vault and a generalized table. Treat the originals, vault, and audit log as restricted artifacts. An evaluation without `DEID_VAULT_KEY` uses an ephemeral key for its internal round-trip check. Use a fresh output directory for another ephemeral run, or supply a securely stored key if you need to restore the evaluation output later.

### Set up and run on macOS or Linux

Install Tesseract with English language data. Add Poppler if you plan to redact PDFs. Then run the following from the extracted project directory.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pytest -q
python -m deid.cli evaluate --out reports --data data/benchmark --images 30 --seed 41
```

The archive ships the source, dependency manifest, tests, synthetic benchmark data and scorecards. Install Python packages and native OCR tools for your operating system. The spaCy and clinical models download during setup or on first use. The included scorecard records the verified Windows benchmark.

## De-identify and restore text

Keep the key in a trusted local secret store and supply it through `DEID_VAULT_KEY`. `deid keygen` generates a key. JSONL input requires an opaque `id` and `text`. An optional opaque `patient_id` scopes date shifting across documents. Plain UTF-8 text input is also supported.

```powershell
# Run from a session provisioned with DEID_VAULT_KEY.
& $python -m deid.cli deid --in notes.jsonl --out out
$env:DEID_AUTHORIZED_USERS = "approved-os-account"
& $python -m deid.cli reid --in out/notes.deid.jsonl --vault out/vault.enc --out restored.jsonl
```

Provision `DEID_AUTHORIZED_USERS` as a comma-separated list in the trusted execution environment. The re-identification CLI checks the current OS account against that list. `--user` optionally asserts the account name. File permissions and key distribution enforce the local trust boundary. The vault records denied attempts, integrity failures and successful restoration. Keep output IDs and input filenames free of direct identifiers.

New manifests authenticate the pseudonymized text and replacement offsets. Older manifests can be recovered with their original vault and key by explicitly passing `--allow-unsigned` for trusted legacy input. Keep the vault for each pseudonym namespace across batches. Concurrent writers receive a retryable error when their vault snapshot is stale.

## Redact scanned pages and measure risk

```powershell
& $python -m deid.cli redact --in page.png --out page-redacted.png
& $python -m deid.cli redact --in scanned.pdf --out scanned-redacted.pdf
& $python -m deid.cli risk --patients reports/synthetic/patients.csv --out risk-output
```

Redaction uses detected spans in reconstructed OCR text. It paints opaque boxes into a raster image and strips original image metadata. PDF output contains rasterized pages. The benchmark’s synthetic pixel audit uses independently generated gold word boxes after redaction. Review redacted scans visually when assessing real documents, especially for handwritten, blurred, or cropped text. Image output has no reversible mapping.

The risk analysis measures age, gender, ZIP and admission date on the generalized table. It simulates an attacker with 70% patient coverage and three synthetic decoys per patient by default, and reports both unique-match success and expected success under uniform guessing. The free-text audit scans for known names, SSNs and MRNs. Generalized-table risk scores describe that table and the stated attacker assumptions. Synthetic benchmark results alone do not establish fitness for releasing real clinical data.

## How the scorecard counts

- **Recall and leakage** require coverage of every non-whitespace character in a gold entity. Category results include gold support. One synthetic note represents one page for text leakage. The single-run leakage gate requires zero missed entities.
- **Precision and F2** use token coverage. Partially covered PHI can contribute a miss, while redaction of characters outside gold contributes a false positive.
- **Image residual rate** counts audited pages with visible gold PHI under the synthetic pixel audit. Zero audited annotations produces an unverified result.
- **Consistency and restoration** use emitted replacements and an encrypted vault reloaded from disk. Restoration compares complete text, including whitespace.
- **Utility** compares extracted fields against the same gold annotations before and after pseudonymization. The gate uses the micro F1 drop in percentage points, with field-level scores in JSON.
