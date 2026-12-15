# Version comparison and verification

## Decision

Continue from `de_identification-main`. Its OCR path detects PHI from reconstructed page text, its vault can restore entire documents, and its risk analysis compares original and generalized quasi-identifiers. Those are stronger starting points for the supplied requirements.

| Requirement | `capstone2_deid_colab` | Original `de_identification-main` |
|---|---|---|
| Presidio, custom rules and clinical NER | Presidio, narrow custom rules and optional transformer. | Broader clinical patterns, a vocabulary allowlist, repeat-mention detection and optional transformer. |
| Consistent pseudonyms and controlled restoration | Encrypted value mapping. The evaluation creates and checks gold-value mappings separately from the released text. | Format-aware pseudonyms, encrypted mapping and a document-level round trip. An empty authorization list permitted restoration in the original code. |
| OCR redaction | Gold PHI strings select the lines to redact. | The detector selects overlapping OCR word boxes. Gold pixel locations are available to the auditor after redaction. |
| Re-identification risk | k-anonymity, linkage estimates and sensitivity analysis. | A generalized release, a simulated external registry with decoys, and before/after linkage rates. |
| Utility | Gold-field extraction F1 before and after. | Gold-field extraction F1 before and after, with a CLI scorecard. |

## Observed checks

| Check | Result |
|---|---|
| Original Colab unit suite | 3 passed. The suite covers the vault and text utilities. |
| Original main unit suite | Collection stopped at the unavailable Presidio dependency. |
| Same inputs to both scoring functions | For gold `Ava-Patel` with only the first character detected, the Colab scoring implementation returned 100% recall and zero misses. The revised implementation returned 0% entity recall and one miss. This compares the score calculation on an identical fixture. |
| Revised test suite | 14 passed in the provisioned Python 3.12 virtual environment. The suite covers detection, partial PHI accounting, encrypted restoration, authorization, manifest integrity, conflicting vault writes, linkage, utility, OCR-box geometry and report gating. |
| Command-line integration | De-identification and authorized restoration preserved exact CRLF text. The PDF command rasterized a synthetic page with Poppler, redacted it with Tesseract and reproduced no original identifiers in a second OCR pass. |
| Model-enabled pilot | All scorecard rows passed on 40 generated notes and 15 images. Measured precision was 99.60%, F2 was 99.92%, and the pixel audit found zero residual PHI words. The pilot used the earlier 13-category corpus. The acceptance corpus also includes synthetic IPv4 addresses. |
| Model-enabled acceptance | **11 of 11 checks passed** on 300 generated notes and 30 page images using seed 41. The run exited with code 0. See the [final Markdown scorecard](reports_final/validation_report.md) or [final JSON scorecard](reports_final/validation_report.json).

The original main sample report describes 2,000 synthetic notes and 100 rendered pages. It reports 100% recall, 99.69% precision, 99.94% F2 and zero audited image residuals, using Presidio, spaCy and custom rules. It also records 15 verbatim gold strings in the pseudonymized text. Those historical numbers use different scoring and were generated with clinical NER disabled. They do not establish acceptance for this revision.

The acceptance run covered 9,297 annotated entities across all 14 benchmark categories and found zero missed entities or verbatim gold matches. Recall was 100% in every category, precision was 99.65%, and F2 was 99.93%. No residual word was found among the 1,599 audited image PHI words. All 300 notes restored exactly. The generalized release reached k = 6, unique-match linkage success was 0%, and expected random-guess linkage was 0.84%. The measured utility loss was 0.0606 F1 points.

## Reproducing the verification

The final acceptance run was performed on Windows using Python 3.12, Tesseract 5.4.0.20240606 with English language data, and the clinical NER model `obi/deid_roberta_i2b2`. The environment used Presidio, spaCy with `en_core_web_sm`, PyTorch CPU, Transformers, and Poppler for PDF processing. Exact package versions can be obtained from the installed environment using `pip freeze`. The clinical model is downloaded from Hugging Face on first use. The final benchmark processed 300 synthetic notes and 30 image pages in 788.6 seconds. All 11 validation scorecard checks passed.
## Changes affecting acceptance

- The default clinical NER path fails visibly if model initialization fails. Long text uses overlapping tokenizer windows. Explicit baseline mode remains available.
- Full-entity coverage drives overall and per-category recall and leakage. Token coverage drives precision and F2. Values are compared at full precision. An empty image benchmark or absent utility gold cannot produce a passing row.
- Re-identification requires an allowed OS account and the vault key in the CLI. The signed manifest binds both the document text and its replacements. Stale vault saves and partially restored batches cannot overwrite a successful output.
- The release removes direct identifiers and sorts by generalized quasi-identifiers. It reports both unique-match linkage success and expected uniform-guess success, including unmeasurable empty releases.

The scorecards measure synthetic data and the documented linkage model. Their scope is the corpus, image sample and configuration in the report.
