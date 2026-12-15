# De-identification validation report

Run: 2026-12-15T09:27:59+00:00 · documents: 300 · sources: presidio+spacy, custom-recognizers, clinical-ner:obi/deid_roberta_i2b2 · runtime: 788.6 s

## Scorecard

| Metric | Value | Target | Result |
|---|---|---|---|
| PHI recall (overall entities) | 1.0000 | >= 0.99 | PASS |
| PHI recall (worst category) | 1.0000 | >= 0.99 | PASS |
| Precision | 0.9965 | >= 0.90 | PASS |
| F2 score | 0.9993 | >= 0.97 | PASS |
| Leakage rate (PHI per 1,000 pages) | 0.0000 | Trending to 0 (run gate: 0) | PASS |
| Image residual rate (audited sample) | 0.0000 | 0 | PASS |
| Pseudonym consistency | 1.0000 | 100% | PASS |
| Round-trip accuracy | 1.0000 | 100% | PASS |
| k-anonymity (min class size) | 6 | k >= 5 | PASS |
| Linkage attack success rate | 0.0000 | <= 1% | PASS |
| Utility loss (key-field F1 points) | 0.0606 | <= 2 points | PASS |

## Detection

Token-level TP/FP/FN: 22943 / 80 / 0
Leaked entities: 0 of 9297 
Gold PHI strings surviving verbatim in output: 0

| Category | Gold entities | Recall |
|---|---:|---:|
| ADDRESS | 300 | 1.0000 |
| AGE | 15 | 1.0000 |
| DATE | 2700 | 1.0000 |
| EMAIL | 300 | 1.0000 |
| HOSPITAL | 600 | 1.0000 |
| ID | 600 | 1.0000 |
| IP | 70 | 1.0000 |
| LOCATION | 600 | 1.0000 |
| MRN | 300 | 1.0000 |
| PERSON | 2312 | 1.0000 |
| PHONE | 600 | 1.0000 |
| SSN | 300 | 1.0000 |
| URL | 300 | 1.0000 |
| ZIP | 300 | 1.0000 |

## Pseudonyms and re-identification

Multi-mention entities checked: 1220 (1220 consistent); name tokens checked: 696 (696 consistent)
Round trip: 300/300 documents restored exactly
Access control: OK - unauthorised user denied and logged
Vault encryption: OK - wrong key cannot open vault

## Image redaction

Audited pages: 30 · gold PHI words: 1599 · residual words: 0 · pages with residual: 0

## Re-identification risk

Quasi-identifiers: age, gender, zip, admission date

| | Raw QIs | After k-anonymisation |
|---|---|---|
| k (min class size) | 1 | 6 |
| Unique records | 300 | 0 |
| Max prosecutor risk | 1.0 | 0.1667 |
| Linkage attack success | 70.00% | 0.00% |
| Expected random-guess linkage | 70.00% | 0.84% |
| Attacker claims / correct | 211 / 210 | 0 / 0 |

Generalisation levels: {'age': 2, 'zip': 3, 'date': 3, 'gender': 0} · suppressed records: 3 (1.0%)
Direct-identifier scan of de-identified notes: 0 patients found

## Utility

| | Precision | Recall | F1 |
|---|---|---|---|
| Original text | 1.0000 | 1.0000 | 1.0000 |
| De-identified text | 1.0000 | 0.9988 | 0.9994 |

Utility loss (F1 points) 0.0606

Full capstone validation passed.
