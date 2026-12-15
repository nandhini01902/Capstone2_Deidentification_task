"""Utility check: does key clinical information survive de-identification?

A rule-based extractor pulls key fields (diagnoses, medications, doses, labs) from the
original and the de-identified text; both are scored against gold. Utility loss is the drop
in micro F1, in points (x100). Swap `KeyFieldExtractor` for your own extraction model
(medspaCy, scispaCy, an LLM, ...) - the scoring stays the same.
"""
from __future__ import annotations

import re

from .synth import DIAGNOSES, LABS, MEDICATIONS


class KeyFieldExtractor:
    def __init__(self, diagnoses=DIAGNOSES, medications=MEDICATIONS, labs=LABS):
        alt = lambda xs: "|".join(sorted((re.escape(x) for x in xs), key=len, reverse=True))  # noqa: E731
        self.dx_rx = re.compile(rf"\b({alt(diagnoses)})\b", re.I)
        self.med_rx = re.compile(rf"\b({alt(medications)})\b", re.I)
        self.dose_rx = re.compile(rf"\b({alt(medications)})\s+(\d+(?:\.\d+)?)\s*(mg|mcg|units|g|mL)\b", re.I)
        self.lab_rx = re.compile(rf"\b({alt(labs)})\s*(?:of|:|=)?\s*(\d+(?:\.\d+)?)\b", re.I)

    def extract(self, text: str) -> set[tuple[str, str]]:
        out = {("DIAGNOSIS", m.group(1).lower()) for m in self.dx_rx.finditer(text)}
        out |= {("MEDICATION", m.group(1).lower()) for m in self.med_rx.finditer(text)}
        out |= {("DOSE", f"{m.group(1).lower()} {m.group(2)} {m.group(3).lower()}") for m in self.dose_rx.finditer(text)}
        out |= {("LAB", f"{m.group(1).lower()} {m.group(2)}") for m in self.lab_rx.finditer(text)}
        return out


def _f1(pairs) -> dict:
    tp = fp = fn = 0
    for pred, gold in pairs:
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "tp": tp, "fp": fp, "fn": fn}


def utility_check(originals: list[str], deidentified: list[str], gold: list[list]) -> dict:
    ex = KeyFieldExtractor()
    golds = [{tuple(g) for g in gs} for gs in gold]
    before_fields = [ex.extract(t) for t in originals]
    after_fields = [ex.extract(t) for t in deidentified]
    before = _f1(zip(before_fields, golds, strict=True))
    after = _f1(zip(after_fields, golds, strict=True))
    by_field = {}
    for field in ("DIAGNOSIS", "MEDICATION", "DOSE", "LAB"):
        gold_field = [{item for item in row if item[0] == field} for row in golds]
        before_field = _f1(zip(({item for item in row if item[0] == field} for row in before_fields),
                               gold_field, strict=True))
        after_field = _f1(zip(({item for item in row if item[0] == field} for row in after_fields),
                              gold_field, strict=True))
        by_field[field] = {"gold_count": sum(map(len, gold_field)), "before": before_field, "after": after_field}
    return {"before": before, "after": after,
            "by_field": by_field,
            "utility_loss_points": (before["f1"] - after["f1"]) * 100 if any(golds) else None}
