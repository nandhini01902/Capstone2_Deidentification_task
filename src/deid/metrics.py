"""Detection metrics (token level, i2b2 style), leakage, consistency and round trip."""
from __future__ import annotations

import re
from collections import defaultdict

TOKEN = re.compile(r"\w+")


def _tokens(text: str):
    return [(m.start(), m.end()) for m in TOKEN.finditer(text)]


def _coverage(length: int, spans) -> bytearray:
    covered = bytearray(length)
    for start, end in spans:
        if not 0 <= start < end <= length:
            raise ValueError("PHI span is outside the document.")
        covered[start:end] = b"\x01" * (end - start)
    return covered


def detection_metrics(docs: list[dict], predictions: list[list]) -> dict:
    """docs[i]['spans'] = gold [{start,end,label}], predictions[i] = [Span]. Label-agnostic
    for overall P/R (for redaction any PHI label is fine); recall is also broken down per gold label."""
    tp = fp = fn = 0
    cat_tot, cat_hit = defaultdict(int), defaultdict(int)
    leaked_entities, total_entities = 0, 0
    leaked_by_cat = defaultdict(int)
    for doc, preds in zip(docs, predictions, strict=True):
        text = doc["text"]
        gold = _coverage(len(text), ((g["start"], g["end"]) for g in doc["spans"]))
        pred = _coverage(len(text), ((p.start, p.end) for p in preds))
        for start, end in _tokens(text):
            g, p = gold[start:end], pred[start:end]
            tp += any(g) and all(actual or not expected for expected, actual in zip(g, p))
            fp += any(actual and not expected for expected, actual in zip(g, p))
            fn += any(expected and not actual for expected, actual in zip(g, p))
        for gs in doc["spans"]:
            start, end = gs["start"], gs["end"]
            hit = all(pred[i] or text[i].isspace() for i in range(start, end))
            cat_tot[gs["label"]] += 1
            cat_hit[gs["label"]] += hit
            total_entities += 1
            if not hit:
                leaked_entities += 1
                leaked_by_cat[gs["label"]] += 1
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f2 = 5 * p * r / (4 * p + r) if p + r else 0.0
    pages = len(docs)
    return {
        "recall": r, "precision": p, "f2": f2,
        "entity_recall": 1 - leaked_entities / total_entities if total_entities else 0.0,
        "tp_tokens": tp, "fp_tokens": fp, "fn_tokens": fn,
        "recall_per_category": {c: cat_hit[c] / cat_tot[c] for c in sorted(cat_tot)},
        "gold_entities_per_category": dict(sorted(cat_tot.items())),
        "gold_entities": total_entities, "leaked_entities": leaked_entities,
        "leaked_by_category": dict(leaked_by_cat), "pages": pages,
        "leakage_per_1000_pages": leaked_entities / pages * 1000 if pages else 0.0,
    }


def literal_survivors(docs: list[dict], deid_texts: list[str], min_len: int = 4) -> int:
    """Second leakage check: how many gold PHI strings appear verbatim in the output."""
    n = 0
    for doc, out in zip(docs, deid_texts, strict=True):
        for g in doc["spans"]:
            val = doc["text"][g["start"]:g["end"]]
            if len(val) >= min_len and re.search(rf"(?<!\w){re.escape(val)}(?!\w)", out):
                n += 1
    return n



def pseudonym_consistency(docs: list[dict], results: list, vault) -> dict:
    """Check pseudonym consistency for fully covered gold PHI mentions.

    A gold mention is covered when the union of replacement spans covers
    every character in its original annotated interval.
    """
    groups: dict[tuple, set] = defaultdict(set)
    counts: dict[tuple, int] = defaultdict(int)
    token_groups: dict[str, set] = defaultdict(set)
    token_counts: dict[str, int] = defaultdict(int)

    exact_matches = 0
    fully_covered = 0
    partially_covered = 0
    uncovered = 0

    for doc, res in zip(docs, results, strict=True):
        alignments = res.alignment

        for g in doc["spans"]:
            start, end = g["start"], g["end"]

            overlaps = [
                a for a in alignments
                if a["orig_start"] < end and a["orig_end"] > start
            ]

            if any(
                a["orig_start"] == start and a["orig_end"] == end
                for a in overlaps
            ):
                exact_matches += 1

            intervals = sorted(
                (
                    max(start, a["orig_start"]),
                    min(end, a["orig_end"])
                )
                for a in overlaps
            )

            covered = 0
            current_start = current_end = None

            for left, right in intervals:
                if current_start is None:
                    current_start, current_end = left, right
                elif left <= current_end:
                    current_end = max(current_end, right)
                else:
                    covered += current_end - current_start
                    current_start, current_end = left, right

            if current_start is not None:
                covered += current_end - current_start

            if covered != end - start:
                if covered > 0:
                    partially_covered += 1
                else:
                    uncovered += 1
                continue

            fully_covered += 1

            # Only a single replacement can be assigned unambiguously
            # to this gold entity for pseudonym consistency.
            if len(overlaps) != 1:
                continue

            entry = vault.entries[overlaps[0]["entry_id"]]

            scope = (
                doc.get("patient_id", doc["id"])
                if g["label"] == "DATE"
                else "global"
            )

            groups[(g["label"], entry["original"], scope)].add(
                entry["pseudonym"]
            )
            counts[(g["label"], entry["original"], scope)] += 1

            if g["label"] == "PERSON":
                original_tokens = re.findall(
                    r"[A-Za-z][A-Za-z'-]+", entry["original"]
                )

                for original in original_tokens:
                    token = original.lower()

                    if token in vault.token_map:
                        token_groups[token].add(
                            vault.token_map[token].lower()
                        )
                        token_counts[token] += 1

    multi = {k: v for k, v in groups.items() if counts[k] >= 2}
    toks = {k: v for k, v in token_groups.items() if token_counts[k] >= 2}

    ent_ok = sum(len(v) == 1 for v in multi.values())
    tok_ok = sum(len(v) == 1 for v in toks.values())

    total = len(multi) + len(toks)

    return {
        "entities_checked": len(multi),
        "entities_consistent": ent_ok,
        "name_tokens_checked": len(toks),
        "name_tokens_consistent": tok_ok,
        "consistency": (ent_ok + tok_ok) / total if total else None,
        "gold_mentions_fully_covered": fully_covered,
        "gold_mentions_exact_boundary_match": exact_matches,
        "gold_mentions_partially_covered": partially_covered,
        "gold_mentions_uncovered": uncovered,
    }
