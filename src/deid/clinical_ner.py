"""Clinical NER model as a Presidio recognizer.

Default model: obi/deid_roberta_i2b2 (RoBERTa fine-tuned on the i2b2 2014 de-id corpus).
Alternative:   StanfordAIMI/stanford-deidentifier-base

The caller can explicitly select the Presidio-only baseline.
"""
from __future__ import annotations

import logging
import re

from presidio_analyzer import EntityRecognizer, RecognizerResult

from .labels import LABEL_MAP

log = logging.getLogger(__name__)
_PREFIX = re.compile(r"^(?:[BILUES]-)")


class ClinicalNerRecognizer(EntityRecognizer):
    def __init__(self, model_name: str = "obi/deid_roberta_i2b2", device: int = -1,
                 min_score: float = 0.5):
        self.model_name = model_name
        self.device = device
        self.min_score = min_score
        self.pipe = None
        ents = sorted(set(LABEL_MAP.values()))
        super().__init__(supported_entities=ents, name="ClinicalNerRecognizer")

    def load(self):
        if self.pipe is not None:
            return
        try:
            from transformers import AutoTokenizer, pipeline
            tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
            if not tokenizer.is_fast:
                raise ValueError("A fast tokenizer is required for overlapping token windows.")
            self.pipe = pipeline("token-classification", model=self.model_name, tokenizer=tokenizer,
                                 aggregation_strategy="simple", device=self.device, stride=64)
        except Exception as exc:
            raise RuntimeError(f"Could not initialize clinical NER model {self.model_name!r}. "
                               "Install the clinical dependencies and make the model available.") from exc
        log.info("Clinical NER model loaded: %s", self.model_name)

    def analyze(self, text, entities, nlp_artifacts=None):
        if self.pipe is None:
            self.load()
        raw = []
        for ent in self.pipe(text):
            label = _PREFIX.sub("", ent["entity_group"]).upper()
            cat = LABEL_MAP.get(label)
            if cat is None or cat not in entities or ent["score"] < self.min_score:
                continue
            raw.append([ent["start"], ent["end"], cat, float(ent["score"])])
        # BILOU models come back as fragments (B-, I-, L-, U-): merge adjacent same-label pieces
        raw.sort()
        merged: list[list] = []
        for s, e, cat, sc in raw:
            if merged and merged[-1][2] == cat and s - merged[-1][1] <= 1:
                merged[-1][1] = max(merged[-1][1], e)
                merged[-1][3] = max(merged[-1][3], sc)
            else:
                merged.append([s, e, cat, sc])
        out = []
        for s, e, cat, sc in merged:
            while s < e and text[s].isspace():
                s += 1
            while e > s and text[e - 1] in " \n\t.,;:":
                e -= 1
            if e > s:
                out.append(RecognizerResult(cat, s, e, sc))
        return out
