"""Image (scanned page) redaction using OCR word bounding boxes.

Pipeline per page:
  1. Tesseract OCR -> words with bounding boxes.
  2. Rebuild the page text with a char-offset index for every word.
  3. Run the same PHI detector used for text.
  4. Paint every word overlapping a PHI span with an opaque box (+ padding).
     Low-confidence OCR words that contain digits are also painted (fail-safe).
  5. Verification pass: OCR the redacted page again; anything still detected is painted too.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

if TYPE_CHECKING:
    from .detector import PhiDetector

FONT_CANDIDATES = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                   "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                   "C:/Windows/Fonts/arial.ttf", "/Library/Fonts/Arial.ttf",
                   "/System/Library/Fonts/Supplemental/Arial.ttf"]


def _font(size: int):
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


@dataclass
class RedactionResult:
    image_path: str
    out_path: str
    boxes: list = field(default_factory=list)
    phi_words: list = field(default_factory=list)
    passes: int = 1


def ocr_words(img: Image.Image) -> list[dict]:
    import os
    import pytesseract

    if tesseract := os.environ.get("TESSERACT_CMD"):
        pytesseract.pytesseract.tesseract_cmd = tesseract
    d = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT, config="--psm 4")
    words = []
    for i, txt in enumerate(d["text"]):
        if txt and txt.strip():
            words.append({"text": txt, "left": d["left"][i], "top": d["top"][i],
                          "width": d["width"][i], "height": d["height"][i],
                          "conf": float(d["conf"][i]),
                          "line": (d["block_num"][i], d["par_num"][i], d["line_num"][i])})
    return words


def _page_text(words: list[dict]) -> tuple[str, list[tuple[int, int]]]:
    parts, offsets, n, prev_line = [], [], 0, None
    for w in words:
        if prev_line is not None:
            sep = " " if w["line"] == prev_line else "\n"
            parts.append(sep)
            n += 1
        offsets.append((n, n + len(w["text"])))
        parts.append(w["text"])
        n += len(w["text"])
        prev_line = w["line"]
    return "".join(parts), offsets


def _find_phi_words(img, detector: PhiDetector, low_conf: float):
    words = ocr_words(img)
    text, offsets = _page_text(words)
    spans = detector.detect(text)
    hits = []
    for i, (w, (s, e)) in enumerate(zip(words, offsets)):
        label = next((sp.label for sp in spans if s < sp.end and e > sp.start), None)
        if label is None and 0 <= w["conf"] < low_conf and any(c.isdigit() for c in w["text"]):
            label = "LOW_CONF_DIGITS"
        if label:
            prev = words[i - 1] if i > 0 and words[i - 1]["line"] == w["line"] else None
            nxt = words[i + 1] if i + 1 < len(words) and words[i + 1]["line"] == w["line"] else None
            hits.append({**w, "label": label,
                         "prev_right": prev["left"] + prev["width"] if prev else None,
                         "next_left": nxt["left"] if nxt else None})
    return hits


def _box(h: dict, pad: int) -> tuple:
    """OCR boxes are tight and sometimes shifted by a few pixels. Grow each box into the gap
    towards its neighbours (up to one word height, stopping at the neighbour), never less than `pad`.
    Tesseract can misplace a word's left edge by >10 px (seen on 'New' after 'Facility:')."""
    half = max(h["height"], 20)
    left, right = h["left"], h["left"] + h["width"]
    grow_l = left - half if h["prev_right"] is None else max(h["prev_right"] + 1, left - half)
    grow_r = right + half if h["next_left"] is None else min(h["next_left"] - 1, right + half)
    vpad = pad + int(h["height"] * 0.2)
    return (min(left - pad, grow_l), h["top"] - vpad, max(right + pad, grow_r), h["top"] + h["height"] + vpad)


def redact_image(image_path: str | Path, detector: PhiDetector, out_path: str | Path,
                 pad: int = 6, low_conf: float = 60.0, max_passes: int = 2) -> RedactionResult:
    with Image.open(image_path) as source:
        if getattr(source, "n_frames", 1) != 1:
            raise ValueError("Multi-frame image input requires separate page images or a PDF.")
        oriented = ImageOps.exif_transpose(source).convert("RGB")
        img = Image.new("RGB", oriented.size)
        img.paste(oriented)
    draw = ImageDraw.Draw(img)
    res = RedactionResult(str(image_path), str(out_path))
    for p in range(max_passes):
        hits = _find_phi_words(img, detector, low_conf)
        if p > 0:
            hits = [h for h in hits if h["label"] != "LOW_CONF_DIGITS"]
        if not hits:
            break
        for h in hits:
            box = _box(h, pad)
            draw.rectangle(box, fill=(0, 0, 0))
            res.boxes.append(box)
            res.phi_words.append({"label": h["label"], "box": box})  # no PHI text kept in reports
        res.passes = p + 1
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return res


def redact_pdf(pdf_path: str | Path, detector: PhiDetector, out_pdf: str | Path, dpi: int = 300):
    """Rasterise a PDF, redact each page, and write an image-only PDF (no hidden text layer)."""
    from pdf2image import convert_from_path  # optional dependency (needs poppler)
    import tempfile
    pages = convert_from_path(str(pdf_path), dpi=dpi)
    out_pages = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, pg in enumerate(pages):
            src = Path(tmp) / f"p{i}.png"
            pg.save(src)
            dst = Path(tmp) / f"r{i}.png"
            redact_image(src, detector, dst)
            out_pages.append(Image.open(dst).convert("RGB"))
    Path(out_pdf).parent.mkdir(parents=True, exist_ok=True)
    out_pages[0].save(out_pdf, format="PDF", save_all=True, append_images=out_pages[1:])
    return out_pdf


# --------------------------------------------------------------------- synthetic pages + audit
def render_page(text: str, gold_spans: list[dict], out_path: str | Path, max_lines: int | None = 34,
                font_size: int = 26) -> list[dict]:
    """Render the first `max_lines` lines of a note to a page image and return gold PHI word boxes."""
    font = _font(font_size)
    lines = text.split("\n")[:max_lines]
    line_h = int(font_size * 1.6)
    width = 60 + max(int(font.getlength(l)) for l in lines) + 60
    img = Image.new("RGB", (max(width, 1700), 80 + line_h * len(lines)), "white")
    draw = ImageDraw.Draw(img)
    gold_boxes, offset, y = [], 0, 40
    for line in lines:
        draw.text((60, y), line, font=font, fill="black")
        l_start, l_end = offset, offset + len(line)
        for sp in gold_spans:
            s, e = max(sp["start"], l_start), min(sp["end"], l_end)
            if s >= e:
                continue
            seg = line[s - l_start:e - l_start]
            cur = s - l_start
            for tok in seg.split():
                idx = line.index(tok, cur)
                x0 = 60 + font.getlength(line[:idx])
                x1 = x0 + font.getlength(tok)
                bb = draw.textbbox((60, y), line, font=font)
                gold_boxes.append({"label": sp["label"], "box": (int(x0), bb[1], int(x1) + 1, bb[3])})
                cur = idx + len(tok)
        offset = l_end + 1
        y += line_h
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return gold_boxes


def audit_residual(redacted_path: str | Path, gold_boxes: list[dict], original_path: str | Path,
                   ink_threshold: int = 128, max_visible: float = 0.02) -> list[dict]:
    """OCR-independent pixel audit against ground-truth word boxes.

    A glyph is readable only where its ink still touches light background. For every gold PHI
    word we take the ink pixels of the ORIGINAL page and check, in the REDACTED page, whether any
    light pixel (>200) lies within 2 px of them. If more than `max_visible` of the word's ink is
    still bordered by background, the word counts as residual (visible)."""
    with Image.open(original_path) as original, Image.open(redacted_path) as result:
        orig = np.asarray(original.convert("L"))
        red = np.asarray(result.convert("L"))
    if orig.shape != red.shape:
        raise ValueError("Original and redacted audit images must have equal dimensions.")
    light = red > 200
    from PIL import ImageFilter
    near_light = np.asarray(Image.fromarray(light.astype("uint8")).filter(ImageFilter.MaxFilter(5))) > 0
    residual = []
    for g in gold_boxes:
        x0, y0, x1, y1 = g["box"]
        ink = orig[max(0, y0):y1, max(0, x0):x1] < ink_threshold
        if not ink.any():
            continue
        visible = float((ink & near_light[max(0, y0):y1, max(0, x0):x1]).sum() / ink.sum())
        if visible > max_visible:
            residual.append({**g, "visible_ink": round(visible, 3)})
    return residual
