"""Rule for deciding when a page goes to the (slow / costly) VLM.

The rule uses ONLY signals available at run time (no ground truth):
  low_ocr_confidence : scanned page and Tesseract mean word confidence < min_ocr_conf
  garbled_text       : > max_garbled of characters are replacement / private-use / control chars
  multi_column       : two tall text blocks side by side (reading order is at risk)
  complex_table      : ragged / sparse pipe table, or PyMuPDF sees a ruled table the tool missed
  engine_disagreement: two independent engines differ by more than max_disagreement (CER)
Route to the VLM if ANY reason fires. Tune the thresholds on your 20 pages (README, step 7).
"""
from __future__ import annotations

import re
from pathlib import Path

import pymupdf

import metrics as M

DEFAULT_CFG = dict(min_text_chars=80, min_ocr_conf=80.0, max_garbled=0.02,
                   max_disagreement=0.05, flag_multicolumn=False, flag_tables=True,
                   max_disagreement_scanned=None)   # None = same as max_disagreement


def _ocr_boxes(page):
    """Tesseract word boxes merged per block (page units) + mean confidence."""
    import pytesseract
    from PIL import Image
    pix = page.get_pixmap(dpi=200)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    d = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    k = page.rect.width / pix.width
    confs, boxes = [], {}
    for i, t in enumerate(d["text"]):
        if not t.strip():
            continue
        if float(d["conf"][i]) >= 0:
            confs.append(float(d["conf"][i]))
        x0, y0 = d["left"][i] * k, d["top"][i] * k
        x1, y1 = x0 + d["width"][i] * k, y0 + d["height"][i] * k
        b = boxes.setdefault(d["block_num"][i], [x0, y0, x1, y1])
        b[:] = [min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1)]
    return list(boxes.values()), (sum(confs) / len(confs) if confs else 0.0)


def _multicolumn(boxes, W) -> bool:
    left = [b for b in boxes if b[2] < 0.55 * W and b[3] - b[1] > 30]
    right = [b for b in boxes if b[0] > 0.45 * W and b[3] - b[1] > 30]
    return any(min(l[3], r[3]) - max(l[1], r[1]) > 10 for l in left for r in right)


def page_signals(pdf: Path, primary_md: str, secondary_md: str) -> dict:
    page = pymupdf.open(pdf)[0]
    W = page.rect.width
    n_chars = len(page.get_text().strip())
    has_text = n_chars >= DEFAULT_CFG["min_text_chars"]
    ocr_conf = None
    if has_text:
        boxes = [b[:4] for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
        try:
            n_ruled = len(page.find_tables().tables)
        except Exception:
            n_ruled = 0
    else:
        n_ruled = 0
        try:
            boxes, ocr_conf = _ocr_boxes(page)
        except Exception:
            boxes = []
    txt = primary_md or ""
    garbled = (sum(1 for c in txt if c == "\ufffd" or "\ue000" <= c <= "\uf8ff"
                   or (ord(c) < 32 and c not in "\n\t\r")) / max(1, len(txt)))
    tables = M.parse_tables(primary_md or "")
    ragged = any(len({len(r) for r in t}) > 1 or
                 sum(1 for r in t for c in r if not c) / max(1, sum(len(r) for r in t)) > 0.25
                 for t in tables)
    disagreement = (M.cer(primary_md, secondary_md)
                    if len(M.plain_text(primary_md)) >= 50 and len(M.plain_text(secondary_md)) >= 50
                    else 1.0)       # an engine that returns ~nothing is itself a red flag
    return dict(has_text_layer=has_text, ocr_conf=ocr_conf, garbled=garbled,
                multicolumn=_multicolumn(boxes, W), table_ragged=ragged,
                table_missed=n_ruled > 0 and len(tables) == 0, disagreement=disagreement)


def route(sig: dict, cfg: dict = DEFAULT_CFG):
    reasons = []
    if not sig["has_text_layer"] and sig["ocr_conf"] is not None and sig["ocr_conf"] < cfg["min_ocr_conf"]:
        reasons.append("low_ocr_confidence")
    if sig["garbled"] > cfg["max_garbled"]:
        reasons.append("garbled_text")
    if cfg["flag_multicolumn"] and sig["multicolumn"]:
        reasons.append("multi_column")
    if cfg["flag_tables"] and (sig["table_ragged"] or sig["table_missed"]):
        reasons.append("complex_table")
    thr = cfg["max_disagreement"]
    if not sig["has_text_layer"] and cfg.get("max_disagreement_scanned") is not None:
        thr = cfg["max_disagreement_scanned"]       # scanned pages: the 2nd engine (OCR) is itself noisy
    if sig["disagreement"] > thr:
        reasons.append("engine_disagreement")
    return bool(reasons), reasons
