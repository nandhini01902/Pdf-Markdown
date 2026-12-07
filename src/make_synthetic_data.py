"""Generate the 20-page synthetic ground-truth set (no real patient data).

For every page we build ONE abstract list of blocks and render it twice:
  * to a PDF with ReportLab  (digital pages),
  * to reference Markdown    (ground truth).
The last half of the pages are then rasterised, rotated, blurred and noised and
saved as image-only PDFs, i.e. "scanned" pages with no text layer.

Page types (cycled): discharge summary, lab report (2 tables), medication
reconciliation (table + list), two-column clinical note (reading-order test).

Usage:  python src/make_synthetic_data.py [--n-pages 20] [--seed 42]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import random
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (BaseDocTemplate, Frame, FrameBreak, ListFlowable,
                                ListItem, PageTemplate, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from common import DATA, KEYS, PDFS, REF
from metrics import extract_fields, plain_text

FIRST = ["Maria", "John", "Aisha", "Wei", "Carlos", "Priya", "Elena", "Samuel", "Fatima", "Noah"]
LAST = ["Gonzalez", "Smith", "Khan", "Zhang", "Rivera", "Raman", "Petrova", "Okafor", "Haddad", "Larsen"]
DOCS = ["Alan Chen", "Sofia Marino", "Rahul Verma", "Grace Liu", "Peter Novak"]
CONDS = ["type 2 diabetes mellitus", "community acquired pneumonia", "congestive heart failure",
         "acute kidney injury", "chronic obstructive pulmonary disease", "hypertensive urgency"]
MEDS = [("Metformin", "500 mg", "twice daily"), ("Lisinopril", "10 mg", "once daily"),
        ("Atorvastatin", "20 mg", "at bedtime"), ("Amlodipine", "5 mg", "once daily"),
        ("Furosemide", "40 mg", "every morning"), ("Aspirin", "75 mg", "once daily"),
        ("Omeprazole", "20 mg", "before breakfast"), ("Salbutamol", "2 mg", "as needed")]
SUBJ = ["The patient", "The family", "The nursing team", "The care team", "The patient's daughter",
        "The pharmacist", "The physiotherapist", "The dietitian", "The attending physician", "The patient's spouse"]
PRED = ["reported good adherence to the prescribed regimen and denied any adverse effects",
        "reviewed the diet, exercise and smoking cessation advice in detail",
        "confirmed the previous reaction history and found no new allergies",
        "monitored blood pressure twice daily and recorded values within the agreed range",
        "explained the diagnosis, the plan and the warning signs to watch for",
        "noted that renal function remained stable and no dose adjustment was required",
        "arranged mobilisation with physiotherapy before the planned discharge",
        "documented a favourable response to treatment started under the local protocol"]
_BAG: list[str] = []


def _new_doc_bag(rng):
    """Unique sentences per document (so repeated text can't confuse reading-order checks)."""
    global _BAG
    _BAG = [f"{s} {p}." for s in SUBJ for p in PRED]
    rng.shuffle(_BAG)


# ------------------------------------------------------------------ content builders
def _date(rng, y0=2023):
    return dt.date(y0, 1, 1) + dt.timedelta(days=rng.randint(0, 700))


def _patient_blocks(rng):
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    dob = dt.date(rng.randint(1940, 1995), rng.randint(1, 12), rng.randint(1, 28))
    return [("p", f"**Patient:** {name}"),
            ("p", f"**MRN:** {rng.randint(100000, 999999)}, **DOB:** {dob.isoformat()}")]


def _sentences(rng, n):
    out, _BAG[:] = _BAG[:n], _BAG[n:]
    return " ".join(out)


def doc_discharge(rng):
    adm = _date(rng); dis = adm + dt.timedelta(days=rng.randint(2, 9))
    b = [("h1", "Discharge Summary")] + _patient_blocks(rng)
    b += [("p", f"**Admitted:** {adm.isoformat()}, **Discharged:** {dis.isoformat()}"),
          ("h2", "Diagnosis"), ("p", f"Principal diagnosis: {rng.choice(CONDS)}."),
          ("h2", "Hospital Course"), ("p", _sentences(rng, 3)), ("p", _sentences(rng, 3)),
          ("h2", "Discharge Medications"),
          ("ul", [f"{m} {d} {f}" for m, d, f in rng.sample(MEDS, 4)]),
          ("h2", "Follow-up"),
          ("p", f"Return to clinic on {(dis + dt.timedelta(days=14)).isoformat()} with Dr. {rng.choice(DOCS)}.")]
    return b


def doc_lab(rng):
    def row(test, val, unit, lo, hi, dec=1):
        v = round(rng.uniform(lo * 0.8, hi * 1.2), dec)
        flag = "H" if v > hi else "L" if v < lo else ""
        return [test, f"{v:.{dec}f}", unit, f"{lo}-{hi}", flag]
    head = ["Test", "Result", "Unit", "Reference Range", "Flag"]
    b = [("h1", "Laboratory Report")] + _patient_blocks(rng)
    b += [("p", f"**Collected:** {_date(rng).isoformat()}"),
          ("h2", "Complete Blood Count"),
          ("table", head, [row("Hemoglobin", 0, "g/dL", 12.0, 15.5),
                           row("Hematocrit", 0, "%", 36.0, 46.0),
                           row("Mean Corpuscular Hb", 0, "g/dL", 32.0, 36.0)]),
          ("h2", "Chemistry Panel"),
          ("table", head, [row("Glucose", 0, "mg/dL", 70.0, 99.0), row("Creatinine", 0, "mg/dL", 0.6, 1.2),
                           row("Sodium", 0, "mmol/L", 135.0, 145.0), row("Potassium", 0, "mmol/L", 3.5, 5.1),
                           row("Calcium", 0, "mg/dL", 8.6, 10.2)]),
          ("h2", "Comment"), ("p", _sentences(rng, 2)),
          ("p", f"Reviewed by Dr. {rng.choice(DOCS)}.")]
    return b


def doc_meds(rng):
    rows = [[m, d, f, _date(rng).isoformat()] for m, d, f in rng.sample(MEDS, 7)]
    b = [("h1", "Medication Reconciliation")] + _patient_blocks(rng)
    b += [("h2", "Current Medications"),
          ("table", ["Medication", "Dose", "Frequency", "Start Date"], rows),
          ("h2", "Instructions"),
          ("ul", ["Take medication with food unless told otherwise.",
                  "Do not stop any medication without speaking to your doctor.",
                  "Bring this list to every appointment.",
                  "Report dizziness, rash or swelling immediately."]),
          ("h2", "Allergies"), ("p", "Penicillin (rash). No other known drug allergies."),
          ("p", f"Reconciled by Dr. {rng.choice(DOCS)} on {_date(rng).isoformat()}.")]
    return b


def doc_note_two_col(rng):
    b = [("h1", "Outpatient Clinical Note")] + _patient_blocks(rng)
    vit = [["Blood pressure", f"{rng.randint(110, 150)}/{rng.randint(70, 95)} mmHg"],
           ["Heart rate", f"{rng.randint(55, 100)} bpm"],
           ["Weight", f"{rng.randint(55, 105)} kg"],
           ["Glucose", f"{rng.randint(80, 180)} mg/dL"]]
    pool = [("h2", "Subjective"), ("p", _sentences(rng, 4)), ("p", _sentences(rng, 3)),
            ("h2", "Objective"), ("p", _sentences(rng, 2)), ("table", ["Measure", "Value"], vit),
            ("h2", "Assessment"), ("ul", [f"{c.capitalize()}, stable" for c in rng.sample(CONDS, 3)]),
            ("p", _sentences(rng, 3)),
            ("h2", "Plan"), ("p", _sentences(rng, 4)), ("p", _sentences(rng, 4)),
            ("h2", "Follow-up"),
            ("p", f"Review on {_date(rng).isoformat()} with Dr. {rng.choice(DOCS)}."),
            ("p", _sentences(rng, 5)), ("p", _sentences(rng, 5))]
    return b + pool


DOC_TYPES = [("discharge_summary", doc_discharge, "one"), ("lab_report", doc_lab, "one"),
             ("medication_list", doc_meds, "one"), ("clinical_note", doc_note_two_col, "two")]


# ------------------------------------------------------------------ renderers
def to_markdown(blocks) -> str:
    out = []
    for blk in blocks:
        k = blk[0]
        if k == "h1": out.append(f"# {blk[1]}")
        elif k == "h2": out.append(f"## {blk[1]}")
        elif k == "p": out.append(blk[1])
        elif k == "ul": out.append("\n".join(f"- {i}" for i in blk[1]))
        elif k == "table":
            head, rows = blk[1], blk[2]
            lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
            lines += ["| " + " | ".join(r) + " |" for r in rows]
            out.append("\n".join(lines))
    return "\n\n".join(out) + "\n"


def _rl(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


def _flowables(blocks, width, styles):
    fl = []
    for blk in blocks:
        k = blk[0]
        if k == "h1": fl += [Paragraph(blk[1], styles["Title"])]
        elif k == "h2": fl += [Spacer(1, 6), Paragraph(blk[1], styles["Heading2"])]
        elif k == "p": fl += [Paragraph(_rl(blk[1]), styles["BodyText"])]
        elif k == "ul":
            fl += [ListFlowable([ListItem(Paragraph(i, styles["BodyText"])) for i in blk[1]],
                                bulletType="bullet", start="\u2022", leftIndent=14)]
        elif k == "table":
            head, rows = blk[1], blk[2]
            cw = [width / len(head)] * len(head)
            t = Table([head] + rows, colWidths=cw)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.6, colors.black),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                                   ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                                   ("FONTSIZE", (0, 0), (-1, -1), 9),
                                   ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
            fl += [Spacer(1, 4), t, Spacer(1, 6)]
    return fl


def render_pdf(blocks, path: Path, layout: str):
    W, H = letter; m = 54
    styles = getSampleStyleSheet()
    styles["BodyText"].fontSize = 10; styles["BodyText"].leading = 13
    styles["Title"].alignment = 0
    if layout == "one":
        SimpleDocTemplate(str(path), pagesize=letter, leftMargin=m, rightMargin=m,
                          topMargin=m, bottomMargin=m).build(_flowables(blocks, W - 2 * m, styles))
        return
    gap = 20; cw = (W - 2 * m - gap) / 2; top_h = 70
    frames = [Frame(m, H - m - top_h, W - 2 * m, top_h, id="top"),
              Frame(m, m, cw, H - 2 * m - top_h, id="L"),
              Frame(m + cw + gap, m, cw, H - 2 * m - top_h, id="R")]
    doc = BaseDocTemplate(str(path), pagesize=letter)
    doc.addPageTemplates([PageTemplate(id="two", frames=frames)])
    fl = _flowables(blocks[:1], W - 2 * m, styles) + [FrameBreak()] + _flowables(blocks[1:], cw, styles)
    doc.build(fl)


def fit_one_page(blocks, layout, tmp: Path):
    """Drop trailing blocks until the rendering is exactly one page."""
    blocks = list(blocks)
    while True:
        render_pdf(blocks, tmp, layout)
        if pymupdf.open(tmp).page_count == 1:
            break
        blocks.pop()
    while blocks and blocks[-1][0] in ("h1", "h2"):   # no dangling heading
        blocks.pop()
    render_pdf(blocks, tmp, layout)
    return blocks


def make_scanned(src: Path, dst: Path, rng: random.Random):
    pix = pymupdf.open(src)[0].get_pixmap(dpi=200)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("L")
    img = img.rotate(rng.uniform(-1.5, 1.5), resample=Image.BICUBIC, fillcolor=255)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.0)))
    arr = np.asarray(img).astype(np.float32)
    nrng = np.random.default_rng(rng.randint(0, 10**9))
    arr += nrng.normal(0, rng.uniform(8, 18), arr.shape)
    arr += np.linspace(rng.uniform(-18, 0), 0, arr.shape[1])[None, :]      # uneven lighting
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGB").save(
        dst, "PDF", resolution=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pages", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    for d in (PDFS, REF, KEYS):
        shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    n_digital = a.n_pages // 2
    manifest = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "t.pdf"
        for i in range(a.n_pages):
            pid = f"page_{i + 1:02d}"
            dtype, builder, layout = DOC_TYPES[i % len(DOC_TYPES)]
            _new_doc_bag(rng)
            blocks = fit_one_page(builder(rng), layout, tmp)
            md = to_markdown(blocks)
            kind = "digital" if i < n_digital else "scanned"
            if kind == "digital":
                shutil.copy(tmp, PDFS / f"{pid}.pdf")
            else:
                make_scanned(tmp, PDFS / f"{pid}.pdf", rng)
            (REF / f"{pid}.md").write_text(md, encoding="utf-8")
            fields = sorted(extract_fields(plain_text(md)))
            (KEYS / f"{pid}.json").write_text(json.dumps(fields, indent=1), encoding="utf-8")
            manifest.append({"page_id": pid, "kind": kind, "doc_type": dtype, "layout": layout,
                             "n_tables": sum(1 for b in blocks if b[0] == "table"),
                             "n_key_fields": len(fields)})
    with open(DATA / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)
    print(f"Wrote {a.n_pages} pages ({n_digital} digital, {a.n_pages - n_digital} scanned) to {DATA}")


if __name__ == "__main__":
    main()
