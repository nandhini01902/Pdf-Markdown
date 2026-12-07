import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import metrics as M

REF = """# Lab Report

**Patient:** Maria Gonzalez
**MRN:** 483920, **DOB:** 1964-03-12

## Chemistry

| Test | Result | Unit | Range |
|---|---|---|---|
| Glucose | 95 | mg/dL | 70-99 |
| Sodium | 140 | mmol/L | 135-145 |

## Plan

The patient should continue the current medication and return for review in three months.
Reviewed by Dr. Alan Chen on 2024-05-01 after the second consultation round.
"""

def test_identity():
    s = M.score_page(REF, REF, M.extract_fields(M.plain_text(REF)))
    assert s["cer"] == 0 and s["wer"] == 0 and s["ned"] == 0
    assert s["teds"] == 1 and s["heading_f1"] == 1 and s["key_f1"] == 1 and s["tau"] > 0.99

def test_format_noise_is_ignored():
    hyp = REF.replace("**", "").replace("| Test | Result |", "| Test   | Result   |")
    assert M.cer(REF, hyp) == 0

def test_table_cell_error():
    hyp = REF.replace("| Sodium | 140 |", "| Sodium | 410 |")
    assert 0.5 < M.table_teds(REF, hyp) < 1

def test_missing_table():
    hyp = "\n".join(l for l in REF.splitlines() if not l.startswith("|"))
    assert M.table_teds(REF, hyp) == 0

def test_heading_level_matters():
    hyp = REF.replace("## Plan", "# Plan")
    assert M.heading_f1(REF, hyp) < 1

def test_reading_order_swap():
    a = ("The first block of text is about the diagnosis and the hospital course of the patient. "
         "The second block describes the discharge medications and the dosing schedule in detail. "
         "The third block covers follow up appointments and the contact numbers for the clinic.")
    ref = "\n\n".join(a.split(". "))
    parts = [p + "." if not p.endswith(".") else p for p in a.split(". ")]
    ref = "\n\n".join(parts)
    hyp = "\n\n".join(reversed(parts))
    assert M.reading_order_tau(ref, ref) > 0.99
    assert M.reading_order_tau(ref, hyp) < 0

def test_key_fields_ocr_error():
    gold = M.extract_fields(M.plain_text(REF))
    hyp = REF.replace("483920", "483926")
    assert 0.5 < M.key_field_f1(gold, hyp) < 1

def test_empty_hyp():
    s = M.score_page(REF, "", M.extract_fields(M.plain_text(REF)))
    assert s["cer"] == 1 and s["teds"] == 0 and s["heading_f1"] == 0


def test_meets_returns_python_bool():
    import numpy as np
    assert M.meets("cer", np.float64(0.01), "digital") is True
    assert M.meets("cer", np.float64(0.30), "digital") is False
