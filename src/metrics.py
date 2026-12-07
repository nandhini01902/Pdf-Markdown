"""Metrics for PDF -> Markdown evaluation.

Every function takes raw Markdown strings (reference, hypothesis), so it works
for any tool. All text is first passed through `canonical_md`, which removes
cosmetic differences (padding in tables, bold/italic, escapes, bullet glyphs,
HTML comments, code fences) so that tools are compared on content + structure.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
from apted import APTED, Config
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from scipy.stats import kendalltau

NAN = float("nan")

# ------------------------------------------------------------------ normalisation
_SEP_ROW = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")  # |---|---| or ---
_HEADING = re.compile(r"^(#{1,6}) (.+)$")
_PUNCT = str.maketrans({
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " ",
})


def canonical_md(md: str) -> str:
    """Return a normalised Markdown string (one logical line per line)."""
    if not md:
        return ""
    md = unicodedata.normalize("NFKC", md).translate(_PUNCT)
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)           # docling "<!-- image -->"
    md = re.sub(r"^```[a-zA-Z]*\s*$", "", md, flags=re.M)     # VLM code fences
    md = re.sub(r"<br\s*/?>", " ", md, flags=re.I)
    md = re.sub(r"<[^>]+>", "", md)                           # stray html tags
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)              # images
    md = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", md)          # links -> text
    md = re.sub(r"\\([\\`*_{}\[\]()#+\-.!<>])", r"\1", md)    # un-escape
    out: list[str] = []
    for raw in md.splitlines():
        s = raw.strip()
        if not s:
            if out and out[-1] != "":
                out.append("")
            continue
        if _SEP_ROW.match(s):
            if "|" in s:                                       # table separator
                n = len(s.strip("|").split("|"))
                out.append("|" + "|".join(["---"] * n) + "|")
            continue                                           # else: horizontal rule
        s = re.sub(r"^[*+]\s+", "- ", s)                       # bullets -> "- "
        s = re.sub(r"^[\u2022\u25cf\u25aa\u25e6\u00b7]\s*", "- ", s)
        s = s.replace("*", "").replace("__", "").replace("`", "")
        s = re.sub(r"\s+", " ", s).strip()
        if s.startswith("#"):
            s = re.sub(r"^(#{1,6})\s*", r"\1 ", s)
            s = re.sub(r"\s+#+$", "", s)
        if s.startswith("|"):
            if not s.endswith("|"):
                s += "|"
            cells = [c.strip() for c in s[1:-1].split("|")]
            s = "| " + " | ".join(cells) + " |"
        if s:
            out.append(s)
    return "\n".join(out).strip()


def _row_cells(line: str) -> list[str]:
    return [c.strip() for c in line[1:-1].split("|")]


def _is_sep(line: str) -> bool:
    return set(line) <= set("|-")


def plain_text(md: str) -> str:
    """Markdown -> flat text (no syntax). Used for CER / WER / key fields."""
    parts = []
    for line in canonical_md(md).splitlines():
        if not line:
            continue
        if line.startswith("|"):
            if _is_sep(line):
                continue
            line = " ".join(c for c in _row_cells(line) if c)
        else:
            line = re.sub(r"^#{1,6} ", "", line)
            line = re.sub(r"^- ", "", line)
        parts.append(line)
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


# ------------------------------------------------------------------ text metrics
def cer(ref: str, hyp: str) -> float:
    r, h = plain_text(ref), plain_text(hyp)
    return 1.0 if not h else float(jiwer.cer(r, h))


def wer(ref: str, hyp: str) -> float:
    r, h = plain_text(ref), plain_text(hyp)
    return 1.0 if not h else float(jiwer.wer(r, h))


def norm_edit_distance(ref: str, hyp: str) -> float:
    """Levenshtein distance on the canonical Markdown (so structure counts), in [0, 1]."""
    return float(Levenshtein.normalized_distance(canonical_md(ref), canonical_md(hyp)))


# ------------------------------------------------------------------ headings
def _key(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", t.lower())


def headings(md: str) -> list[tuple[int, str]]:
    res = []
    for line in canonical_md(md).splitlines():
        m = _HEADING.match(line)
        if m:
            res.append((len(m.group(1)), _key(m.group(2))))
    return res


def heading_f1(ref: str, hyp: str) -> float:
    """A heading counts as correct only if text (fuzzy >= 85) AND level match."""
    R, H = headings(ref), headings(hyp)
    if not R:
        return NAN
    used, tp = set(), 0
    for lvl, k in R:
        best, best_s = None, 0
        for j, (l2, k2) in enumerate(H):
            if j in used or l2 != lvl:
                continue
            s = fuzz.ratio(k, k2)
            if s >= 85 and s > best_s:
                best, best_s = j, s
        if best is not None:
            used.add(best)
            tp += 1
    if tp == 0:
        return 0.0
    p, r = tp / len(H), tp / len(R)
    return 2 * p * r / (p + r)


# ------------------------------------------------------------------ tables (TEDS)
def parse_tables(md: str) -> list[list[list[str]]]:
    """Pipe tables in canonical Markdown -> list of tables (rows of cells)."""
    tables, cur = [], []
    for line in canonical_md(md).splitlines() + [""]:
        if line.startswith("|"):
            if not _is_sep(line):
                cur.append(_row_cells(line))
        elif cur:
            tables.append(cur)
            cur = []
    return tables


class _Node:
    def __init__(self, tag, text="", children=None):
        self.tag, self.text, self.children = tag, text, children or []


def _tree(rows):
    return _Node("table", children=[
        _Node("tr", children=[_Node("td", text=c) for c in r]) for r in rows])


def _size(n):
    return 1 + sum(_size(c) for c in n.children)


class _Cfg(Config):
    def rename(self, a, b):
        if a.tag != b.tag:
            return 1.0
        if a.tag == "td":
            return Levenshtein.normalized_distance(a.text, b.text)
        return 0.0

    def children(self, node):
        return node.children


def teds(ref_rows, hyp_rows) -> float:
    """Tree-Edit-Distance-based Similarity: 1 - TED / max(|T1|, |T2|)."""
    t1, t2 = _tree(ref_rows), _tree(hyp_rows)
    d = APTED(t1, t2, _Cfg()).compute_edit_distance()
    return max(0.0, 1.0 - d / max(_size(t1), _size(t2)))


def table_teds(ref: str, hyp: str) -> float:
    """Mean TEDS over reference tables (each matched greedily to its best hyp table).
    NaN if the reference page has no table. Unmatched reference tables score 0."""
    RT, HT = parse_tables(ref), parse_tables(hyp)
    if not RT:
        return NAN
    if not HT:
        return 0.0
    used, scores = set(), []
    for rt in RT:
        best, bj = 0.0, None
        for j, ht in enumerate(HT):
            if j in used:
                continue
            s = teds(rt, ht)
            if s > best:
                best, bj = s, j
        if bj is not None:
            used.add(bj)
        scores.append(best)
    return float(np.mean(scores))


# ------------------------------------------------------------------ reading order
def blocks(md: str) -> list[str]:
    """Reading blocks: paragraphs, headings, list items, table rows (in order)."""
    out, para = [], []

    def flush():
        if para:
            out.append(" ".join(para))
            para.clear()

    for line in canonical_md(md).splitlines():
        if not line:
            flush()
        elif line.startswith("|"):
            flush()
            if not _is_sep(line):
                out.append(" ".join(c for c in _row_cells(line) if c))
        elif line.startswith("#") or line.startswith("- "):
            flush()
            out.append(re.sub(r"^(#{1,6} |- )", "", line))
        else:
            para.append(line)
    flush()
    return [re.sub(r"\s+", " ", b).strip() for b in out if b.strip()]


def reading_order_tau(ref: str, hyp: str, min_len: int = 25, cutoff: float = 75) -> float:
    """Kendall's tau between reference order and the order in which the same blocks
    appear in the hypothesis. Each reference block is located in the hypothesis text
    with fuzzy partial matching (robust to OCR errors and re-wrapped lines)."""
    hyp_text = plain_text(hyp)
    idx, pos = [], []
    for i, b in enumerate(blocks(ref)):
        if len(b) < min_len or not hyp_text:
            continue
        al = fuzz.partial_ratio_alignment(b, hyp_text, score_cutoff=cutoff)
        if al is None:
            continue
        idx.append(i)
        pos.append(al.dest_start)
    if len(idx) < 3:
        return 0.0 if blocks(ref) else NAN   # almost nothing recovered
    tau, _ = kendalltau(idx, pos)
    return NAN if tau != tau else float(tau)


# ------------------------------------------------------------------ key fields
_PERSON = r"([A-Z][A-Za-z'\-]+ [A-Z][A-Za-z'\-]+)"
_FIELD_PATTERNS = {
    "date": re.compile(r"\b(\d{4}-\d{2}-\d{2})\b"),
    "value": re.compile(
        r"(?<![\d.])(\d+(?:\.\d+)?\s?(?:mg/dL|g/dL|mmol/L|mmHg|bpm|mg|mL|kg|%))(?![A-Za-z])"),
    "mrn": re.compile(r"MRN\s*:?\s*#?\s*(\d{5,})"),
    "patient": re.compile(r"Patient\s*:\s*" + _PERSON),
    "doctor": re.compile(r"Dr\.\s*" + _PERSON),
}


def _norm_field(v: str) -> str:
    return re.sub(r"\s+", "", v).lower()


def extract_fields(text: str) -> set[tuple[str, str]]:
    found = set()
    for kind, pat in _FIELD_PATTERNS.items():
        for m in pat.finditer(text):
            found.add((kind, _norm_field(m.group(1))))
    return found


def load_gold_fields(path: Path) -> set[tuple[str, str]]:
    return {(t, _norm_field(v)) for t, v in json.loads(Path(path).read_text(encoding="utf-8"))}


def key_field_f1(gold: set, hyp: str) -> float:
    pred = extract_fields(plain_text(hyp))
    if not gold:
        return NAN
    tp = len(gold & pred)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


# ------------------------------------------------------------------ aggregate
TARGETS = {  # metric: (direction, digital target, scanned target)
    "cer": ("max", 0.02, 0.05),
    "wer": ("max", 0.05, 0.10),
    "ned": ("max", 0.10, 0.10),
    "teds": ("min", 0.85, 0.85),
    "heading_f1": ("min", 0.90, 0.90),
    "tau": ("min", 0.90, 0.90),
    "key_f1": ("min", 0.95, 0.95),
}


def meets(metric: str, value: float, kind: str):
    """True / False / None (metric not applicable)."""
    if value is None or value != value:
        return None
    d, dig, sc = TARGETS[metric]
    t = dig if kind == "digital" else sc
    return bool(value <= t) if d == "max" else bool(value >= t)


def score_page(ref_md: str, hyp_md: str, gold_fields: set) -> dict:
    return {
        "cer": cer(ref_md, hyp_md),
        "wer": wer(ref_md, hyp_md),
        "ned": norm_edit_distance(ref_md, hyp_md),
        "teds": table_teds(ref_md, hyp_md),
        "heading_f1": heading_f1(ref_md, hyp_md),
        "tau": reading_order_tau(ref_md, hyp_md),
        "key_f1": key_field_f1(gold_fields, hyp_md),
    }
