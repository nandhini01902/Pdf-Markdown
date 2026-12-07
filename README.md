# Capstone 1: PDF → Markdown for medical documents

Converts digital and scanned medical PDFs into clean Markdown (text, headings, tables, lists, reading order),
compares Docling / Marker / PyMuPDF4LLM / OCR / a VLM, and measures everything with the required metrics.

```
data/            pdfs/ reference/ keyfields/ manifest.csv     (generated, 20 pages)
outputs/<tool>/  <page>.md + <page>.json (seconds, cost)       (cached tool outputs)
results/         per_page.csv summary.csv summary.md routing.csv recommendation.md
src/             make_synthetic_data.py  converters.py  run_baselines.py  metrics.py
                 router.py  run_cascade.py  evaluate.py  report.py
tests/           test_metrics.py
```

## 0. Free run on Google Colab (T4) — start here
No paid API. The VLM is an open model (Qwen2.5-VL-3B, optionally olmOCR-7B 4-bit) run on the free Colab T4.
1. In VS Code, zip this project folder as `pstone1.zip` (no Google Drive needed; the notebook has an upload button).
2. Open `colab_run.ipynb` in Colab (File → Upload notebook), set runtime to **T4 GPU**, run top to bottom.
3. Download the final zip the notebook offers and unzip it over your VS Code project (`results/` and `outputs/`).
Notes: Docling/Marker output the page title as `##`; `converters.promote_title` promotes it to `#` (documented post-processing).
`run_cascade.py` now stops if the VLM fails instead of silently reusing the primary output (use `--allow-fallback` to override).

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # docling / marker are large; install only what you need
sudo apt-get install tesseract-ocr         # (macOS: brew install tesseract) for OCR baselines and the router
pytest tests                               # 9 metric unit tests should pass
export ANTHROPIC_API_KEY=...               # only for the hosted VLM option (synthetic/approved data only!)
```

Use Python 3.11 on Windows. Python 3.15 and newer can trigger source builds for native dependencies (Pillow, tree-sitter, and pyclipper).

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pytest tests
```

Install the native OCR tools before running Tesseract or OCRmyPDF:

```powershell
winget install --exact --id UB-Mannheim.TesseractOCR
winget install --exact --silent --id QPDF.QPDF
```

Install Ghostscript from https://ghostscript.com/releases/gsdnld.html and restart the terminal.
olmOCR (open VLM, needs an NVIDIA GPU, ~15 GB VRAM): follow its README, e.g. `pip install "olmocr[gpu]"`, then use `--tools vlm_olmocr`.
Its CLI flags change between releases, so check `converters.vlm_olmocr_tool` against the version you install.

## 2. Step-by-step (one week)

| Day | Do | Command |
|---|---|---|
| 1 | Build the ground-truth set (20 pages: 10 digital, 10 scanned, with tables, lists, two-column layouts) | `python src/make_synthetic_data.py` |
| 1 | Open 3–4 PDFs and reference `.md` files side by side. Understand what "correct" means. Run `pytest` | |
| 2 | Run the baselines | `python src/run_baselines.py --tools pymupdf4llm docling marker tesseract ocrmypdf_pymupdf4llm` |
| 3 | Score them, read the **worst pages' Markdown**, write down failure modes | `python src/evaluate.py` |
| 4 | Run the VLM on all pages (to learn its ceiling) | `python src/run_baselines.py --tools vlm_claude` (or `vlm_olmocr`) |
| 5 | Router + cascade; tune thresholds in `router.DEFAULT_CFG` using `results/routing.csv` | `python src/run_cascade.py --primary docling --secondary pymupdf4llm --secondary-ocr tesseract --vlm vlm_claude` |
| 6 | Re-score everything, draft the recommendation | `python src/evaluate.py && python src/report.py` |
| 7 | Edit `results/recommendation.md` to **one page**, present to mentor | |

## 3. How it works

**Ground truth.** `make_synthetic_data.py` builds each page as a list of blocks (heading, paragraph, list, table) and renders it twice:
a PDF (ReportLab) and the reference Markdown, so they always match. Page types: discharge summary, lab report (2 tables,
empty "flag" cells), medication list (table + list), two-column clinical note (reading-order test). The last 10 pages are
rasterised at 200 dpi, rotated ±1.5°, blurred, noised and given uneven lighting, then saved as **image-only PDFs** (no text layer).
`keyfields/*.json` is auto-seeded from the reference; for real pages, annotate it by hand.

**Tools** (`converters.py`): PyMuPDF4LLM, Docling (OCR on), Marker, plain Tesseract, OCRmyPDF→PyMuPDF4LLM, and a VLM
(Claude vision or olmOCR). Models are loaded once and a warm-up call is discarded, so seconds/page excludes model load.
Cost/page = seconds × hourly machine price (`CPU_USD_PER_HOUR`, `GPU_USD_PER_HOUR`) or API tokens × price
(`VLM_PRICE_IN_PER_MTOK`, `VLM_PRICE_OUT_PER_MTOK`; **update these to current prices**).

**Metrics** (`metrics.py`). All inputs go through `canonical_md` first, so cosmetic differences (bold, table padding,
bullet glyphs, escapes, code fences, `<!-- image -->`) are not counted as errors.

| Metric | Implementation |
|---|---|
| CER / WER | `jiwer` on `plain_text` (Markdown syntax removed, table cells flattened) → content accuracy only |
| Normalized edit distance | Levenshtein / max length on the canonical **Markdown** (structure counts) |
| TEDS | Pipe tables → tree (table → rows → cells); APTED tree-edit distance, cell rename cost = normalised Levenshtein; `1 − TED/max(size)`. Reference tables are matched greedily to the best hypothesis table; missing = 0 |
| Heading F1 | A heading is correct only if level matches and text fuzzy-matches (≥85) |
| Reading-order τ | Reference blocks (paragraphs, list items, table rows ≥25 chars) are fuzzy-located in the output; Kendall τ between reference order and found positions |
| Key-field F1 | Regex extraction of dates, `value+unit`, MRN, patient and doctor names from output vs. gold set; precision penalises hallucinated fields |
| Seconds, $ per page | From the run metadata |

Limits you should state in your write-up: HTML tables are not parsed (pipe tables only); extra tables in the output are not penalised
by TEDS; key-field extraction is regex-based; 20 pages gives wide confidence intervals; synthetic pages are cleaner than real ones.

**VLM rule** (`router.py`, no ground truth needed). Send a page to the VLM if **any** fires: scanned and Tesseract confidence < 80;
garbled characters > 2%; two tall text blocks side by side (multi-column); ragged/sparse table or ruled table the tool missed;
two independent engines disagree (CER > 0.10). `run_cascade.py` runs the cheap engine everywhere, calls the VLM only on flagged
pages, and bills the router and second engine honestly. It prints router **recall** (failed pages it caught) and **precision**.
Tune thresholds for recall ≥ 0.9 first, then reduce the VLM share.

## 4. What to deliver

1. `data/` ground-truth set + `src/` code (this repo).
2. `results/summary.md` and `per_page.csv`, with all 8 metrics per tool for digital and scanned pages.
3. One page (`results/recommendation.md`): best default tool per page type, the VLM rule with its measured recall/precision,
   cost per 1,000 pages for (a) best cheap tool, (b) VLM on everything, (c) cascade, failure modes with examples, remaining risks.

## 5. Using real or public data instead

Put PDFs in `data/pdfs/`, one page per file, and write `manifest.csv` (`page_id,kind,doc_type,layout,n_tables,n_key_fields`).
Create references by running the best tool, then **correcting by hand** (never leave tool output uncorrected, or you
measure agreement, not accuracy), and hand-write `keyfields/<page>.json` as `[["date","2024-05-01"], ["value","13.5 g/dL"], ...]`.
Sources: public-domain forms, open-access journal PDFs, OmniDocBench pages. Do **not** send real patient data to a hosted VLM without approval.

## 6. Troubleshooting

* `PyMuPDF4LLM` prints "Using Tesseract for OCR" on scanned pages: expected, it is part of its behaviour.
* Docling/Marker first run downloads models (minutes). Use a GPU if you have one (`hw` is detected automatically).
* A tool that crashes writes `error` to its `.json`; the page then scores as an empty output.
* Metrics look too good/bad? Run `pytest`, then diff one `outputs/<tool>/page_xx.md` against the reference by eye.
