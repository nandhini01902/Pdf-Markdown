# Recommendation: PDF → Markdown for medical documents

20 synthetic pages (10 digital, 10 scanned), 8 metrics, free Colab T4. Costs assume $0.35/GPU-hour.

## Default tool per page type
| Page type | Default | Targets | CER | TEDS | Heading F1 | Key F1 | s/page |
|:--|:--|:--:|--:|--:|--:|--:|--:|
| Digital | **Docling** | 7/7 | 0.000 | 1.00 | 1.00 | 1.00 | 1.0 |
| Scanned | **Marker** | 7/7 | 0.000 | 1.00 | 1.00 | 1.00 | 2.7 |

On these 20 pages this pairing missed no per-page target. Marker also meets 7/7 on average for digital pages (2.0 s/page), so it is the simplest single-tool choice; its one per-page miss is a reading-order score of 0.87 on page 04 (two-column note). Docling is 5.7× slower on scanned pages (15.6 s/page, OCR on CPU) and missed targets on 4 of 10 scanned pages.

## VLM result and routing rule
Qwen2.5-VL-3B (free, open weights) read text and tables well (scanned CER 0.022, TEDS 0.996) but met only 6/7 targets on scanned and 5/7 on digital pages, mainly on **heading F1 (0.38 / 0.44)**. Its worst pages were the two-column clinical notes (08, 16, 20; CER ≈ 0.10).

**Route a page to the VLM if ANY:** scanned and OCR confidence < 80; garbled characters > 2%; ragged or missed table; two engines disagree (CER > 0.05). The multi-column check was switched off after tuning, because disagreement caught the same pages.
**Measured (Docling primary, tuned thresholds):** 9/20 pages routed, 4 needed it (13, 14, 17, 20), **recall 1.00, precision 0.44** (before tuning: 12/20, precision 0.33). The only signal that fired was engine disagreement, because the second engine (Tesseract, CER 0.22) is itself noisy on scans. With Marker as primary only 1 page failed, so the rule cannot be tuned meaningfully on it.

## Cost per 1,000 pages
| Strategy | $ | s/page | CER |
|:--|--:|--:|--:|
| (a) Marker everywhere | 0.23 | 2.4 | 0.002 |
| (b) VLM on every page | 1.86 | 19.1 | 0.024 |
| (c) Cascade (Docling + VLM on 9 flagged pages) | 1.81 | 23.0 | 0.010 |
| Recommended (Docling digital, Marker scanned, 50/50 mix) | ≈0.18 | – | ≈0.000 |

The cascade cost about 8× Marker and was less accurate, so it is not justified on this data.

## Failure modes
1. **Tesseract alone:** no structure (TEDS 0.00, heading F1 0.00).
2. **PyMuPDF4LLM, scanned:** 0/7 targets; page 17 CER 0.84.
3. **OCRmyPDF + PyMuPDF4LLM:** reading order breaks on two-column notes (page 20: CER 0.49, τ 0.50).
4. **Docling, scanned:** discharge summaries 13 and 17 had CER ≈ 0.10 (target 0.05).
5. **Qwen-3B:** accurate text but poor heading F1; two-column notes reach CER ≈ 0.10.
6. **Marker, digital:** reading order 0.87 on two-column page 04 (target 0.90).

## Decision
Use Docling for digital and Marker for scanned pages, about **$0.18 per 1,000 pages**. Keep the VLM as a fallback for pages that fail a quality check, not as a default.

## Risks
Synthetic, clean pages; no handwriting, stamps or multi-page tables; only 20 pages; router thresholds were tuned on the same pages, so recall and precision are optimistic; pipe tables only; key-field F1 is regex-based; Docling and Marker titles were promoted from `##` to `#`; costs are estimates; never send real patient data to a hosted VLM without approval.
