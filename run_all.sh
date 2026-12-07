#!/usr/bin/env bash
# End-to-end run, 100% free: open VLM on a GPU (Colab T4). See colab_run.ipynb.
set -e
python src/make_synthetic_data.py
python src/run_baselines.py --tools pymupdf4llm docling marker tesseract ocrmypdf_pymupdf4llm
python src/run_baselines.py --tools vlm_qwen            # open VLM, ~7 GB, T4-friendly
# optional second VLM (olmOCR, 4-bit): python src/run_baselines.py --tools vlm_olmocr_hf
python src/run_cascade.py --primary docling --secondary pymupdf4llm --secondary-ocr tesseract --vlm vlm_qwen
python src/evaluate.py
python src/report.py --cascade cascade --vlm vlm_qwen
