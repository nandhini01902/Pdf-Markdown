"""One wrapper per tool. Each takes a PDF path and returns (markdown, extra_meta).

Heavy libraries are imported lazily so a missing tool never breaks the others.
Add a new tool by writing a function and decorating it with @register(name, hw).

Cost model (edit to match your hardware / prices):
  local tools:  seconds/3600 * HOURLY[hw]       (cpu / gpu machine $ per hour)
  API tools:    tokens * price per token         (returned as extra['api_cost_usd'])
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import pymupdf

HOURLY = {"cpu": float(os.getenv("CPU_USD_PER_HOUR", 0.10)),
          "gpu": float(os.getenv("GPU_USD_PER_HOUR", 0.35)),
          "api": 0.0}
# Check current pricing for your model and update these (USD per million tokens).
VLM_MODEL = os.getenv("VLM_MODEL", "claude-sonnet-5-5")
PRICE_IN = float(os.getenv("VLM_PRICE_IN_PER_MTOK", 3.0))
PRICE_OUT = float(os.getenv("VLM_PRICE_OUT_PER_MTOK", 15.0))

REGISTRY: dict = {}


def promote_title(md: str) -> str:
    """Docling/Marker emit the page title as '##'. If a page has no '# ' heading, promote its
    first heading to level 1. Documented post-processing step (assumes one title per page)."""
    lines = md.splitlines()
    if any(re.match(r"^# \S", l) for l in lines):
        return md
    for i, l in enumerate(lines):
        m = re.match(r"^#{2,6}\s+(.*)$", l)
        if m:
            lines[i] = "# " + m.group(1)
            break
    return "\n".join(lines)


def register(name: str, hw: str = "cpu"):
    def deco(fn):
        REGISTRY[name] = (fn, hw)
        return fn
    return deco


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


# ---------------------------------------------------------------- baselines
@register("pymupdf4llm")
def pymupdf4llm_tool(pdf: Path):
    import pymupdf4llm
    return pymupdf4llm.to_markdown(str(pdf)), {}


@lru_cache(1)
def _docling():
    from docling.document_converter import DocumentConverter   # OCR is on by default
    return DocumentConverter()


@register("docling", hw="auto")
def docling_tool(pdf: Path):
    return promote_title(_docling().convert(str(pdf)).document.export_to_markdown()), {}


@lru_cache(1)
def _marker():
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    return PdfConverter(artifact_dict=create_model_dict())


@register("marker", hw="auto")
def marker_tool(pdf: Path):
    from marker.output import text_from_rendered
    text, _, _ = text_from_rendered(_marker()(str(pdf)))
    return promote_title(text), {}


# ---------------------------------------------------------------- OCR baselines
@register("tesseract")
def tesseract_tool(pdf: Path):
    """Plain OCR: text only, no headings/tables. Shows what structure-aware tools add."""
    import pytesseract
    from PIL import Image
    out = []
    for page in pymupdf.open(pdf):
        pix = page.get_pixmap(dpi=300)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        out.append(pytesseract.image_to_string(img, config="--psm 3"))
    return "\n\n".join(out), {}


@register("ocrmypdf_pymupdf4llm")
def ocrmypdf_pymupdf4llm_tool(pdf: Path):
    """Add a text layer with OCRmyPDF (Tesseract), then run PyMuPDF4LLM on it."""
    import pymupdf4llm
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "ocr.pdf"
        subprocess.run(["ocrmypdf", "--force-ocr", "--quiet", str(pdf), str(out)], check=True)
        return pymupdf4llm.to_markdown(str(out)), {}


# ---------------------------------------------------------------- VLMs
VLM_PROMPT = """Transcribe this page of a medical document into clean GitHub-flavoured Markdown.
Rules:
- Copy the text exactly. Do not summarise, correct, translate or add anything.
- Use # for the page title and ## for section headings.
- Render every table as a Markdown pipe table (header row, |---| separator, one row per line); keep empty cells empty.
- Render bullet lists with "- ".
- Follow the natural reading order (finish a column before starting the next).
- Keep all dates, names, ID numbers, values and units exactly as printed.
- Output ONLY the Markdown, with no code fences and no commentary."""


def _strip_fences(t: str) -> str:
    t = t.strip()
    t = re.sub(r"^```(?:markdown|md)?\s*\n", "", t)
    return re.sub(r"\n```\s*$", "", t)


@register("vlm_claude", hw="api")
def vlm_claude_tool(pdf: Path):
    """Hosted VLM (needs ANTHROPIC_API_KEY). Use ONLY synthetic / approved data."""
    import anthropic
    client = anthropic.Anthropic()
    parts, tin, tout = [], 0, 0
    for page in pymupdf.open(pdf):
        b64 = base64.b64encode(page.get_pixmap(dpi=200).tobytes("png")).decode()
        msg = client.messages.create(
            model=VLM_MODEL, max_tokens=4096,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                {"type": "text", "text": VLM_PROMPT}]}])
        parts.append(_strip_fences("".join(b.text for b in msg.content if b.type == "text")))
        tin += msg.usage.input_tokens
        tout += msg.usage.output_tokens
    return "\n\n".join(parts), {"api_cost_usd": tin * PRICE_IN / 1e6 + tout * PRICE_OUT / 1e6,
                                "tokens_in": tin, "tokens_out": tout}


@register("vlm_olmocr", hw="gpu")
def vlm_olmocr_tool(pdf: Path):
    """Open-weights VLM (olmOCR). Needs a recent NVIDIA GPU; see README for install.
    Calls olmOCR's own pipeline CLI on one PDF and reads the result back."""
    with tempfile.TemporaryDirectory() as ws:
        subprocess.run(["python", "-m", "olmocr.pipeline", ws, "--markdown", "--pdfs", str(pdf)],
                       check=True, capture_output=True)
        md_files = list(Path(ws, "markdown").glob("*.md"))
        if md_files:
            return md_files[0].read_text(encoding="utf-8"), {}
        # older olmOCR versions only write JSONL (Dolma format) under results/
        text = []
        for f in Path(ws, "results").glob("output_*.jsonl"):
            for line in f.read_text(encoding="utf-8").splitlines():
                text.append(json.loads(line)["text"])
        return "\n\n".join(text), {}


# ---- free, open-weights VLMs run with Hugging Face transformers (Colab T4: 16 GB, fp16, no bf16)
VLM_MAX_PIXELS = int(os.getenv("VLM_MAX_PIXELS", 1280 * 28 * 28))   # caps visual tokens (speed/VRAM)
VLM_MAX_NEW = int(os.getenv("VLM_MAX_NEW_TOKENS", 2048))


@lru_cache(2)
def _hf_vlm(model_id: str, four_bit: bool):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dtype = torch.float32 if os.getenv("VLM_DTYPE") == "fp32" else torch.float16   # T4 has no bf16
    kw = dict(torch_dtype=dtype, device_map="auto")
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kw).eval()
    proc = AutoProcessor.from_pretrained(model_id, max_pixels=VLM_MAX_PIXELS)
    return model, proc


def _hf_vlm_run(pdf: Path, model_id: str, four_bit: bool):
    import torch
    from PIL import Image
    model, proc = _hf_vlm(model_id, four_bit)
    parts, tout = [], 0
    for page in pymupdf.open(pdf):
        pix = page.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VLM_PROMPT}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[text], images=[img], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=VLM_MAX_NEW, do_sample=False)
        gen = out[0][inp["input_ids"].shape[1]:]
        tout += len(gen)
        parts.append(_strip_fences(proc.decode(gen, skip_special_tokens=True)))
    return "\n\n".join(parts), {"tokens_out": tout, "model": model_id}


@register("vlm_qwen", hw="gpu")
def vlm_qwen_tool(pdf: Path):
    """Qwen2.5-VL-3B-Instruct (Apache-2.0 / open weights). ~7 GB in fp16: fits a free Colab T4."""
    return _hf_vlm_run(pdf, os.getenv("HF_VLM_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct"), False)


@register("vlm_olmocr_hf", hw="gpu")
def vlm_olmocr_hf_tool(pdf: Path):
    """olmOCR-7B (a Qwen2-VL-7B fine-tune) loaded in 4-bit through transformers, so it fits a T4
    without vLLM / flash-attn. Uses our prompt, not olmOCR's own pipeline prompt."""
    return _hf_vlm_run(pdf, os.getenv("OLMOCR_MODEL", "allenai/olmOCR-7B-0225-preview"), True)


# ---------------------------------------------------------------- runner
def run_tool(name: str, pdf: Path):
    fn, hw = REGISTRY[name]
    if hw == "auto":
        hw = "gpu" if _cuda() else "cpu"
    t0 = time.perf_counter()
    md, extra, err = "", {}, None
    try:
        md, extra = fn(pdf)
    except Exception as e:                      # keep going; record the failure
        err = f"{type(e).__name__}: {e}"
    sec = time.perf_counter() - t0
    cost = sec / 3600 * HOURLY[hw] + extra.get("api_cost_usd", 0.0)
    return md, {"seconds": sec, "cost_usd": cost, "hw": hw, "error": err, **extra}
