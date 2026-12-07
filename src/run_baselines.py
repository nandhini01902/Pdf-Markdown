"""Run one or more tools over every PDF and cache outputs/<tool>/<page>.md (+ .json meta).

  python src/run_baselines.py --tools pymupdf4llm docling marker tesseract
  python src/run_baselines.py --tools vlm_claude --pages page_11 page_12
"""
import argparse
import json

import converters as C
from common import OUT, PDFS, load_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools", nargs="+", required=True, choices=sorted(C.REGISTRY))
    ap.add_argument("--pages", nargs="*", help="subset of page ids")
    ap.add_argument("--force", action="store_true", help="re-run even if cached")
    a = ap.parse_args()
    pages = [p for p in load_manifest().page_id if not a.pages or p in a.pages]

    for tool in a.tools:
        (OUT / tool).mkdir(parents=True, exist_ok=True)
        print(f"== {tool}")
        warmed = False
        for pid in pages:
            md_path, meta_path = OUT / tool / f"{pid}.md", OUT / tool / f"{pid}.json"
            if md_path.exists() and not a.force:
                continue
            pdf = PDFS / f"{pid}.pdf"
            if not warmed and tool != "vlm_claude":
                C.run_tool(tool, pdf)            # warm-up: model loading is not per-page cost
                warmed = True
            md, meta = C.run_tool(tool, pdf)
            md_path.write_text(md, encoding="utf-8")
            meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
            status = f"ERROR {meta['error']}" if meta["error"] else f"{meta['seconds']:.2f}s ${meta['cost_usd']:.5f}"
            print(f"  {pid}: {status}")


if __name__ == "__main__":
    main()
