"""Cheap-first cascade: primary engine everywhere, VLM only on pages the router flags.

Needs cached outputs (run_baselines.py) for: primary, secondary (digital pages),
secondary-ocr (scanned pages) and the VLM. Writes outputs/cascade/<page>.md + meta
whose seconds / cost = primary + secondary + router + (VLM only if routed).

  python src/run_cascade.py --primary docling --secondary pymupdf4llm \
         --secondary-ocr tesseract --vlm vlm_claude
"""
import argparse
import json
import time

import converters as C
import metrics as M
import router
from common import KEYS, OUT, PDFS, REF, RESULTS, load_manifest


def _load(tool, pid):
    md = (OUT / tool / f"{pid}.md").read_text(encoding="utf-8")
    meta = json.loads((OUT / tool / f"{pid}.json").read_text(encoding="utf-8"))
    return md, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", required=True)
    ap.add_argument("--secondary", required=True)
    ap.add_argument("--secondary-ocr", required=True)
    ap.add_argument("--vlm", required=True)
    ap.add_argument("--allow-fallback", action="store_true",
                    help="keep primary output when the VLM fails (default: stop, so results are never faked)")
    a = ap.parse_args()
    (OUT / "cascade").mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for _, r in load_manifest().iterrows():
        pid, kind = r.page_id, r.kind
        pdf = PDFS / f"{pid}.pdf"
        p_md, p_meta = _load(a.primary, pid)
        s_md, s_meta = _load(a.secondary_ocr if kind == "scanned" else a.secondary, pid)
        t0 = time.perf_counter()
        sig = router.page_signals(pdf, p_md, s_md)
        use_vlm, reasons = router.route(sig)
        t_router = time.perf_counter() - t0
        sec = p_meta["seconds"] + s_meta["seconds"] + t_router
        cost = p_meta["cost_usd"] + s_meta["cost_usd"] + t_router / 3600 * C.HOURLY["cpu"]
        md, err = p_md, p_meta.get("error")
        if use_vlm:
            if not (OUT / a.vlm / f"{pid}.md").exists():
                v_md, v_meta = C.run_tool(a.vlm, pdf)
                (OUT / a.vlm).mkdir(exist_ok=True)
                (OUT / a.vlm / f"{pid}.md").write_text(v_md, encoding="utf-8")
                (OUT / a.vlm / f"{pid}.json").write_text(json.dumps(v_meta), encoding="utf-8")
            md, v_meta = _load(a.vlm, pid)
            sec += v_meta["seconds"]; cost += v_meta["cost_usd"]
            if v_meta.get("error") and not a.allow_fallback:
                raise SystemExit(f"VLM failed on {pid}: {v_meta['error']}\n"
                                 f"Fix it, delete outputs/{a.vlm}/ and re-run (or pass --allow-fallback).")
            if v_meta.get("error"):
                md = p_md
                err = f"VLM unavailable; kept primary output: {v_meta['error']}"
            else:
                err = v_meta.get("error")
        (OUT / "cascade" / f"{pid}.md").write_text(md, encoding="utf-8")
        (OUT / "cascade" / f"{pid}.json").write_text(json.dumps(
            {"seconds": sec, "cost_usd": cost, "error": err, "routed_to_vlm": use_vlm, "reasons": reasons}))

        # was routing needed? (primary missed any target)
        ref = (REF / f"{pid}.md").read_text(encoding="utf-8")
        sc = M.score_page(ref, p_md, M.load_gold_fields(KEYS / f"{pid}.json"))
        failed = any(M.meets(k, v, kind) is False for k, v in sc.items())
        rows.append(dict(page_id=pid, kind=kind, routed=use_vlm, primary_failed=failed,
                         reasons=",".join(reasons)))
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "routing.csv", index=False)
    print(df.to_string(index=False))
    tp = ((df.routed) & (df.primary_failed)).sum()
    print(f"\nrouted {df.routed.sum()}/{len(df)} pages | primary failed on {df.primary_failed.sum()} | "
          f"router recall {tp / max(1, df.primary_failed.sum()):.2f} | precision {tp / max(1, df.routed.sum()):.2f}")


if __name__ == "__main__":
    main()
