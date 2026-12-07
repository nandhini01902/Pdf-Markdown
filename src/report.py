"""Draft the one-page recommendation from results/summary.csv (you then edit it).

  python src/report.py --cascade cascade --vlm vlm_qwen
"""
import argparse

import pandas as pd

import metrics as M
from common import RESULTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cascade", default="cascade")
    ap.add_argument("--vlm", default="vlm_qwen")
    a = ap.parse_args()
    s = pd.read_csv(RESULTS / "summary.csv")
    lines = ["# Recommendation: PDF -> Markdown for medical documents (DRAFT: edit me)\n"]
    for kind in ("digital", "scanned"):
        k = s[s.kind == kind].copy()
        k["met"] = k.apply(lambda r: sum(M.meets(m, r[m], kind) is True for m in
                                         ["cer", "wer", "ned", "teds", "heading_f1", "tau", "key_f1"]), axis=1)
        k = k.sort_values(["met", "cer"], ascending=[False, True])
        b = k.iloc[0]
        lines.append(f"**{kind.title()} pages:** best = `{b.tool}` ({int(b.met)}/7 targets, CER {b.cer:.3f}, "
                     f"TEDS {b.teds:.2f}, {b.seconds:.1f} s/page, ${b.cost_usd:.4f}/page).")
    lines.append("\n## Cost / quality of the strategies\n")
    keep = s[s.tool.isin([a.cascade, a.vlm]) | ~s.tool.isin([a.cascade, a.vlm])][
        ["tool", "kind", "cer", "teds", "tau", "key_f1", "seconds", "cost_usd"]]
    lines.append(keep.round(4).to_markdown(index=False))
    # cost per 1,000 pages (all 20 pages, digital+scanned mix) and router recall/precision
    allp = s.assign(w=s.n_pages).groupby("tool").apply(
        lambda g: pd.Series({"cost_per_1000": (g.cost_usd * g.w).sum() / g.w.sum() * 1000,
                             "sec_per_page": (g.seconds * g.w).sum() / g.w.sum(),
                             "cer": (g.cer * g.w).sum() / g.w.sum()}), include_groups=False)
    cheap = allp.drop(index=[t for t in (a.cascade, a.vlm) if t in allp.index]).sort_values("cer").iloc[0]
    lines.append("\n## Cost per 1,000 pages\n")
    rows = [("(a) best cheap tool: " + cheap.name, cheap)]
    if a.vlm in allp.index: rows.append(("(b) VLM on every page: " + a.vlm, allp.loc[a.vlm]))
    if a.cascade in allp.index: rows.append(("(c) cascade", allp.loc[a.cascade]))
    lines.append("| strategy | $/1000 pages | s/page | CER |\n|:--|--:|--:|--:|")
    lines += [f"| {n} | {r.cost_per_1000:.2f} | {r.sec_per_page:.1f} | {r.cer:.3f} |" for n, r in rows]
    rt = RESULTS / "routing.csv"
    if rt.exists():
        r = pd.read_csv(rt)
        tp = int(((r.routed) & (r.primary_failed)).sum())
        lines.append(f"\nRouter: sent {int(r.routed.sum())}/{len(r)} pages to the VLM; primary actually failed on "
                     f"{int(r.primary_failed.sum())}; **recall {tp / max(1, r.primary_failed.sum()):.2f}**, "
                     f"**precision {tp / max(1, r.routed.sum()):.2f}**.")
    lines += ["\n## When to use the VLM (router rule)\n",
              "Route a page to the VLM if ANY of: scanned with OCR confidence < 80; garbled-character ratio > 2%; "
              "two tall text blocks side by side (multi-column); ragged/sparse or missed table; "
              "two engines disagree by CER > 0.10. (Update with your tuned thresholds and routing.csv precision/recall.)",
              "\n## Failure modes observed\n- TODO (use `results/per_page.csv`, worst pages, and look at the Markdown).",
              "\n## Decision\n- TODO: default tool, VLM fallback, expected cost per 1,000 pages, remaining risks "
              "(synthetic data only, handwriting, stamps, multi-page tables, PHI handling for hosted VLMs)."]
    (RESULTS / "recommendation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
