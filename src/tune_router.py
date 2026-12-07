"""Tune router thresholds on cached outputs (no GPU needed).

  python src/tune_router.py --primary docling --secondary pymupdf4llm --secondary-ocr tesseract

1. computes the router signals once per page,
2. labels a page 'needs VLM' if the PRIMARY tool missed any target on it (from results/per_page.csv),
3. tries a grid of thresholds and prints recall / precision / VLM share,
4. prints the config with recall >= 0.90 and the highest precision.
Warning: 20 pages is small, so a tuned rule is partly fitted to these pages; say so in the write-up.
"""
import argparse
import itertools

import pandas as pd

import metrics as M
import router
from common import OUT, PDFS, RESULTS, load_manifest

METRICS = ["cer", "wer", "ned", "teds", "heading_f1", "tau", "key_f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", required=True)
    ap.add_argument("--secondary", required=True)
    ap.add_argument("--secondary-ocr", required=True)
    ap.add_argument("--min-recall", type=float, default=0.90)
    a = ap.parse_args()

    pp = pd.read_csv(RESULTS / "per_page.csv")
    pp = pp[pp.tool == a.primary].set_index("page_id")
    rows = []
    for _, r in load_manifest().iterrows():
        pid = r.page_id
        p_md = (OUT / a.primary / f"{pid}.md").read_text(encoding="utf-8")
        sec_tool = a.secondary_ocr if r.kind == "scanned" else a.secondary
        s_md = (OUT / sec_tool / f"{pid}.md").read_text(encoding="utf-8")
        sig = router.page_signals(PDFS / f"{pid}.pdf", p_md, s_md)
        failed = any(M.meets(m, pp.loc[pid, m], r.kind) is False for m in METRICS)
        rows.append((pid, r.kind, sig, failed))
    n_fail = sum(f for *_, f in rows)
    print(f"primary={a.primary}: failed on {n_fail}/{len(rows)} pages")

    res = []
    for dd, ds, mc in itertools.product([0.05, 0.10, 0.15, 0.20, 0.30, 0.50],
                                        [None, 0.10, 0.20, 0.30, 0.40, 0.60, 1.01],
                                        [True, False]):
        cfg = dict(router.DEFAULT_CFG, max_disagreement=dd, max_disagreement_scanned=ds, flag_multicolumn=mc)
        routed = [router.route(sig, cfg)[0] for _, _, sig, _ in rows]
        tp = sum(x and f for x, (*_, f) in zip(routed, rows))
        res.append(dict(max_disagreement=dd, max_disagreement_scanned=ds, flag_multicolumn=mc,
                        routed=sum(routed), recall=tp / max(1, n_fail), precision=tp / max(1, sum(routed))))
    df = pd.DataFrame(res).sort_values(["recall", "precision"], ascending=False)
    print(df.head(15).round(2).to_string(index=False))
    ok = df[df.recall >= a.min_recall].sort_values(["precision", "routed"], ascending=[False, True])
    if ok.empty:
        print("\nNo config reaches the recall target; keep the current rule or add signals.")
        return
    best = ok.iloc[0]
    print("\nSuggested DEFAULT_CFG changes (copy into src/router.py):")
    print(best.to_dict())
    df.to_csv(RESULTS / "router_tuning.csv", index=False)


if __name__ == "__main__":
    main()
