"""Score every tool in outputs/ against the reference Markdown.

  python src/evaluate.py            -> results/per_page.csv, summary.csv, summary.md
"""
import json

import pandas as pd

import metrics as M
from common import KEYS, OUT, REF, RESULTS, load_manifest

METRICS = ["cer", "wer", "ned", "teds", "heading_f1", "tau", "key_f1"]


def main():
    RESULTS.mkdir(exist_ok=True)
    man = load_manifest()
    rows = []
    for tdir in sorted(p for p in OUT.iterdir() if p.is_dir()):
        for _, r in man.iterrows():
            f = tdir / f"{r.page_id}.md"
            if not f.exists():
                continue
            meta = json.loads((tdir / f"{r.page_id}.json").read_text(encoding="utf-8")) if (tdir / f"{r.page_id}.json").exists() else {}
            ref = (REF / f"{r.page_id}.md").read_text(encoding="utf-8")
            gold = M.load_gold_fields(KEYS / f"{r.page_id}.json")
            rows.append(dict(tool=tdir.name, page_id=r.page_id, kind=r.kind, doc_type=r.doc_type,
                             **M.score_page(ref, f.read_text(encoding="utf-8"), gold),
                             seconds=meta.get("seconds"), cost_usd=meta.get("cost_usd"),
                             error=meta.get("error")))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "per_page.csv", index=False)
    agg = df.groupby(["tool", "kind"])[METRICS + ["seconds", "cost_usd"]].mean(numeric_only=True)
    agg["n_pages"] = df.groupby(["tool", "kind"]).size()
    agg.to_csv(RESULTS / "summary.csv")

    # pretty table with pass/fail marks against the targets
    out = []
    for (tool, kind), r in agg.iterrows():
        row = {"tool": tool, "kind": kind, "n": int(r.n_pages)}
        for m in METRICS:
            ok = M.meets(m, r[m], kind)
            row[m] = "n/a" if ok is None else f"{r[m]:.3f} {'✓' if ok else '✗'}"
        row["s/page"] = f"{r.seconds:.2f}"
        row["$/page"] = f"{r.cost_usd:.5f}"
        row["targets met"] = sum(M.meets(m, r[m], kind) is True for m in METRICS)
        out.append(row)
    table = pd.DataFrame(out).sort_values(["kind", "targets met"], ascending=[True, False])
    md = "# Results (mean over pages; ✓ = meets target)\n\n" + table.to_markdown(index=False) + "\n"
    md += "\nTargets: " + ", ".join(
        f"{m} {'≤' if d == 'max' else '≥'} {dg}/{sc} (digital/scanned)" for m, (d, dg, sc) in M.TARGETS.items()) + "\n"
    (RESULTS / "summary.md").write_text(md, encoding="utf-8")
    print("Wrote results/summary.csv and results/summary.md")
    print("\nWorst 3 pages by CER per tool:")
    print(df.sort_values("cer", ascending=False).groupby("tool").head(3)[["tool", "page_id", "doc_type", "cer", "teds", "tau"]].to_string(index=False))


if __name__ == "__main__":
    main()
