"""Look at what a tool got wrong on specific pages (headings + diff against the reference).

  python src/inspect_pages.py --tool vlm_qwen --pages page_04 page_08 page_13
"""
import argparse
import difflib

import metrics as M
from common import OUT, REF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", required=True)
    ap.add_argument("--pages", nargs="+", required=True)
    ap.add_argument("--context", type=int, default=0)
    a = ap.parse_args()
    for pid in a.pages:
        ref = (REF / f"{pid}.md").read_text(encoding="utf-8")
        hyp = (OUT / a.tool / f"{pid}.md").read_text(encoding="utf-8")
        print("=" * 78, f"\n{a.tool} / {pid}   heading_f1={M.heading_f1(ref, hyp):.2f}")
        print("reference headings:", [(l, k) for l, k in M.headings(ref)])
        print("tool headings     :", [(l, k) for l, k in M.headings(hyp)])
        d = difflib.unified_diff(M.canonical_md(ref).splitlines(), M.canonical_md(hyp).splitlines(),
                                 "reference", a.tool, lineterm="", n=a.context)
        print("\n".join(list(d)[:60]) or "(identical after normalisation)")


if __name__ == "__main__":
    main()
