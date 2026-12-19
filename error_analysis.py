"""VideoMotionSearch: error analysis of 20 failures (grade contract, A- milestone).

Takes a system's top-1 window for every validation query, calls it a failure when it overlaps the
true moment by less than IoU 0.5, sorts every failure into an automatic category, and samples
20 failures (as even across categories as possible) into a CSV for you to look at and re-label by
eye with the categories from the contract.

Automatic categories (from the numbers alone):
  wrong time, repeated action   no overlap with any true window, and the query has 2+ true windows
  wrong time, single moment     no overlap, and the query has one true window
  overlaps, too long            overlaps a true window but is much longer than it
  overlaps, too short           overlaps a true window but is much shorter than it
  overlaps, shifted             overlaps with a similar length but slid off

Run from inside moment_detr:
    python error_analysis.py
    python error_analysis.py --sub vms_results/baseline_localization_val.jsonl --out vms_results/errors_baseline.csv
"""
import argparse
import collections
import csv
import json
import random
import sys


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def categorize(pred, truths):
    best = max(truths, key=lambda g: iou(pred, g))
    score = iou(pred, best)
    if score >= 0.5:
        return None, score, best
    overlap = max(0.0, min(pred[1], best[1]) - max(pred[0], best[0]))
    if overlap == 0:
        return ("wrong time, repeated action" if len(truths) > 1 else "wrong time, single moment"), score, best
    p_len, g_len = pred[1] - pred[0], best[1] - best[0]
    if p_len >= 1.5 * g_len:
        return "overlaps, too long", score, best
    if p_len <= g_len / 1.5:
        return "overlaps, too short", score, best
    return "overlaps, shifted", score, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/highlight_val_release.jsonl")
    ap.add_argument("--sub", default="vms_results/reranker_localization_val.jsonl")
    ap.add_argument("--out", default="vms_results/errors_reranker_20.csv")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    gt = {d["qid"]: d for d in load_jsonl(args.gt)}
    fails, total = [], 0
    for s in load_jsonl(args.sub):
        d = gt.get(s["qid"])
        if d is None or not s["pred_relevant_windows"]:
            continue
        total += 1
        top = max(s["pred_relevant_windows"], key=lambda w: w[2])[:2]
        cat, score, best = categorize(top, d["relevant_windows"])
        if cat:
            fails.append({"qid": d["qid"], "query": d["query"], "vid": d["vid"], "pred": top,
                          "truth": d["relevant_windows"], "iou": score, "auto_category": cat})

    counts = collections.Counter(f["auto_category"] for f in fails)
    print(f"{total} queries, {len(fails)} top-1 failures ({len(fails) / total:.1%}) at IoU 0.5\n")
    print("All failures by automatic category:")
    for cat, n in counts.most_common():
        print(f"  {cat:30s} {n:5d}  ({n / len(fails):.1%} of failures)")

    rng = random.Random(args.seed)
    by_cat = collections.defaultdict(list)
    for f in fails:
        by_cat[f["auto_category"]].append(f)
    for v in by_cat.values():
        rng.shuffle(v)
    sample, cats = [], sorted(by_cat)
    while len(sample) < min(args.n, len(fails)):  # round-robin across categories
        for c in cats:
            if by_cat[c] and len(sample) < args.n:
                sample.append(by_cat[c].pop())
    sample.sort(key=lambda f: f["auto_category"])

    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["qid", "query", "video", "predicted_window_s", "true_windows_s", "iou", "auto_category",
                    "your_category (wrong action same objects / right action wrong time / wrong person / other)",
                    "notes"])
        for f in sample:
            w.writerow([f["qid"], f["query"], f["vid"], f"{f['pred'][0]:.0f}-{f['pred'][1]:.0f}",
                        "; ".join(f"{a:.0f}-{b:.0f}" for a, b in f["truth"]), f"{f['iou']:.2f}",
                        f["auto_category"], "", ""])
    print(f"\nWrote {len(sample)} sampled failures to {args.out}")
    print("Open it, watch each predicted vs true window, and fill in the 'your_category' column.")
    for f in sample[:5]:
        print(f"  [{f['auto_category']}] {f['query']!r}  predicted {f['pred'][0]:.0f}-{f['pred'][1]:.0f}  truth {f['truth']}")


if __name__ == "__main__":
    sys.exit(main())
