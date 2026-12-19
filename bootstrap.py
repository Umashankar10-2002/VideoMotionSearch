"""Paired bootstrap significance tests for VideoMotionSearch (grade contract, A list).

Compares systems on the SAME queries. For each metric it resamples the validation queries with
replacement 10,000 times, recomputes the difference between two systems, and reports the mean
difference, a 95% confidence interval and a two-sided p-value.

Metrics (per query, then averaged): Recall@1 and Recall@5 at IoU 0.5 and 0.7 (a hit = one of the
top-k predicted windows overlaps a ground-truth window with IoU >= threshold).

Run from inside the moment_detr folder:
    python bootstrap.py
    python bootstrap.py --moment-detr run_on_video/moment_detr_ckpt/inference_hl_val_test_code_preds.jsonl
Submissions are Moment-DETR-format .jsonl files: {"qid":..., "pred_relevant_windows":[[start,end,score],...]}
"""
import argparse
import json
import sys

import numpy as np


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def hits(sub, gt, k, thr):
    """One 0/1 per ground-truth query (in gt order); a missing prediction counts as a miss."""
    preds = {d["qid"]: d["pred_relevant_windows"] for d in sub}
    out = np.zeros(len(gt))
    for i, g in enumerate(gt):
        ranked = sorted(preds.get(g["qid"], []), key=lambda w: -w[2])[:k]
        out[i] = any(iou(w[:2], r) >= thr for w in ranked for r in g["relevant_windows"])
    return out


def paired_bootstrap(a, b, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    diffs = (b[idx] - a[idx]).mean(axis=1)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return (b - a).mean(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), min(1.0, max(p, 1.0 / n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/highlight_val_release.jsonl")
    ap.add_argument("--baseline", default="vms_results/baseline_localization_val.jsonl")
    ap.add_argument("--reranker", default="vms_results/reranker_localization_val.jsonl")
    ap.add_argument("--moment-detr", default="", help="optional: Moment-DETR's released val predictions")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--out", default="vms_results/bootstrap_report.json")
    args = ap.parse_args()

    gt = load_jsonl(args.gt)
    systems = {"baseline": load_jsonl(args.baseline), "reranker": load_jsonl(args.reranker)}
    if args.moment_detr:
        systems["moment-detr"] = load_jsonl(args.moment_detr)
    pairs = [("baseline", "reranker")]
    if "moment-detr" in systems:
        pairs += [("reranker", "moment-detr"), ("baseline", "moment-detr")]

    report = {"n_queries": len(gt), "bootstrap_resamples": args.n, "pairs": {}}
    print(f"{len(gt)} queries, {args.n} bootstrap resamples\n")
    for a, b in pairs:
        print(f"{b}  minus  {a}")
        print(f"  {'metric':14s} {a:>10s} {b:>10s} {'diff':>8s}   95% CI           p")
        for k, thr in ((1, 0.5), (1, 0.7), (5, 0.5), (5, 0.7)):
            ha, hb = hits(systems[a], gt, k, thr), hits(systems[b], gt, k, thr)
            d, lo, hi, p = paired_bootstrap(ha, hb, args.n)
            name = f"R@{k} IoU{thr}"
            print(f"  {name:14s} {ha.mean():10.1%} {hb.mean():10.1%} {d:+8.1%}   [{lo:+.1%}, {hi:+.1%}]  {p:.4f}")
            report["pairs"].setdefault(f"{b} - {a}", {})[name] = {
                f"{a}": ha.mean(), f"{b}": hb.mean(), "diff": d, "ci95": [lo, hi], "p": p}
        print()
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    sys.exit(main())
