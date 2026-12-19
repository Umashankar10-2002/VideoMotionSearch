"""VideoMotionSearch: boundary refinement (grade contract, moved up to the A list).

Every returned window is trimmed or extended using the per-clip similarity curve (the text's
similarity to each 2-second clip). Starting from the best clip inside the window, the window grows
left and right while the (lightly smoothed) curve stays above

    threshold = baseline_level + tau * (peak - baseline_level)

where baseline_level is the video's median similarity and peak is the best value inside the window.
It may reach up to MAX_GROW clips beyond the original window. tau is tuned on the same 1,000 training
queries the reranker used (best mean IoU of the top-1 window), then applied to the validation results.

Run from inside moment_detr, after reranker.py:
    python refine.py
    python refine.py --sub vms_results/baseline_localization_val.jsonl --out vms_results/baseline_refined_val.jsonl
Then score the file it writes with the official eval.py command it prints.
"""
import argparse
import json
import os
import sys

import numpy as np

from baseline import CLIP_SEC, iou, load_jsonl, load_video, nms, normalize, window_vectors, windows_for
from reranker import TextEncoder

MAX_GROW = 15  # clips (30 s) a window may extend past its original edges
TAUS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def smooth(s, k=3):
    pad = np.pad(s, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def refine_window(curve, window_s, tau):
    """curve: smoothed per-clip similarity. window_s = (start_s, end_s). Returns the refined (start_s, end_s)."""
    n = len(curve)
    a, b = int(window_s[0] // CLIP_SEC), min(n, int(np.ceil(window_s[1] / CLIP_SEC)))
    if b <= a:
        return tuple(window_s)
    peak_i = a + int(np.argmax(curve[a:b]))
    base = float(np.median(curve))
    thr = base + tau * (float(curve[peak_i]) - base)
    lo, hi = peak_i, peak_i + 1
    while lo - 1 >= max(0, a - MAX_GROW) and curve[lo - 1] >= thr:
        lo -= 1
    while hi < min(n, b + MAX_GROW) and curve[hi] >= thr:
        hi += 1
    return (lo * CLIP_SEC, hi * CLIP_SEC)


def curve_for(clips, q):
    return smooth(clips @ q)


def hit(preds, truths, k, thr):
    ranked = sorted(preds, key=lambda w: -w[2])[:k]
    return any(iou(w[:2], g) >= thr for w in ranked for g in truths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="features/clip_features")
    ap.add_argument("--out-dir", default="vms_results")
    ap.add_argument("--sub", default="vms_results/reranker_localization_val.jsonl")
    ap.add_argument("--out", default="vms_results/reranker_refined_val.jsonl")
    ap.add_argument("--tune-n", type=int, default=1000)
    args = ap.parse_args()

    enc = TextEncoder(os.path.join(args.out_dir, "text_cache.npy"))
    val = {d["qid"]: d for d in load_jsonl("data/highlight_val_release.jsonl")}
    train = load_jsonl("data/highlight_train_release.jsonl")
    rng = np.random.default_rng(0)  # same draw as reranker.py, so its cached text embeddings are reused
    tune_set = [train[i] for i in rng.choice(len(train), min(args.tune_n, len(train)), replace=False)]

    # ---- tune tau on training queries: refine the baseline's own top-1 window, maximise mean IoU
    emb = enc.encode([d["query"] for d in tune_set])
    ious = {t: [] for t in (None,) + TAUS}
    for d in tune_set:
        try:
            clips = load_video(args.feat_dir, d["vid"], d["duration"])
        except FileNotFoundError:
            continue
        q = emb[d["query"]]
        wins = windows_for(len(clips))
        top = wins[int(np.argmax(window_vectors(clips, wins) @ q))]
        top_s = (top[0] * CLIP_SEC, top[1] * CLIP_SEC)
        curve = curve_for(clips, q)
        best = lambda w: max(iou(w, g) for g in d["relevant_windows"])
        ious[None].append(best(top_s))
        for t in TAUS:
            ious[t].append(best(refine_window(curve, top_s, t)))
    print(f"Tuning on {len(ious[None])} training queries (mean IoU of the top-1 window):")
    print(f"  no refinement      {np.mean(ious[None]):.3f}")
    for t in TAUS:
        print(f"  tau = {t:.1f}          {np.mean(ious[t]):.3f}")
    tau = max(TAUS, key=lambda t: np.mean(ious[t]))
    if np.mean(ious[tau]) <= np.mean(ious[None]):
        print("  refinement does not help on the training queries; keeping tau anyway so the effect is measured")
    print(f"Chosen tau = {tau}\n")

    # ---- apply to the validation submission
    subs = load_jsonl(args.sub)
    emb = enc.encode([val[s["qid"]]["query"] for s in subs if s["qid"] in val])
    before = {(k, t): [] for k in (1, 5) for t in (0.5, 0.7)}
    after = {(k, t): [] for k in (1, 5) for t in (0.5, 0.7)}
    mean_iou_b, mean_iou_a, longer, shorter, n_top = [], [], 0, 0, 0
    with open(args.out, "w") as f:
        for s in subs:
            d = val.get(s["qid"])
            if d is None:
                continue
            clips = load_video(args.feat_dir, d["vid"], d["duration"])
            curve = curve_for(clips, emb[d["query"]])
            old = s["pred_relevant_windows"]
            new = [list(refine_window(curve, w[:2], tau)) + [w[2]] for w in old]
            new = [list(c) for c in nms(sorted(map(tuple, new), key=lambda c: -c[2]))]
            truths = d["relevant_windows"]
            for k in (1, 5):
                for t in (0.5, 0.7):
                    before[(k, t)].append(hit(old, truths, k, t))
                    after[(k, t)].append(hit(new, truths, k, t))
            t_old, t_new = max(old, key=lambda w: w[2]), max(new, key=lambda w: w[2])
            mean_iou_b.append(max(iou(t_old[:2], g) for g in truths))
            mean_iou_a.append(max(iou(t_new[:2], g) for g in truths))
            n_top += 1
            longer += (t_new[1] - t_new[0]) > (t_old[1] - t_old[0])
            shorter += (t_new[1] - t_new[0]) < (t_old[1] - t_old[0])
            f.write(json.dumps({**s, "pred_relevant_windows": new}) + "\n")

    print(f"Validation ({n_top} queries), {os.path.basename(args.sub)} -> {os.path.basename(args.out)}")
    print(f"{'':22s} {'before':>8s} {'after':>8s}")
    for (k, t) in before:
        print(f"  R@{k} IoU {t}         {np.mean(before[(k, t)]):8.1%} {np.mean(after[(k, t)]):8.1%}")
    print(f"  mean top-1 IoU      {np.mean(mean_iou_b):8.3f} {np.mean(mean_iou_a):8.3f}")
    print(f"  top-1 window made longer for {longer / n_top:.0%} of queries, shorter for {shorter / n_top:.0%}")
    print("\nOfficial scoring (mAP etc.):")
    print(f"  PYTHONPATH=. python standalone_eval/eval.py --submission_path {args.out} "
          f"--gt_path data/highlight_val_release.jsonl --save_path {args.out.replace('.jsonl', '_metrics.json')}")


if __name__ == "__main__":
    sys.exit(main())
