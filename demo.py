"""VideoMotionSearch: 20-second live demo. Type a sentence, get the moment.

  python demo.py --qid 2579                      # a validation query, shows the true window too
  python demo.py --vid NUsG9BgSes0_210.0_360.0 --query "a man cooks over an open fire"
  python demo.py --qid 2579 --open               # also opens the best moment in your browser

It searches inside ONE 150-second video (the same setting as the main results): slide windows of
10 to 100 s, score each against the sentence with CLIP, keep the best non-overlapping ones, then grow
each window to the full action (boundary refinement, tau 0.2). Prints the top 3 moments with a
YouTube link that starts at the right second.
"""
import argparse
import os
import sys
import webbrowser

import numpy as np

from baseline import CLIP_SEC, iou, load_jsonl, load_video, nms, window_vectors, windows_for
from reranker import TextEncoder, refine_window, smooth


def link(vid, start_s):
    yt, base, _ = vid.rsplit("_", 2)
    return f"https://www.youtube.com/watch?v={yt}&t={int(float(base) + start_s)}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qid", type=int)
    ap.add_argument("--vid")
    ap.add_argument("--query")
    ap.add_argument("--data", default="data/highlight_val_release.jsonl")
    ap.add_argument("--feat-dir", default="features/clip_features")
    ap.add_argument("--out-dir", default="vms_results")
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--open", action="store_true", help="open the best moment in your browser")
    args = ap.parse_args()

    truth, duration = None, 150
    if args.qid is not None:
        d = next(x for x in load_jsonl(args.data) if x["qid"] == args.qid)
        args.vid, args.query, duration, truth = d["vid"], d["query"], d["duration"], d["relevant_windows"]
    if not (args.vid and args.query):
        sys.exit("give --qid, or both --vid and --query")

    print(f'\nQuery: "{args.query}"\nVideo: {args.vid}')
    clips = load_video(args.feat_dir, args.vid, duration)
    q = TextEncoder(os.path.join(args.out_dir, "text_cache.npy")).encode([args.query])[args.query]

    wins = windows_for(len(clips))
    scores = window_vectors(clips, wins) @ q
    order = np.argsort(-scores)
    cands = [(wins[i][0] * CLIP_SEC, wins[i][1] * CLIP_SEC, float(scores[i])) for i in order[:400]]
    curve = smooth(clips @ q)
    shown = []
    for s, e, sc in nms(cands, thr=0.5, keep=10):
        g = refine_window(curve, (s, e), args.tau)
        if all(iou(g, o) < 0.7 for o in shown):
            shown.append(g)
        if len(shown) == 3:
            break

    print("\nTop moments (after growing each window to the full action):")
    for r, (s, e) in enumerate(shown, 1):
        print(f"  {r}. {int(s)}-{int(e)} s   {link(args.vid, s)}")
    if truth:
        print("\nLabeled by annotators:", ", ".join(f"{a}-{b} s" for a, b in truth))
        best = max(iou(shown[0], tuple(t)) for t in truth)
        print(f"Overlap of result 1 with the labeled moment (IoU): {best:.2f}  ->  {'RIGHT' if best >= 0.5 else 'miss'} at the 0.5 standard")
    if args.open and shown:
        webbrowser.open(link(args.vid, shown[0][0]))


if __name__ == "__main__":
    main()
