"""VideoMotionSearch: CLIP baseline retriever (grade contract, B milestones).

Scores sliding windows (10, 20, 30 s, 2-s stride) by mean text-frame cosine similarity,
using the released QVHighlights CLIP clip features (one 512-d vector per 2-s clip).

Two settings:
  1. localization: rank windows inside the query's own video
     -> writes a Moment-DETR style submission you can score with standalone_eval/eval.py
  2. corpus: rank windows across ALL validation videos
     -> prints Recall@K (correct video AND IoU >= threshold)

Run from inside the moment_detr folder:
    python baseline.py
Options: --split val|train, --limit N (quick test), --text-npy cached text embeddings.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

CLIP_SEC = 2
WINDOW_SECS = (10, 20, 30, 50, 70, 100)  # v2: longer windows so 30-150 s moments can be found


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def encode_text(queries, cache_path):
    """CLIP ViT-B/32 text embeddings (same model family as the released video features)."""
    if cache_path and os.path.exists(cache_path):
        emb = np.load(cache_path)
        if len(emb) == len(queries):
            print(f"Loaded cached text embeddings: {cache_path}")
            return emb
    import torch
    from transformers import CLIPModel, CLIPTokenizer
    name = "openai/clip-vit-base-patch32"
    print(f"Encoding {len(queries)} queries with {name} ...")
    tok = CLIPTokenizer.from_pretrained(name)
    model = CLIPModel.from_pretrained(name).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(queries), 64):
            batch = tok(queries[i:i + 64], padding=True, truncation=True, return_tensors="pt")
            out.append(clip_text_embed(model, batch))
    emb = np.concatenate(out).astype(np.float32)
    if cache_path:
        np.save(cache_path, emb)
    return emb


def clip_text_embed(model, batch):
    """Projected CLIP text embedding; works with transformers 4.x and 5.x."""
    out = model.text_model(input_ids=batch["input_ids"], attention_mask=batch.get("attention_mask"))
    return model.text_projection(out.pooler_output).detach().numpy()


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def load_video(feat_dir, vid, duration):
    arr = np.load(os.path.join(feat_dir, f"{vid}.npz"))["features"].astype(np.float32)
    n = min(len(arr), int(round(duration / CLIP_SEC)))
    return normalize(arr[:n])


def windows_for(n_clips):
    """All (start_clip, end_clip) windows of the configured lengths, 1-clip (2-s) stride."""
    out = []
    for sec in WINDOW_SECS:
        w = sec // CLIP_SEC
        if w > n_clips:
            continue
        out += [(s, s + w) for s in range(0, n_clips - w + 1)]
    return out


def window_vectors(clips, wins):
    """Mean of normalized clip vectors per window; dot with text = mean text-frame cosine."""
    csum = np.vstack([np.zeros((1, clips.shape[1]), np.float32), np.cumsum(clips, axis=0)])
    return np.stack([(csum[e] - csum[s]) / (e - s) for s, e in wins])


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def nms(cands, thr=0.5, keep=10):
    """cands: list of (start_s, end_s, score) sorted by score. Drops near-duplicates."""
    kept = []
    for c in cands:
        if all(iou(c, k) < thr for k in kept):
            kept.append(c)
        if len(kept) == keep:
            break
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--feat-dir", default="features/clip_features")
    ap.add_argument("--out-dir", default="vms_results")
    ap.add_argument("--text-npy", default=None, help="cache for text embeddings")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    data = load_jsonl(f"data/highlight_{args.split}_release.jsonl")
    if args.limit:
        data = data[:args.limit]
    os.makedirs(args.out_dir, exist_ok=True)
    text_cache = args.text_npy or os.path.join(args.out_dir, f"text_{args.split}_{len(data)}.npy")
    T = normalize(encode_text([d["query"] for d in data], text_cache))

    # Load every video once
    t0 = time.time()
    videos, missing = {}, 0
    for d in data:
        if d["vid"] in videos:
            continue
        try:
            clips = load_video(args.feat_dir, d["vid"], d["duration"])
        except FileNotFoundError:
            missing += 1
            continue
        wins = windows_for(len(clips))
        videos[d["vid"]] = (clips, wins, window_vectors(clips, wins))
    print(f"Loaded {len(videos)} videos ({missing} missing feature files) in {time.time() - t0:.0f}s")

    # ---------- Setting 1: localization within the query's own video ----------
    sub_path = os.path.join(args.out_dir, f"baseline_localization_{args.split}.jsonl")
    with open(sub_path, "w") as f:
        for qi, d in enumerate(data):
            if d["vid"] not in videos:
                continue
            clips, wins, W = videos[d["vid"]]
            scores = W @ T[qi]
            order = np.argsort(-scores)
            cands = [(wins[i][0] * CLIP_SEC, wins[i][1] * CLIP_SEC, float(scores[i])) for i in order]
            f.write(json.dumps({
                "qid": d["qid"], "query": d["query"], "vid": d["vid"],
                "pred_relevant_windows": [list(c) for c in nms(cands)],
                "pred_saliency_scores": [float(s) for s in clips @ T[qi]],
            }) + "\n")
    print(f"\n[Localization] wrote {sub_path}")
    print("  Score it with the official script:")
    print(f"  python standalone_eval/eval.py --submission_path {sub_path} "
          f"--gt_path data/highlight_{args.split}_release.jsonl "
          f"--save_path {args.out_dir}/baseline_localization_metrics.json")

    # ---------- Setting 2: corpus search across all videos ----------
    vids = list(videos)
    all_W = np.concatenate([videos[v][2] for v in vids])
    owner = np.concatenate([np.full(len(videos[v][1]), i) for i, v in enumerate(vids)])
    spans = np.concatenate([np.array(videos[v][1]) for v in vids]) * CLIP_SEC
    vid_index = {v: i for i, v in enumerate(vids)}
    ks, thrs = (1, 5, 10), (0.5, 0.7)
    hits = {(k, t): 0 for k in ks for t in thrs}
    vid_hits = {k: 0 for k in ks}
    n_eval = 0
    top_path = os.path.join(args.out_dir, f"baseline_corpus_top10_{args.split}.jsonl")
    with open(top_path, "w") as f:
        for qi, d in enumerate(data):
            if d["vid"] not in videos:
                continue
            n_eval += 1
            scores = all_W @ T[qi]
            top = np.argpartition(-scores, 300)[:300]
            top = top[np.argsort(-scores[top])]
            ranked, seen = [], []
            for i in top:  # NMS within the same video
                c = (int(spans[i][0]), int(spans[i][1]), float(scores[i]))
                if any(o == owner[i] and iou(c, s) >= 0.5 for o, s in seen):
                    continue
                seen.append((owner[i], c))
                ranked.append((vids[owner[i]], c))
                if len(ranked) == 10:
                    break
            gt = d["relevant_windows"]
            for k in ks:
                topk = ranked[:k]
                vid_hits[k] += any(v == d["vid"] for v, _ in topk)
                for t in thrs:
                    hits[(k, t)] += any(v == d["vid"] and max(iou(c, g) for g in gt) >= t for v, c in topk)
            f.write(json.dumps({"qid": d["qid"], "query": d["query"], "gt_vid": d["vid"],
                                "gt_windows": gt,
                                "top10": [{"vid": v, "start": c[0], "end": c[1], "score": round(c[2], 4)}
                                          for v, c in ranked]}) + "\n")
    print(f"\n[Corpus search] {n_eval} queries over {len(vids)} videos ({len(all_W)} windows)")
    for k in ks:
        line = "  ".join(f"R@{k} IoU{t}: {hits[(k, t)] / n_eval:6.1%}" for t in thrs)
        print(f"  {line}   right video in top {k}: {vid_hits[k] / n_eval:6.1%}")
    print(f"  top-10 lists saved to {top_path} (for manual judging)")


if __name__ == "__main__":
    sys.exit(main())
