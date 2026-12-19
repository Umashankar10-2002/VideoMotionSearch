"""VideoMotionSearch: action-wise reranker (grade contract, A- milestones).

Splits each query into WHO (actor), DOES (action) and WHAT (object) with spaCy,
scores the baseline's top-20 candidate windows against each part separately with
CLIP, and adds those scores to the baseline score:

    final = z(baseline) + w_who * z(who) + w_does * z(does) + w_what * z(what)

v2: each part is turned into a CLIP-style phrase ("a photo of a woman", "a person holds up a
green bottle"), scored two ways (mean over the window, or mean of the best 30% of frames, which
suits brief actions), and the weights are tuned on a soft objective (R@1 + MRR over the top 20).

The weights are tuned on held-out TRAIN queries (never on the validation queries
we report), then applied to validation. It also runs the ablation: the full
reranker with each part removed in turn.

Run from inside the moment_detr folder, next to baseline.py:
    python reranker.py                 # tune on 500 train queries, test on val
    python reranker.py --tune-n 200    # faster tuning
"""
import argparse
import itertools
import json
import os
import subprocess
import sys

import numpy as np

from baseline import (CLIP_SEC, clip_text_embed, iou, load_jsonl, load_video, nms, normalize,
                      window_vectors, windows_for)

TOP_K = 20
PARTS = ("who", "does", "what")


# ---------------------------------------------------------------- query parsing
def parse_query(nlp, text):
    """Return {'who': str|None, 'does': str|None, 'what': str|None}."""
    doc = nlp(text)
    root = next((t for t in doc if t.dep_ == "ROOT"), None)
    verb = root if root is not None and root.pos_ in ("VERB", "AUX") else None
    if verb is None or verb.lemma_ == "be":
        verb = next((t for t in doc if t.pos_ == "VERB"), verb)

    def phrase(tok):
        return " ".join(t.text for t in tok.subtree) if tok is not None else None

    who = what = None
    if verb is not None:
        subj = next((c for c in verb.children if c.dep_ in ("nsubj", "nsubjpass")), None)
        who = phrase(subj)
        obj = next((c for c in verb.children if c.dep_ in ("dobj", "obj")), None)
        if obj is None:  # "walks up to the stream" -> object of a preposition
            prep = next((c for c in verb.children if c.dep_ == "prep"), None)
            if prep is not None:
                obj = next((c for c in prep.children if c.dep_ == "pobj"), None)
        what = phrase(obj)
        particles = [c.text for c in verb.children if c.dep_ == "prt"]
        does = " ".join([verb.text] + particles)
    else:
        does = None
    if who is None:  # no verb or no subject: first noun phrase is the actor
        chunks = list(doc.noun_chunks)
        who = chunks[0].text if chunks else None
    return {"who": who, "does": does, "what": what}



PEAK_FRAC = 0.3

MAX_GROW = 15  # clips (30 s) a refined window may extend past its original edges


def smooth(x, k=3):
    pad = np.pad(x, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def refine_window(curve, window_s, tau):
    """Grow a window from its best clip while the smoothed similarity curve stays above
    baseline_level + tau * (peak - baseline_level). Same rule as refine.py."""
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



def part_texts(p):
    """CLIP phrases for the three parts. 'does' carries the verb together with its object."""
    does = None
    if p["does"]:
        does = "a person " + p["does"] + (" " + p["what"] if p["what"] else "")
    return {"who": f"a photo of {p['who']}" if p["who"] else None,
            "does": does,
            "what": f"a photo of {p['what']}" if p["what"] else None}


def peak_score(clips, span, vec):
    """Mean similarity of the best PEAK_FRAC of the frames inside span=(start_s, end_s)."""
    s, e = int(span[0] // CLIP_SEC), int(span[1] // CLIP_SEC)
    sims = np.sort(clips[s:e] @ vec)
    return float(sims[-max(1, int(np.ceil(PEAK_FRAC * len(sims)))):].mean())


# ---------------------------------------------------------------- CLIP text
class TextEncoder:
    def __init__(self, cache_path):
        self.cache_path, self.cache = cache_path, {}
        if os.path.exists(cache_path):
            data = np.load(cache_path, allow_pickle=True).item()
            self.cache = {k: np.asarray(v, np.float32) for k, v in data.items()}
        self.model = None

    def encode(self, texts):
        todo = sorted({t for t in texts if t and t not in self.cache})
        if todo:
            import torch
            from transformers import CLIPModel, CLIPTokenizer
            if self.model is None:
                name = "openai/clip-vit-base-patch32"
                self.tok = CLIPTokenizer.from_pretrained(name)
                self.model = CLIPModel.from_pretrained(name).eval()
            with torch.no_grad():
                for i in range(0, len(todo), 64):
                    b = self.tok(todo[i:i + 64], padding=True, truncation=True, return_tensors="pt")
                    out = normalize(clip_text_embed(self.model, b).astype(np.float32))
                    self.cache.update(zip(todo[i:i + 64], out))
            np.save(self.cache_path, self.cache, allow_pickle=True)
        return {t: self.cache[t] for t in texts if t}


# ---------------------------------------------------------------- candidates
def build_items(data, feat_dir, enc, nlp, corpus, refine_tau=0.0):
    """For every query: top-20 baseline candidates + their per-part scores."""
    parses = [parse_query(nlp, d["query"]) for d in data]
    texts = [part_texts(p) for p in parses]
    all_texts = [d["query"] for d in data] + [t[k] for t in texts for k in PARTS]
    emb = enc.encode(all_texts)

    videos = {}
    for d in data:
        if d["vid"] not in videos:
            try:
                clips = load_video(feat_dir, d["vid"], d["duration"])
            except FileNotFoundError:
                continue
            wins = windows_for(len(clips))
            videos[d["vid"]] = (wins, window_vectors(clips, wins), clips)
    vids = list(videos)
    if corpus:
        all_W = np.concatenate([videos[v][1] for v in vids])
        owner = np.concatenate([np.full(len(videos[v][0]), i) for i, v in enumerate(vids)])
        spans = np.concatenate([np.array(videos[v][0]) for v in vids]) * CLIP_SEC

    items = []
    for d, p, tx in zip(data, parses, texts):
        if d["vid"] not in videos:
            continue
        q = emb[d["query"]]
        if corpus:
            s = all_W @ q
            top = np.argpartition(-s, 400)[:400]
            top = top[np.argsort(-s[top])]
            cands, seen = [], []
            for i in top:
                c = (int(spans[i][0]), int(spans[i][1]))
                if any(o == owner[i] and iou(c, x) >= 0.5 for o, x in seen):
                    continue
                seen.append((owner[i], c))
                cands.append((vids[owner[i]], c, i))
                if len(cands) == TOP_K:
                    break
            W = all_W[[c[2] for c in cands]]
            cand_info = [(v, c) for v, c, _ in cands]
        else:
            wins, Wv, _ = videos[d["vid"]]
            s = Wv @ q
            order = np.argsort(-s)
            keep = []
            for i in order:  # NMS so the 20 candidates are not near-duplicates
                c = (wins[i][0] * CLIP_SEC, wins[i][1] * CLIP_SEC)
                if all(iou(c, (wins[j][0] * CLIP_SEC, wins[j][1] * CLIP_SEC)) < 0.7 for j in keep):
                    keep.append(i)
                if len(keep) == TOP_K:
                    break
            base = Wv[keep] @ q  # the baseline's own score for the original window
            W = Wv[keep]
            cand_info = [(d["vid"], (wins[i][0] * CLIP_SEC, wins[i][1] * CLIP_SEC)) for i in keep]
            if refine_tau:  # grow every candidate first, merge duplicates, then score the parts on the grown windows
                clips = videos[d["vid"]][2]
                curve = smooth(clips @ q)
                grown, kept_idx = [], []
                for j, (v, c) in enumerate(cand_info):
                    r = refine_window(curve, c, refine_tau)
                    if all(iou(r, g) < 0.7 for g in grown):
                        grown.append(r)
                        kept_idx.append(j)
                cand_info = [(d["vid"], g) for g in grown]
                base = base[kept_idx]
                W = window_vectors(clips, [(int(g[0] // CLIP_SEC), int(g[1] // CLIP_SEC)) for g in grown])
        if corpus:
            base = W @ q
        item = {"d": d, "parse": p, "texts": tx, "cands": cand_info, "zbase": z(base)}
        for k in PARTS:
            if tx[k]:
                e = emb[tx[k]]
                item["z_" + k] = z(W @ e)
                item["z_" + k + "_pk"] = z(np.array([peak_score(videos[v][2], c, e) for v, c in cand_info]))
            else:
                item["z_" + k] = item["z_" + k + "_pk"] = np.zeros(len(W), np.float32)
        items.append(item)
    return items


def z(x):
    return (x - x.mean()) / (x.std() + 1e-6)


def rerank(item, w):
    suf = "_pk" if w.get("mode") == "peak" else ""
    s = item["zbase"] + sum(w[k] * item["z_" + k + suf] for k in PARTS)
    return np.argsort(-s), s


def is_hit(it, j, corpus, thr=0.5):
    v, c = it["cands"][j]
    return (not corpus or v == it["d"]["vid"]) and max(iou(c, g) for g in it["d"]["relevant_windows"]) >= thr


def recall(items, w, k=1, thr=0.5, corpus=False):
    hit = 0
    for it in items:
        order, _ = rerank(it, w)
        hit += any(is_hit(it, j, corpus, thr) for j in order[:k])
    return hit / max(len(items), 1)


def objective(items, w, corpus):
    """R@1 + MRR over the top-20 at IoU 0.5: smoother than R@1 + R@5, so less noisy to tune."""
    r1 = mrr = 0.0
    for it in items:
        order, _ = rerank(it, w)
        for rank, j in enumerate(order, 1):
            if is_hit(it, j, corpus):
                r1 += rank == 1
                mrr += 1.0 / rank
                break
    return (r1 + mrr) / max(len(items), 1)


def tune(items, corpus):
    grid = (0.0, 0.25, 0.5, 1.0, -0.25)  # zero first so ties keep the simplest setting
    best = None
    for mode in ("mean", "peak"):
        for ws in itertools.product(grid, repeat=3):
            w = {**dict(zip(PARTS, ws)), "mode": mode}
            sc = objective(items, w, corpus)
            if best is None or sc > best[0] + 1e-9:
                best = (sc, w)
    return best[1]


def write_submission(items, w, path):
    with open(path, "w") as f:
        for it in items:
            order, s = rerank(it, w)
            cands = [(it["cands"][j][1][0], it["cands"][j][1][1], float(s[j])) for j in order]
            f.write(json.dumps({"qid": it["d"]["qid"], "query": it["d"]["query"], "vid": it["d"]["vid"],
                                "pred_relevant_windows": [list(c) for c in nms(cands)]}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="features/clip_features")
    ap.add_argument("--out-dir", default="vms_results")
    ap.add_argument("--tune-n", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--refine-tau", type=float, default=0.0,
                    help="grow every candidate window first (tau from refine.py, e.g. 0.2); localization only")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. _refined")
    ap.add_argument("--localization-only", action="store_true", help="skip the corpus-search half")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    import spacy
    nlp = spacy.load("en_core_web_sm")
    enc = TextEncoder(os.path.join(args.out_dir, "text_cache.npy"))
    val = load_jsonl("data/highlight_val_release.jsonl")
    train = load_jsonl("data/highlight_train_release.jsonl")
    rng = np.random.default_rng(0)
    tune_set = [train[i] for i in rng.choice(len(train), min(args.tune_n, len(train)), replace=False)]
    if args.limit:
        val = val[:args.limit]

    print("Example parses:")
    for d in val[:5]:
        print(f"  {d['query']!r} -> {part_texts(parse_query(nlp, d['query']))}")

    off = {**dict.fromkeys(PARTS, 0.0), "mode": "mean"}
    report = {}
    for setting, corpus in (("localization", False),) + (() if args.localization_only or args.refine_tau else (("corpus", True),)):
        print(f"\n=== {setting} ===")
        tune_items = build_items(tune_set, args.feat_dir, enc, nlp, corpus, args.refine_tau)
        w = tune(tune_items, corpus)
        print(f"Weights tuned on {len(tune_items)} train queries: {w}")
        items = build_items(val, args.feat_dir, enc, nlp, corpus, args.refine_tau)
        rows = [("baseline (top-20 as ranked)", off), ("+ reranker (who+does+what)", w)]
        rows += [(f"  without {k}", {**w, k: 0.0}) for k in PARTS]
        rows += [("  mean-pooling, same weights", {**w, "mode": "mean"}), ("  peak-pooling, same weights", {**w, "mode": "peak"})]
        print(f"{'system':32s} {'R@1 0.5':>8s} {'R@1 0.7':>8s} {'R@5 0.5':>8s} {'R@5 0.7':>8s}")
        report[setting] = {"weights": w, "n": len(items)}
        for name, ww in rows:
            m = [recall(items, ww, k, t, corpus) for k, t in ((1, .5), (1, .7), (5, .5), (5, .7))]
            report[setting][name.strip()] = m
            print(f"{name:32s} " + " ".join(f"{x:8.1%}" for x in m))
        if not corpus:
            sub = os.path.join(args.out_dir, f"reranker_localization_val{args.tag}.jsonl")
            write_submission(items, w, sub)
            print(f"\nOfficial scoring (mAP etc.):\n  python standalone_eval/eval.py --submission_path {sub} "
                  f"--gt_path data/highlight_val_release.jsonl --save_path {args.out_dir}/reranker_localization_metrics{args.tag}.json")
        # a few queries where the reranker changed the top result
        shown = 0
        for it in items:
            o_base, _ = rerank(it, off)
            o_new, _ = rerank(it, w)
            if o_base[0] != o_new[0] and shown < 3:
                gt = it["d"]["relevant_windows"]
                if is_hit(it, o_new[0], corpus) and not is_hit(it, o_base[0], corpus):
                    shown += 1
                    print(f"\n  fixed: {it['d']['query']!r}  parts={it['texts']}")
                    print(f"    baseline top: {it['cands'][o_base[0]]}   reranked top: {it['cands'][o_new[0]]}   truth: {it['d']['vid']} {gt}")
    with open(os.path.join(args.out_dir, f"reranker_report{args.tag}.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nSaved {args.out_dir}/reranker_report{args.tag}.json")


if __name__ == "__main__":
    sys.exit(main())
