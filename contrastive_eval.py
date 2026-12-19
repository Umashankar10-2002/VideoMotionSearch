"""VideoMotionSearch: contrastive test (grade contract, A list).

Each pair is two queries about the same object but a different action, from two different videos,
e.g. "woman loads clothes into a suitcase" / "woman folds clothes while talking". For each query we
score its own correct segment and the other query's segment. A query is right when its own segment
wins; a pair is right only when BOTH queries are right. Chance for a pair is 25%.

Systems: baseline (whole-query CLIP score) and baseline + action parts (who/does/what, the tuned
reranker weights, peak-frame scoring). No video is watched: the segments are the annotated
relevant windows, scored from the released CLIP features.

    python contrastive_eval.py --pairs contrastive_pairs.csv
"""
import argparse
import csv
import json
import os

import numpy as np

from baseline import CLIP_SEC, load_jsonl, load_video, normalize
from reranker import PARTS, TextEncoder, parse_query, part_texts, peak_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="contrastive_pairs.csv")
    ap.add_argument("--data", default="data/highlight_val_release.jsonl")
    ap.add_argument("--feat-dir", default="features/clip_features")
    ap.add_argument("--out-dir", default="vms_results")
    ap.add_argument("--weights", default="1.0,0.5,0.5", help="who,does,what (tuned reranker values)")
    args = ap.parse_args()
    w = dict(zip(PARTS, [float(x) for x in args.weights.split(",")]))

    import spacy
    nlp = spacy.load("en_core_web_sm")
    enc = TextEncoder(os.path.join(args.out_dir, "text_cache.npy"))
    data = {d["qid"]: d for d in load_jsonl(args.data)}
    rows = [r for r in csv.DictReader(open(args.pairs)) if r["keep (y/n)"].strip().lower() == "y"]
    print(f"{len(rows)} pairs marked y")

    def seg(qid):
        d = data[int(qid)] if int(qid) in data else data[qid]
        win = max(d["relevant_windows"], key=lambda x: x[1] - x[0])
        return d, load_video(args.feat_dir, d["vid"], d["duration"]), win

    results = []
    for r in rows:
        qa, qb = seg(r["qid_a"]), seg(r["qid_b"])
        texts = {}
        for key, (d, _, _) in (("a", qa), ("b", qb)):
            tx = part_texts(parse_query(nlp, d["query"]))
            texts[key] = tx
        allt = [qa[0]["query"], qb[0]["query"]] + [t for k in texts.values() for t in k.values() if t]
        emb = enc.encode(allt)
        out = {"pair": r["pair"], "object": r["object"], "a": qa[0]["query"], "b": qb[0]["query"]}
        for name, (own, other, key) in {"a": (qa, qb, "a"), "b": (qb, qa, "b")}.items():
            q = emb[own[0]["query"]]
            sc = {}
            for label, seg_ in (("own", own), ("other", other)):
                _, clips, win = seg_
                s, e = int(win[0] // CLIP_SEC), int(win[1] // CLIP_SEC)
                base = float((clips[s:e] @ q).mean())
                parts = sum(w[k] * peak_score(clips, win, emb[texts[key][k]]) for k in PARTS if texts[key][k])
                sc[label] = (base, base + parts)
            out[name + "_base"] = sc["own"][0] > sc["other"][0]
            out[name + "_parts"] = sc["own"][1] > sc["other"][1]
        results.append(out)

    n = len(results)
    qn = 2 * n
    for system, suf in (("baseline", "_base"), ("baseline + action parts", "_parts")):
        qs = sum(r["a" + suf] + r["b" + suf] for r in results)
        ps = sum(r["a" + suf] and r["b" + suf] for r in results)
        print(f"{system:26s} per query {qs}/{qn} = {100 * qs / qn:.0f}%   per pair (both right) {ps}/{n} = {100 * ps / n:.0f}%   (chance: 50% / 25%)")
    json.dump(results, open(os.path.join(args.out_dir, "contrastive_report.json"), "w"), indent=1)
    print("\nPairs the action parts fixed or broke:")
    for r in results:
        if (r["a_base"] and r["b_base"]) != (r["a_parts"] and r["b_parts"]):
            tag = "fixed " if (r["a_parts"] and r["b_parts"]) else "broke "
            print(f"  {tag}[{r['object']}] {r['a'][:50]} | {r['b'][:50]}")


if __name__ == "__main__":
    main()
