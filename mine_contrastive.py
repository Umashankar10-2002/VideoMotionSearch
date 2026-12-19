"""VideoMotionSearch: mine contrastive query pairs (grade contract, A list).

Finds pairs of validation queries from DIFFERENT videos that share the same object but describe a
different action, like "man cuts a watermelon" / "woman eats a watermelon". A system that matches
actions, not just nouns, should rank each query's own segment above the other query's segment.

Writes a CSV of candidate pairs. Read the two sentences of each pair (no video needed) and put
y or n in the 'keep' column: keep a pair only if the object is the same and the action really
differs. contrastive_eval.py uses the pairs marked y.

    python mine_contrastive.py --data data/highlight_val_release.jsonl --out vms_results/contrastive_pairs.csv
"""
import argparse
import collections
import csv
import json
import random
import sys

LIGHT = {"be", "have", "do", "show", "get", "go", "look", "use", "take", "make", "see", "appear", "seem", "stand", "sit"}
ABSTRACT = {"talk", "video", "view", "thing", "something", "one", "time", "way", "area", "place", "scene", "footage", "shot",
            "camera", "people", "person", "man", "woman", "girl", "boy", "group", "side", "front", "back", "top",
            "background", "kind", "lot", "part", "set", "while", "day", "life", "home", "house", "room"}


def parse(nlp, text):
    doc = nlp(text)
    root = next((t for t in doc if t.dep_ == "ROOT" and t.pos_ == "VERB"), None)
    if root is None:
        return None
    obj = next((c for c in root.children if c.dep_ in ("dobj", "obj") and c.pos_ in ("NOUN", "PROPN")), None)
    if obj is None:
        return None
    return root.lemma_.lower(), obj.lemma_.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/highlight_val_release.jsonl")
    ap.add_argument("--out", default="vms_results/contrastive_pairs.csv")
    ap.add_argument("--n", type=int, default=30, help="candidate pairs to write; keep the best 20 by reading them")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import spacy
    nlp = spacy.load("en_core_web_sm")
    data = [json.loads(l) for l in open(args.data) if l.strip()]
    by_obj = collections.defaultdict(list)
    for d, doc in zip(data, nlp.pipe([d["query"] for d in data], batch_size=64)):
        root = next((t for t in doc if t.dep_ == "ROOT" and t.pos_ == "VERB"), None)
        obj = next((c for c in root.children if c.dep_ in ("dobj", "obj") and c.pos_ in ("NOUN", "PROPN")), None) if root is not None else None
        if root is None or obj is None:
            continue
        verb, o = root.lemma_.lower(), obj.lemma_.lower()
        if verb in LIGHT or o in ABSTRACT or len(o) < 3:
            continue
        win = max(d["relevant_windows"], key=lambda w: w[1] - w[0])
        if win[1] - win[0] < 6:
            continue
        by_obj[o].append({"qid": d["qid"], "query": d["query"], "vid": d["vid"], "verb": verb, "win": win})

    rng = random.Random(args.seed)
    pairs = []
    for o, items in by_obj.items():
        rng.shuffle(items)
        for i, a in enumerate(items):
            for b in items[i + 1:]:
                if a["verb"] != b["verb"] and a["vid"] != b["vid"]:
                    pairs.append((o, a, b))
                    break
            else:
                continue
            break  # one pair per object, so the set covers many different objects
    rng.shuffle(pairs)
    pairs = pairs[:args.n]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "object", "qid_a", "query_a", "video_a", "window_a", "qid_b", "query_b", "video_b", "window_b", "keep (y/n)"])
        for i, (o, a, b) in enumerate(pairs, 1):
            w.writerow([i, o, a["qid"], a["query"], a["vid"], f"{a['win'][0]}-{a['win'][1]}",
                        b["qid"], b["query"], b["vid"], f"{b['win'][0]}-{b['win'][1]}", ""])
    print(f"Wrote {len(pairs)} candidate pairs to {args.out}")
    for i, (o, a, b) in enumerate(pairs[:6], 1):
        print(f"  {i}. [{o}]  A: {a['query']}   |   B: {b['query']}")


if __name__ == "__main__":
    sys.exit(main())
