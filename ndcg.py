"""VideoMotionSearch: nDCG@10 and grade-disagreement report from the graded CSVs.

  python ndcg.py --corpus vms_results/judge_corpus_15_graded.csv
  python ndcg.py --corpus vms_results/judge_corpus_15_graded.csv --annotated vms_results/annotate_15_graded.csv

Corpus file: for each query the baseline's top-10 results across all videos, graded 0/1/2 by you.
nDCG@10 = DCG of the baseline's order divided by DCG of the best order of the same judged results
(gain = grade, discount = 1 / log2(rank + 1)). Queries whose results are all graded 0 have no ideal order,
so they are listed separately and counted as 0 (the strict reading) and left out (the generous one).
Annotated file: counts how often your grade differs from the dataset-derived suggestion.
"""
import argparse
import collections
import csv
import math


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="")
    ap.add_argument("--annotated", default="")
    args = ap.parse_args()
    if args.corpus:
        by_q = collections.OrderedDict()
        for r in csv.DictReader(open(args.corpus)):
            if r["grade"] in ("0", "1", "2"):
                rank = int(r["candidate"].split()[-1])
                by_q.setdefault((r["set"], r["query"]), []).append((rank, int(r["grade"])))
        strict, generous, allzero = [], [], []
        for (sid, q), items in by_q.items():
            gains = [g for _, g in sorted(items)]
            ideal = dcg(sorted(gains, reverse=True))
            if ideal == 0:
                allzero.append((sid, q))
                strict.append(0.0)
                continue
            v = dcg(gains) / ideal
            strict.append(v)
            generous.append(v)
            print(f"  {sid}: nDCG@10 = {v:.3f}  ({len(gains)} graded)  {q[:60]}")
        print(f"\nCorpus search, {len(by_q)} queries graded")
        if generous:
            print(f"  nDCG@10, queries with at least one relevant result: {sum(generous) / len(generous):.3f}  (n={len(generous)})")
        if strict:
            print(f"  nDCG@10, all queries (all-zero queries count 0): {sum(strict) / len(strict):.3f}  (n={len(strict)})")
        for sid, q in allzero:
            print(f"  no relevant result in the top 10: {sid} {q[:60]}")
        top1 = [sorted(v)[0][1] for v in by_q.values() if v]
        print(f"  grade of the rank-1 result: 2 in {sum(g == 2 for g in top1)}, 1 in {sum(g == 1 for g in top1)}, 0 in {sum(g == 0 for g in top1)}")
    if args.annotated:
        rows = [r for r in csv.DictReader(open(args.annotated)) if r["grade"] in ("0", "1", "2")]
        tot = dis = 0
        kinds = collections.Counter()
        print("\nAnnotated queries: where your grade differs from the suggestion")
        for r in rows:
            if r["suggested"] == "":
                continue
            tot += 1
            if r["grade"] != r["suggested"]:
                dis += 1
                kinds[r["candidate"]] += 1
                print(f"  {r['set']} {r['candidate']}: suggested {r['suggested']}, you graded {r['grade']}  {r['note'][:50]}")
        if tot:
            print(f"  {dis} of {tot} pre-filled grades changed ({100 * dis / tot:.0f}%)  by type: {dict(kinds)}")
        dist = collections.Counter(r["grade"] for r in rows if r["candidate"] == "Other video")
        print(f"  grades you gave the cross-video distractors: {dict(sorted(dist.items()))}")


if __name__ == "__main__":
    main()
