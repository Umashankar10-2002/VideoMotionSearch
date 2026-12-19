# VideoMotionSearch

Type a sentence describing an action; get ranked, timestamped moments inside a video. Built on
QVHighlights (1,550 validation queries) with its released CLIP features. Project Team 30, CS 6200.

## Setup (once)
Unzip this folder's files into the `moment_detr` repo (they sit next to `data/` and `features/`),
then `source ~/vms-env/bin/activate`. Needs Python 3, numpy, torch, transformers, spacy + `en_core_web_sm`.

## Reproduce everything
    bash run_all.sh

## Pieces
| File | What it does |
| --- | --- |
| baseline.py | CLIP sliding-window retriever; inside one video and across all videos |
| reranker.py | Action-wise reranker (who / does / what); `--refine-tau 0.2` grows windows first |
| refine.py | Boundary refinement, one setting tuned on 1,000 training queries |
| bootstrap.py | Paired bootstrap significance tests, vs Moment-DETR |
| error_analysis.py, watch_failures.py | Sort failures by type; watch-and-label page for 20 samples |
| contrastive_eval.py, mine_contrastive.py, contrastive_pairs.csv | Same object, different action test |
| grading_sheets.py, ndcg.py | Hand-grading pages (annotation and top-10 corpus) and nDCG@10 |
| demo.py | One sentence in, top moments and YouTube links out |

## Demo
    python demo.py --qid 4837 --open

## Hand-graded parts
    python watch_failures.py; open vms_results/watch_failures.html
    open vms_results/annotate_15.html          # and annotate_15_b.html
    python grading_sheets.py corpus; open vms_results/judge_corpus_15.html
    python ndcg.py --corpus <judge csv> --annotated <annotate csv>
