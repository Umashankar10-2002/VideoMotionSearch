#!/usr/bin/env bash
# VideoMotionSearch: reproduce every number in the talk and report, in order.
# Run from inside ~/moment_detr with the environment active:
#     source ~/vms-env/bin/activate
#     bash run_all.sh            # about 30-40 minutes on a laptop
# Each step prints its result and writes its files to vms_results/.
set -e
EVAL="PYTHONPATH=. python standalone_eval/eval.py --gt_path data/highlight_val_release.jsonl"
MDETR=run_on_video/moment_detr_ckpt/inference_hl_val_test_code_preds.jsonl
R=vms_results

echo "== 1. CLIP baseline: inside one video, and across all videos =="
python baseline.py
eval "$EVAL --submission_path $R/baseline_localization_val.jsonl --save_path $R/baseline_localization_metrics.json"

echo "== 2. Action-wise reranker (tuned on 1,000 training queries) =="
python reranker.py
eval "$EVAL --submission_path $R/reranker_localization_val.jsonl --save_path $R/reranker_localization_metrics.json"

echo "== 3. Significance tests: reranker vs baseline vs Moment-DETR =="
python bootstrap.py --moment-detr $MDETR

echo "== 4. Where it fails: automatic error analysis + 20 sampled failures =="
python error_analysis.py

echo "== 5. Boundary refinement, on the reranker and on the baseline =="
python refine.py
eval "$EVAL --submission_path $R/reranker_refined_val.jsonl --save_path $R/reranker_refined_val_metrics.json"
python refine.py --sub $R/baseline_localization_val.jsonl --out $R/baseline_refined_val.jsonl
eval "$EVAL --submission_path $R/baseline_refined_val.jsonl --save_path $R/baseline_refined_val_metrics.json"
python bootstrap.py --baseline $R/baseline_refined_val.jsonl --reranker $R/reranker_refined_val.jsonl --moment-detr $MDETR --out $R/bootstrap_refined.json

echo "== 6. Refine first, then rerank =="
python reranker.py --refine-tau 0.2 --tag _refined --localization-only
eval "$EVAL --submission_path $R/reranker_localization_val_refined.jsonl --save_path $R/reranker_localization_metrics_refined.json"
python bootstrap.py --baseline $R/baseline_refined_val.jsonl --reranker $R/reranker_localization_val_refined.jsonl --moment-detr $MDETR --out $R/bootstrap_refined2.json

echo "== 7. Contrastive test (21 hand-checked pairs) =="
python contrastive_eval.py --pairs contrastive_pairs.csv

echo "Done. Hand-graded parts are separate: see README.md (watch_failures, annotate pages, judge_corpus)."
