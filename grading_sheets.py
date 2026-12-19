"""VideoMotionSearch: watch-and-grade pages for the grade contract (B and B+ milestones).

  python grading_sheets.py annotate   # 15 NEW annotated queries, 4 candidates each, like the first 10
  python grading_sheets.py corpus     # top-10 corpus results of 15 queries, 0/1/2 per result

Each writes a self-contained HTML page. Every row has a button that opens the YouTube video at the
right second, a 0/1/2 grade menu, and a note box. Progress is kept in the browser; "Download CSV"
saves the grades. Grades (same scale as the contract):
  2 = the described action happens, right people and context, and the segment overlaps the true event
  1 = right action but off in time, only partly shown, or one detail wrong
  0 = the action does not happen (even if scene or objects look similar)
Pick "Video unavailable" when a video no longer plays; those rows are skipped by ndcg.py.
"""
import argparse
import csv
import json
import os
import random
import re
import sys

USED_QIDS = {4837, 8056, 9774, 7990, 7940, 5257, 589, 7044, 6992, 7308}  # the first ten, already in the contract


def iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def yt_split(vid):
    yt, start, _ = vid.rsplit("_", 2)
    return yt, float(start)


def pick_annotation_queries(data, n, seed):
    import spacy
    nlp = spacy.load("en_core_web_sm")
    rng = random.Random(seed)
    cand = []
    for d in data:
        if d["qid"] in USED_QIDS or len(d["relevant_windows"]) != 1:
            continue
        s, e = d["relevant_windows"][0]
        L = e - s
        if not 10 <= L <= 40:
            continue
        cand.append(d)
    rng.shuffle(cand)
    STOP = {"video", "person", "man", "woman", "girl", "boy", "camera", "front", "side", "time", "way", "be", "have",
            "do", "show", "look", "view", "someone", "people", "group", "area", "while", "thing", "lot", "other", "group"}
    by_word = {}
    docs = list(nlp.pipe([d["query"] for d in data], batch_size=64))
    for d, doc in zip(data, docs):
        words = {t.lemma_.lower() for t in doc if t.pos_ in ("NOUN", "VERB", "ADJ") and t.lemma_.lower() not in STOP and len(t.lemma_) > 2}
        d["_words"] = words
        d["_hasverb"] = any(t.pos_ == "VERB" and t.lemma_.lower() not in STOP for t in doc)
        for w in words:
            by_word.setdefault(w, []).append(d)
    out, used_vids = [], set()
    for d in cand:
        if d["vid"] in used_vids or not d["_hasverb"] or len(d["query"].split()) < 5:
            continue
        counts = {}
        for w in d["_words"]:
            for o in by_word.get(w, []):
                if o["vid"] != d["vid"] and o["qid"] not in USED_QIDS and len(o["relevant_windows"]) >= 1:
                    ow_ = max(o["relevant_windows"], key=lambda x: x[1] - x[0])
                    if ow_[1] - ow_[0] <= 40:
                        counts[o["qid"]] = counts.get(o["qid"], (0, o))[0] + 1, o
        best = sorted(counts.values(), key=lambda x: -x[0])
        best = [o for c, o in best if c >= 2][:3]
        if not best:
            continue
        o = rng.choice(best)
        ow = max(o["relevant_windows"], key=lambda w: w[1] - w[0])
        s, e = d["relevant_windows"][0]
        L = e - s
        dur = d["duration"]
        # shifted window: same length, slid so IoU with the truth is about 0.25
        shift = round(0.45 * L / 2) * 2
        sh = (s + shift, e + shift) if e + shift <= dur else (s - shift, e - shift)
        if sh[0] < 0 or sh[1] > dur or not 0.1 <= iou(sh, (s, e)) < 0.5:
            continue
        # same-video negative: same length, outside every relevant window
        neg = None
        for st in range(0, int(dur - L) + 1, 2):
            c = (st, st + L)
            if all(iou(c, tuple(w)) == 0 and (c[1] <= w[0] or c[0] >= w[1]) for w in d["relevant_windows"]):
                neg = c
                break
        if neg is None:
            continue
        sal = d["saliency_scores"]
        ids = d["relevant_clip_ids"]
        mean_sal = sum(sum(x) / 3 for x in sal) / len(sal) if sal else 0
        out.append({"d": d, "gt": (s, e), "sal": mean_sal, "shift": sh, "neg": neg, "other": o, "ow": tuple(ow)})
        used_vids.add(d["vid"])
        if len(out) == n:
            break
    return out


def annotation_sections(picked):
    secs = []
    for i, p in enumerate(picked, 1):
        d, o = p["d"], p["other"]
        yt, base = yt_split(d["vid"])
        oyt, obase = yt_split(o["vid"])
        gt_sug = 2 if p["sal"] >= 3 else 1
        sh_iou = iou(p["shift"], p["gt"])
        items = [
            {"kind": "Ground truth", "yt": yt, "t": base + p["gt"][0], "seg": p["gt"], "video": d["vid"], "suggest": gt_sug,
             "reason": f"Ground-truth window, mean saliency {p['sal']:.1f}/4 (contract rule: 2 if at least 3, else 1)"},
            {"kind": "Shifted window", "yt": yt, "t": base + p["shift"][0], "seg": p["shift"], "video": d["vid"], "suggest": 1,
             "reason": f"IoU {sh_iou:.2f} with the ground truth; action only partly inside"},
            {"kind": "Same video, outside window", "yt": yt, "t": base + p["neg"][0], "seg": p["neg"], "video": d["vid"], "suggest": 0,
             "reason": "Same scene and people, action not annotated here"},
            {"kind": "Other video", "yt": oyt, "t": obase + p["ow"][0], "seg": p["ow"], "video": o["vid"], "suggest": "",
             "reason": f"Relevant window of another query: “{o['query']}”. You decide: 0, 1 or 2"},
        ]
        secs.append({"id": f"A{i}", "title": d["query"], "sub": f"QVHighlights qid {d['qid']}; video {d['vid']}", "items": items,
                     "narr": True})
    return secs


def corpus_sections(top_path, n, seed):
    rows = load_jsonl(top_path)
    rng = random.Random(seed)
    rng.shuffle(rows)
    secs = []
    for i, r in enumerate(rows[:n], 1):
        items = []
        for rank, c in enumerate(r["top10"], 1):
            yt, base = yt_split(c["vid"])
            same = c["vid"] == r["gt_vid"]
            hit = same and any(iou((c["start"], c["end"]), tuple(g)) >= 0.5 for g in r["gt_windows"])
            items.append({"kind": f"Rank {rank}", "yt": yt, "t": base + c["start"], "seg": (c["start"], c["end"]),
                          "video": c["vid"], "suggest": "",
                          "reason": ("the query's own video" + ("; overlaps the labeled window" if hit else "")) if same else "a different video"})
        secs.append({"id": f"C{i}", "title": r["query"], "sub": f"qid {r['qid']}; own video {r['gt_vid']}", "items": items, "narr": False})
    return secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["annotate", "corpus"])
    ap.add_argument("--data", default="data/highlight_val_release.jsonl")
    ap.add_argument("--top10", default="vms_results/baseline_corpus_top10_val.jsonl")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="")
    ap.add_argument("--batch", type=int, default=1, help="2 = a second set of 15, different from batch 1 (for the 40-query target)")
    args = ap.parse_args()
    if args.mode == "annotate":
        data = load_jsonl(args.data)
        if args.batch == 2:  # same picker, with batch 1's queries and videos excluded
            first = pick_annotation_queries(data, args.n, args.seed)
            USED_QIDS.update(p["d"]["qid"] for p in first)
            skip_vids = {p["d"]["vid"] for p in first}
            data = [d for d in data if d["vid"] not in skip_vids]
        secs = annotation_sections(pick_annotation_queries(data, args.n, args.seed + (args.batch - 1)))
        for sec in secs:
            sec["id"] = sec["id"].replace("A", "B" if args.batch == 2 else "A")
        tag = "_b" if args.batch == 2 else ""
        title, out = ("Annotate 15 more queries (set B)" if args.batch == 2 else "Annotate 15 new queries"), args.out or f"vms_results/annotate_15{tag}.html"
    else:
        secs = corpus_sections(args.top10, args.n, args.seed)
        title, out = "Judge the top 10 across all videos", args.out or "vms_results/judge_corpus_15.html"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    page = PAGE.replace("__DATA__", json.dumps(secs)).replace("__TITLE__", title).replace("__MODE__", args.mode)
    open(out, "w").write(page)
    print(f"Wrote {out}: {len(secs)} queries, {sum(len(s['items']) for s in secs)} segments to grade. Open it with:  open {out}")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
body{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:1000px;margin:32px auto;padding:0 20px;color:#14302f;background:#f5f9f8}
h1{font-size:26px;margin:0 0 4px}.sub{color:#4c6664;margin:0 0 16px}
.how{background:#fff;border:1px solid #c9dad7;border-radius:10px;padding:14px 18px;margin-bottom:18px;line-height:1.5}
.card{background:#fff;border:1px solid #c9dad7;border-left:6px solid #0b7a6b;border-radius:10px;padding:16px 20px;margin-bottom:18px}
.q{font-size:19px;font-weight:600;margin:2px 0 4px}.meta{font-size:13px;color:#4c6664;margin-bottom:10px}
.row{display:grid;grid-template-columns:190px 230px 150px 1fr;gap:10px;align-items:center;padding:7px 0;border-top:1px solid #e3eeec}
.row .k{font-weight:600;font-size:14px}.row .why{font-size:12px;color:#4c6664;grid-column:1 / -1;margin-top:-4px}
a.w{display:inline-block;padding:7px 12px;border-radius:8px;text-decoration:none;font-weight:600;font-size:13px;background:#ddf3ee;color:#0b7a6b;border:1px solid #a9dccf}
select,input[type=text]{font-size:14px;padding:6px 8px;border:1px solid #b6cbc7;border-radius:7px}
input[type=text]{width:100%;box-sizing:border-box}
.bar{position:sticky;top:0;background:#f5f9f8;padding:10px 0;display:flex;gap:16px;align-items:center;z-index:2;border-bottom:1px solid #c9dad7;margin-bottom:16px}
button{background:#0b7a6b;color:#fff;border:0;border-radius:8px;padding:9px 16px;font-weight:600;font-size:14px;cursor:pointer}
</style></head><body>
<h1>__TITLE__</h1>
<div class="how"><b>For each row:</b> click the green button, watch that segment (it opens the YouTube video at the right second), then pick a grade.
<b>2</b> = the described action happens, right people and context, and it matches the true event in time. <b>1</b> = right action but off in time, only partly shown, or one detail wrong.
<b>0</b> = the action does not happen, even if the scene or objects look similar. If a video will not play, choose <b>Video unavailable</b>.
Where a grade is pre-filled it is only a suggestion from the dataset's own labels: watch, and change it if you disagree (that disagreement is worth reporting).
Watch about 15 to 20 seconds of each segment; you do not need the whole video.</div>
<div class="bar"><span id="progress"></span><button onclick="download()">Download CSV</button></div>
<div id="list"></div>
<script>
var DATA = __DATA__, MODE = "__MODE__", KEY = "vms_grades_" + MODE + "_" + document.title;
var GRADES = ["", "0", "1", "2", "Video unavailable"];
function load(){ try { return JSON.parse(localStorage.getItem(KEY)||"{}"); } catch(e){ return {}; } }
function save(){ try { localStorage.setItem(KEY, JSON.stringify(state)); } catch(e){} }
var state = load();
function k(si, ii){ return si + "_" + ii; }
function cur(si, ii, it){ var s = state[k(si,ii)]; return s || {grade: "", note: ""}; }
function esc(t){ return String(t).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/"/g,"&quot;"); }
function render(){
  var html = "", done = 0, total = 0;
  DATA.forEach(function(sec, si){
    html += '<div class="card"><div class="q">'+esc(sec.id)+'. “'+esc(sec.title)+'”</div><div class="meta">'+esc(sec.sub)+'</div>';
    sec.items.forEach(function(it, ii){
      var s = cur(si, ii, it); total++; if (s.grade) done++;
      var t = Math.max(0, Math.floor(it.t));
      var sug = (it.suggest !== "" && !s.grade) ? ' (suggested '+it.suggest+')' : '';
      var opts = GRADES.map(function(g){ return '<option value="'+g+'"'+(g===s.grade?" selected":"")+'>'+(g===""?("Grade"+sug+"…"):g)+'</option>'; }).join("");
      html += '<div class="row"><span class="k">'+esc(it.kind)+'</span>'
        + '<a class="w" target="_blank" href="https://www.youtube.com/watch?v='+it.yt+'&t='+t+'s">Watch '+it.seg[0]+'–'+it.seg[1]+' s</a>'
        + '<select onchange="setG('+si+','+ii+',this.value)">'+opts+'</select>'
        + '<input type="text" placeholder="note (optional)" value="'+esc(s.note)+'" onchange="setN('+si+','+ii+',this.value)">'
        + '<span class="why">'+esc(it.reason)+'</span></div>';
    });
    html += '</div>';
  });
  document.getElementById("list").innerHTML = html;
  document.getElementById("progress").textContent = done + " of " + total + " graded";
}
function ensure(si, ii){ var kk = k(si,ii); if(!state[kk]) state[kk] = {grade:"", note:""}; return state[kk]; }
function setG(si, ii, v){ ensure(si,ii).grade = v; save(); render(); }
function setN(si, ii, v){ ensure(si,ii).note = v; save(); }
function cell(v){ v = String(v==null?"":v); return /[",\n]/.test(v) ? '"'+v.replace(/"/g,'""')+'"' : v; }
function download(){
  var lines = [["set","query","candidate","video","start","end","suggested","grade","note"].join(",")];
  DATA.forEach(function(sec, si){ sec.items.forEach(function(it, ii){
    var s = cur(si,ii,it);
    lines.push([sec.id, sec.title, it.kind, it.video, it.seg[0], it.seg[1], it.suggest, s.grade, s.note].map(cell).join(","));
  });});
  var a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n")], {type:"text/csv"}));
  a.download = (MODE === "annotate" ? (document.title.indexOf("set B") > -1 ? "annotate_15_b_graded.csv" : "annotate_15_graded.csv") : "judge_corpus_15_graded.csv"); a.click();
}
render();
</script></body></html>"""

if __name__ == "__main__":
    sys.exit(main())
