"""VideoMotionSearch: a watch-and-label page for the sampled failures.

Reads vms_results/errors_reranker_20.csv (from error_analysis.py) and writes
vms_results/watch_failures.html. For every failure the page shows the query and two links that open the
YouTube video at the right second: the window my system returned, and each true window. Pick a label,
add a note, and press "Download labeled CSV" when you are done (progress is also kept in the browser).

    python watch_failures.py
    open vms_results/watch_failures.html
"""
import argparse
import csv
import html
import json
import re
import sys


def parse_windows(text):
    return [(float(a), float(b)) for a, b in re.findall(r"(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)", text)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="vms_results/errors_reranker_20.csv")
    ap.add_argument("--out", default="vms_results/watch_failures.html")
    args = ap.parse_args()

    rows = []
    with open(args.csv, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        for r in rd:
            vid_full = r[2]
            yt, start, _ = vid_full.rsplit("_", 2)  # YouTube ids can contain underscores
            base = float(start)
            pred = parse_windows(r[3])
            truth = parse_windows(r[4])
            rows.append({
                "qid": r[0], "query": r[1], "video": vid_full, "yt": yt, "base": base,
                "pred": pred[0] if pred else None, "truth": truth, "iou": r[5], "auto": r[6],
                "label": r[7] if len(r) > 7 else "", "notes": r[8] if len(r) > 8 else "",
            })

    page = PAGE.replace("__DATA__", json.dumps(rows)).replace("__HEADER__", json.dumps(header))
    with open(args.out, "w") as f:
        f.write(page)
    print(f"Wrote {args.out} ({len(rows)} failures). Open it with:  open {args.out}")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Watch and label the failures</title>
<style>
body{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:980px;margin:32px auto;padding:0 20px;color:#14302f;background:#f5f9f8}
h1{font-size:26px;margin:0 0 4px} .sub{color:#4c6664;margin:0 0 20px}
.how{background:#fff;border:1px solid #c9dad7;border-radius:10px;padding:14px 18px;margin-bottom:20px;line-height:1.5}
.card{background:#fff;border:1px solid #c9dad7;border-left:6px solid #0b7a6b;border-radius:10px;padding:16px 20px;margin-bottom:16px}
.card.done{border-left-color:#8bd3c1;background:#f1faf7}
.q{font-size:19px;font-weight:600;margin:4px 0 10px}
.meta{font-size:13px;color:#4c6664;margin-bottom:10px}
.links a{display:inline-block;margin:0 8px 8px 0;padding:8px 14px;border-radius:8px;text-decoration:none;font-weight:600;font-size:14px}
a.pred{background:#fde8e4;color:#9b2c1e;border:1px solid #f1b9b0}
a.true{background:#ddf3ee;color:#0b7a6b;border:1px solid #a9dccf}
select,input[type=text]{font-size:14px;padding:7px 9px;border:1px solid #b6cbc7;border-radius:7px}
input[type=text]{width:360px}
.bar{position:sticky;top:0;background:#f5f9f8;padding:10px 0;display:flex;gap:16px;align-items:center;z-index:2;border-bottom:1px solid #c9dad7;margin-bottom:16px}
button{background:#0b7a6b;color:#fff;border:0;border-radius:8px;padding:9px 16px;font-weight:600;font-size:14px;cursor:pointer}
</style></head><body>
<h1>Watch and label the failures</h1>
<p class="sub">20 queries where the system's top result was wrong.</p>
<div class="how"><b>For each one:</b> (1) click the red button and watch the window my system returned. Is the action in the query happening? (2) click the green button(s) and watch the true moment. (3) pick the label that fits best. If the video no longer plays, pick "Video unavailable" and move on. Labels: <b>wrong action, same objects</b> (e.g. eating instead of making); <b>right action, wrong time</b> (the action happens elsewhere); <b>wrong person</b>; <b>right action, window too short or long</b> (the place is right, the edges are off).</div>
<div class="bar"><span id="progress"></span><button onclick="download()">Download labeled CSV</button></div>
<div id="list"></div>
<script>
var DATA = __DATA__, HEADER = __HEADER__;
var LABELS = ["", "Wrong action, same objects", "Right action, wrong time", "Wrong person",
  "Right action, window too short or long", "Video unavailable", "Other"];
function link(d, w, cls, text){
  var t = Math.max(0, Math.floor(d.base + w[0]));
  return '<a class="'+cls+'" target="_blank" href="https://www.youtube.com/watch?v='+d.yt+'&t='+t+'s">'+text+'</a>';
}
function load(){ try { return JSON.parse(localStorage.getItem("vms_labels")||"{}"); } catch(e){ return {}; } }
function save(s){ try { localStorage.setItem("vms_labels", JSON.stringify(s)); } catch(e){} }
var state = load();
function render(){
  var html = "", done = 0;
  DATA.forEach(function(d, i){
    var s = state[d.qid] || {label: d.label, notes: d.notes};
    if (s.label) done++;
    var links = "";
    if (d.pred) links += link(d, d.pred, "pred", "Watch returned window ("+d.pred[0]+"–"+d.pred[1]+" s)");
    d.truth.slice(0,3).forEach(function(w, k){ links += link(d, w, "true", "Watch true moment"+(d.truth.length>1?" "+(k+1):"")+" ("+w[0]+"–"+w[1]+" s)"); });
    var opts = LABELS.map(function(l){ return '<option value="'+l+'"'+(l===s.label?" selected":"")+'>'+(l||"Choose a label…")+'</option>'; }).join("");
    html += '<div class="card'+(s.label?" done":"")+'"><div class="meta">#'+(i+1)+' · auto type: '+d.auto+' · overlap with truth '+d.iou+'</div>'
      + '<div class="q">“'+d.query.replace(/</g,"&lt;")+'”</div><div class="links">'+links+'</div>'
      + '<select onchange="setLabel(\''+d.qid+'\', this.value)">'+opts+'</select> '
      + '<input type="text" placeholder="notes (optional)" value="'+(s.notes||"").replace(/"/g,"&quot;")+'" onchange="setNotes(\''+d.qid+'\', this.value)"></div>';
  });
  document.getElementById("list").innerHTML = html;
  document.getElementById("progress").textContent = done + " of " + DATA.length + " labeled";
}
function get(q){ var d = DATA.filter(function(x){return x.qid===q;})[0]; return state[q] || (state[q] = {label: d.label, notes: d.notes}); }
function setLabel(q, v){ get(q).label = v; save(state); render(); }
function setNotes(q, v){ get(q).notes = v; save(state); }
function csvCell(v){ v = String(v==null?"":v); return /[",\n]/.test(v) ? '"'+v.replace(/"/g,'""')+'"' : v; }
function download(){
  var lines = [HEADER.map(csvCell).join(",")];
  DATA.forEach(function(d){
    var s = state[d.qid] || {label:"", notes:""};
    lines.push([d.qid, d.query, d.video, d.pred ? d.pred[0]+"-"+d.pred[1] : "",
      d.truth.map(function(w){return w[0]+"-"+w[1];}).join("; "), d.iou, d.auto, s.label, s.notes].map(csvCell).join(","));
  });
  var a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n")], {type:"text/csv"}));
  a.download = "errors_reranker_20_labeled.csv"; a.click();
}
render();
</script></body></html>"""

if __name__ == "__main__":
    sys.exit(main())
