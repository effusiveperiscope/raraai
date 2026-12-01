#!/usr/bin/env python
"""Build a page that shows the word/token alignments the plan is built from.

The corpus word timings come from ``Qwen/Qwen3-ForcedAligner-0.6B`` (forced on
the transcript, start-to-start at 25 fps; see ``hints/build.py``).  This page
renders, for each item:

* the **word** spans the plan allocates (proportional bars),
* the **BPE token** spans inside each word (space/punctuation coloured, tokens
  over 400 ms highlighted) -- the unit ``plan.py`` splits evenly,
* the energy envelopes of the **original**, **oracle** and **generated** audio
  on the same time axis, so a stretched word is visible against the syllable
  bursts it is supposed to contain,
* audio for all three, with word/token click-to-seek.

Items are sorted by severity (frames in >400 ms tokens, then max token), so the
degenerate cases are at the top.

    python scratch/build_alignment_page.py
    python -m http.server 8010 --directory samples
    # http://localhost:8010/align/
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "25_transformer"))

import shared  # noqa: E402,F401
from audio_utils import log_mel_db  # noqa: E402
from dataset_plan import PlanDataset  # noqa: E402
from stage2_wer import (  # noqa: E402
    item_basename, load_references, resolve_source_filelists, wer_per_item,
)
from transformers import AutoTokenizer  # noqa: E402

UNTRUSTED = {"prefix_truncated", "suffix_truncated", "mismatch", "asr_short",
             "asr_empty", "empty_reference", "audio_missing"}
SPACE = re.compile(r"[Ġ ]")
PUNCT = re.compile(r"[^A-Za-z0-9]")


def envelope(wav: np.ndarray, sr: int, bin_ms: int = 50) -> list[float]:
    m = log_mel_db(wav, sr)
    e = 10.0 * np.log10(np.mean(10.0 ** (m / 10.0), axis=0).clip(min=1e-10))
    med = float(np.median(e))
    k = max(1, bin_ms // 10)
    n = len(e) // k
    if n == 0:
        return []
    b = e[: n * k].reshape(n, k).mean(1) - med
    return [round(float(v), 1) for v in b]


def tok_kind(tok: str) -> str:
    t = tok.strip()
    if t == "":
        return "space"
    if PUNCT.search(t) and not re.search(r"[A-Za-z]", t):
        return "punct"
    return "phone"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v16b_mean",
                    help="samples/<run> that holds gen/orig/oracle wavs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-severity", type=float, default=0.0,
                    help="hide items with a lower long-token frame share")
    args = ap.parse_args()

    samples = ROOT / "samples"
    out_dir = Path(args.out) if args.out else samples / "align"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = samples / args.run
    man = {}
    with (run_dir / "manifest.jsonl").open() as f:
        for line in f:
            line = line.strip()
            if line:
                x = json.loads(line)
                man[x["tag"]] = x
    audit_path = ROOT / "data/genshin_plus_extras/wer_references_clean.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}

    ds = PlanDataset("data/genshin_plus_extras/val_stage2.txt", max_frames=None,
                     train=False, cache_dir="plans", require_cache=True)
    refs = load_references(resolve_source_filelists(None))
    by_stem = {}
    for i in range(len(ds)):
        base = item_basename(str(ds.items[i]["phone"]))
        by_stem[Path(base).stem] = i

    tokzr = AutoTokenizer.from_pretrained(
        "therealvul/g2pen_tokenizer_clean", unk_token="[UNK]",
        pad_token="[PAD]", cls_token="[CLS]", eos_token="[SEP]",
        mask_token="[MASK]")

    items = []
    for tag, row in man.items():
        stem = tag.split("_", 1)[1] if "_" in tag else tag
        idx = by_stem.get(stem)
        if idx is None:
            continue
        it = ds[idx]
        base = item_basename(str(it["phone"]))
        T = int(it["n_frames"])
        total_ms = T * 40
        ws = np.asarray(it["word_start"]).astype(int)
        wd = np.asarray(it["word_dur"]).astype(int)
        pw = np.asarray(it["phone_word"]).astype(int)
        ids = np.asarray(it["phone_ids"]).astype(int)
        pd = np.asarray(it["phone_dur"]).astype(float)       # 100 Hz frames
        tokens = []
        for j in range(ids.size):
            s = tokzr.convert_ids_to_tokens(int(ids[j]))
            tokens.append({"t": s, "w": int(pw[j]), "ms": round(pd[j] * 10.0, 1),
                           "k": tok_kind(s)})
        words = []
        for w in range(ws.size):
            toks = [k for k, t in enumerate(tokens) if t["w"] == w]
            words.append({
                "i": w, "ms": int(ws[w]) * 40, "dur": int(wd[w]) * 40,
                "n": len(toks),
                "tok": [tokens[k]["t"] for k in toks],
            })
        n_frames_long = float(sum(t["ms"] for t in tokens if t["ms"] > 400) / 10.0)
        rec = audit.get(base, {}) if isinstance(audit, dict) else {}
        cls = rec.get("class", "match") if isinstance(rec, dict) else "match"
        e = wer_per_item([(row["ref"], row["hyp"])])[0]
        gpath = run_dir / f"{tag}_gen.wav"
        opath = run_dir / f"{tag}_oracle.wav"
        rpath = run_dir / f"{tag}_orig.wav"
        env = {}
        sr = 48000
        if gpath.exists():
            w, sr = sf.read(gpath)
            env["gen"] = envelope(w, sr)
        for key, p in (("oracle", opath), ("orig", rpath)):
            if p.exists():
                w, _ = sf.read(p)
                env[key] = envelope(w, sr)
        items.append({
            "tag": tag, "ref": row["ref"], "hyp": row["hyp"],
            "spk": base.split("_English")[0].split("_")[0],
            "reg": round(float(it["register_st"]), 1),
            "T": total_ms,
            "words": words, "tokens": tokens,
            "max_tok": max((t["ms"] for t in tokens), default=0),
            "long": round(n_frames_long / max(4 * T, 1), 3),
            "tiny": int(sum(1 for w in words if w["dur"] <= 80 and w["n"] >= 3)),
            "wer": round(100.0 * e["errors"] / max(e["words"], 1), 1),
            "ref_class": cls, "trusted": cls not in UNTRUSTED,
            "audio": {"gen": str(gpath.relative_to(samples)) if gpath.exists() else None,
                      "oracle": str(opath.relative_to(samples)) if opath.exists() else None,
                      "orig": str(rpath.relative_to(samples)) if rpath.exists() else None},
            "env": env,
        })

    items.sort(key=lambda x: (-x["long"], -x["max_tok"]))
    items = [x for x in items if x["long"] >= args.min_severity]
    payload = {"run": args.run, "items": items}
    page = TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False,
                                                   separators=(",", ":")))
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {out_dir / 'index.html'} ({len(items)} items, "
          f"{len(page) / 1024:.0f} KB)")
    for x in items[:8]:
        print(f"  long {x['long']:.2f}  max_tok {x['max_tok']:6.0f}ms  "
              f"reg {x['reg']:5.1f}  WER {x['wer']:5.1f}%  {x['tag']}")
    print("serve: python -m http.server 8010 --directory samples   -> /align/")
    return 0


TEMPLATE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>alignment inspector</title>
<style>
:root{--bg:#111417;--panel:#181d22;--line:#2a323a;--fg:#d9e1e8;--dim:#8b98a5;
--accent:#5aa9e6;--bad:#e06c75;--warn:#d6a24a;--good:#4caf7d}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 ui-sans-serif,system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:#0d1013;border-bottom:1px solid var(--line);
padding:10px 14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
h1{font-size:14px;margin:0;font-weight:600}
input,select{background:var(--panel);border:1px solid var(--line);color:var(--fg);
border-radius:6px;padding:4px 7px;font:inherit}
.sp{flex:1}
#count{color:var(--dim);font-size:12px}
main{padding:12px 16px 120px}
.item{border:1px solid var(--line);border-radius:8px;margin:0 0 14px;background:var(--panel)}
.hd{display:flex;gap:10px;align-items:baseline;padding:7px 10px;border-bottom:1px solid var(--line);flex-wrap:wrap}
.tag{font-family:ui-monospace,monospace;color:var(--dim);font-size:12px}
.ref{flex:1;min-width:200px}
.b{font-size:11px;color:var(--dim);border:1px solid var(--line);border-radius:4px;padding:0 5px;
font-variant-numeric:tabular-nums}
.b.hot{color:var(--bad);border-color:#5a2a2e}
.b.warn{color:var(--warn);border-color:#5a4a26}
.body{padding:6px 10px 8px}
svg{display:block;width:100%;height:auto;margin:2px 0 6px}
.legend{display:flex;gap:14px;font-size:11px;color:var(--dim);padding:2px 0 6px;flex-wrap:wrap}
.sw{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:4px;vertical-align:middle}
.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:2px 0 6px}
.bar button{background:#0e1216;border:1px solid var(--line);color:var(--fg);border-radius:5px;
padding:3px 8px;font:12px ui-monospace,monospace;cursor:pointer}
.bar button.on{background:var(--accent);color:#06121c;border-color:var(--accent)}
.bar audio{flex:1;min-width:260px;height:30px}
.hint{font-size:11px;color:var(--dim)}
</style></head><body>
<header>
  <h1>alignment inspector</h1>
  <span class="hint">Qwen3-ForcedAligner-0.6B word starts · BPE token split · audio overlays</span>
  <span class="sp"></span>
  <input id="q" type="search" placeholder="filter speaker / text / tag" size="24">
  <label class="hint">sort
    <select id="sort">
      <option value="long">long-token share</option>
      <option value="max">max token ms</option>
      <option value="tiny">crushed words</option>
      <option value="wer">WER</option>
      <option value="reg">register</option>
    </select></label>
  <label class="hint">min long <input id="minlong" type="number" value="0" step="0.05" min="0" max="1" style="width:58px"></label>
  <span id="count"></span>
</header>
<main id="main"></main>
<script>
const DATA = __DATA__;
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const state = {q:'', sort:'long', min:0};
const COLORS = {phone:'#2b4b63', space:'#3a4652', punct:'#5a4a26'};
const items = DATA.items;

function visible(){
  const q=state.q.toLowerCase();
  let xs=items.filter(x=>{
    if (x.long < state.min) return false;
    if (!q) return true;
    return (x.tag+' '+x.ref+' '+x.spk).toLowerCase().includes(q);
  });
  const k=state.sort;
  xs.sort((a,b)=> k==='max'? b.max_tok-a.max_tok : k==='tiny'? b.tiny-a.tiny
    : k==='wer'? b.wer-a.wer : k==='reg'? b.reg-a.reg : b.long-a.long);
  return xs;
}

function seg(x, y, h, t0, dur, fill, label, cls, item, kind, idx){
  const w=Math.max(0.6, dur);
  const txt = (label && dur > 70) ? `<text x="${x+2}" y="${y+h/2+3.2}" font-size="8.5"
    fill="#cfe0ec" pointer-events="none">${esc(label)}</text>` : '';
  return `<g class="seg" data-tag="${esc(item.tag)}" data-ms="${t0}" data-kind="${kind}"
     data-idx="${idx}"><rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}"
     ${cls?`stroke="${cls}" stroke-width="1"`:''} rx="1"><title>${esc(label)} ${Math.round(t0)}–${Math.round(t0+dur)} ms</title></rect>${txt}</g>`;
}

function svgItem(it){
  const T=Math.max(it.T,1), W=1000, top=4;
  const yW=top, hW=20, yT=yW+hW+4, hT=16;
  const yE=yT+hT+6, hE=64;
  let s=`<svg viewBox="0 0 ${W} ${yE+hE+18}" class="timeline">`;
  // grid every 500 ms
  for(let t=0;t<=T;t+=500){
    const x=t/T*W;
    s+=`<line x1="${x}" y1="${yW}" x2="${x}" y2="${yE+hE}" stroke="#20272e" stroke-width="1"/>`;
    s+=`<text x="${x+2}" y="${yE+hE+11}" font-size="8" fill="#5c6a77">${(t/1000).toFixed(1)}s</text>`;
  }
  // words
  for(const w of it.words){
    s+=seg(w.ms/T*W, yW, hW, w.ms, w.dur, '#27435a', wLabel(it,w), null, it,'word',w.i);
  }
  // token timeline: per word, split its span over its tokens proportionally to token ms
  let acc=0;
  for(const w of it.words){
    const mine=it.tokens.filter(t=>t.w===w.i);
    const sum=mine.reduce((a,t)=>a+t.ms,0)||1;
    let t0=w.ms;
    for(const tk of mine){
      const dur=(tk.ms/sum)*w.dur;
      const hot = tk.ms>400;
      s+=seg(t0/T*W, yT, hT, t0, dur, hot?'#7a2f35':COLORS[tk.k], tokLabel(tk.t),
        hot?'#e06c75':null, it,'token',acc++);
      t0+=dur;
    }
  }
  // envelopes
  const envs=[['orig','#5c6a77'],['oracle','#4caf7d'],['gen','#5aa9e6']];
  for(const [key,col] of envs){
    const e=it.env[key]; if(!e||!e.length) continue;
    const pts=e.map((v,i)=>{
      const t=(i+0.5)*50.0;
      const y=yE+hE-Math.max(0,Math.min(1,(v+40)/55))*hE;
      return `${(t/T*W).toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    s+=`<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="1.2" opacity="0.9"/>`;
  }
  s+=`<line class="ph" x1="0" y1="${yE}" x2="0" y2="${yE+hE}" stroke="#ffffff" stroke-width="1" opacity=".55"/>`;
  s+=`</svg>`;
  return s;
}
function wLabel(it,w){ return w.tok.map(t=>t.replace(/[Ġ]/g,'').trim()).filter(Boolean).join(' '); }
function tokLabel(t){ return t.replace(/Ġ/g,'·'); }

function card(it){
  const audio=it.audio;
  const badges=[
    `<span class="b ${it.long>0.3?'hot':it.long>0.1?'warn':''}">long ${(100*it.long).toFixed(0)}% frames</span>`,
    `<span class="b ${it.max_tok>800?'hot':it.max_tok>400?'warn':''}">max token ${Math.round(it.max_tok)} ms</span>`,
    `<span class="b ${it.tiny?'hot':''}">crushed words ${it.tiny}</span>`,
    `<span class="b">${it.spk} · ${it.reg.toFixed(1)} st</span>`,
    `<span class="b">WER ${it.wer.toFixed(1)}%</span>`,
    it.trusted?'':`<span class="b warn">ref ${esc(it.ref_class)}</span>`,
  ].join(' ');
  return `<div class="item" data-tag="${esc(it.tag)}">
    <div class="hd"><span class="tag">${esc(it.tag)}</span>
      <span class="ref">${esc(it.ref)}</span>${badges}</div>
    <div class="body">${svgItem(it)}
      <div class="legend">
        <span><i class="sw" style="background:#27435a"></i>word (plan span)</span>
        <span><i class="sw" style="background:#2b4b63"></i>phone token</span>
        <span><i class="sw" style="background:#3a4652"></i>space</span>
        <span><i class="sw" style="background:#5a4a26"></i>punct</span>
        <span><i class="sw" style="background:#7a2f35"></i>token &gt; 400 ms</span>
        <span><i class="sw" style="background:#5c6a77"></i>orig env</span>
        <span><i class="sw" style="background:#4caf7d"></i>oracle</span>
        <span><i class="sw" style="background:#5aa9e6"></i>generated</span>
      </div>
      <div class="bar">
        <button data-k="orig" ${audio.orig?'':'disabled'}>orig</button>
        <button data-k="oracle" ${audio.oracle?'':'disabled'}>oracle</button>
        <button data-k="gen" class="on" ${audio.gen?'':'disabled'}>gen</button>
        <audio controls preload="none" data-tag="${esc(it.tag)}"></audio>
        <span class="hint">click a word/token bar to seek</span>
      </div>
      <div class="hint">hyp: ${esc(it.hyp)}</div>
    </div></div>`;
}

function render(){
  const xs=visible();
  $('#count').textContent=`${xs.length} / ${items.length}`;
  $('#main').innerHTML=xs.map(card).join('');
  document.querySelectorAll('.item').forEach(el=>{
    const it=items.find(x=>x.tag===el.dataset.tag);
    const au=el.querySelector('audio');
    const btns=[...el.querySelectorAll('.bar button')];
    const setSrc=(k)=>{
      if(!it.audio[k]) return;
      const t=au.currentTime||0;
      au.src='../'+it.audio[k].replace(/^samples\//,'');
      au.currentTime=t;
      btns.forEach(b=>b.classList.toggle('on', b.dataset.k===k));
    };
    btns.forEach(b=>b.onclick=()=>{setSrc(b.dataset.k); au.play().catch(()=>{});});
    setSrc('gen');
    el.querySelectorAll('.seg').forEach(g=>{
      g.onclick=()=>{ au.currentTime=(+g.dataset.ms)/1000; au.play().catch(()=>{});
        const ph=el.querySelector('.ph'); if(ph) ph.setAttribute('x1',+g.dataset.ms/it.T*1000),
        ph.setAttribute('x2',+g.dataset.ms/it.T*1000); };
    });
    au.ontimeupdate=()=>{ const ph=el.querySelector('.ph'); if(ph){
      const x=(au.currentTime*1000)/it.T*1000; ph.setAttribute('x1',x); ph.setAttribute('x2',x);} };
  });
}
$('#q').oninput=e=>{state.q=e.target.value;render();};
$('#sort').onchange=e=>{state.sort=e.target.value;render();};
$('#minlong').onchange=e=>{state.min=+e.target.value;render();};
render();
</script></body></html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
