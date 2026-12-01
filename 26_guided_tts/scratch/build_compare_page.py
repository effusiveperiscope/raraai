#!/usr/bin/env python
"""Build a static A/B page for the ``samples/`` runs.

Scans ``samples/*/manifest.jsonl`` (written by ``eval_renderer.py
--save-audio``), aligns each hypothesis to its reference at the word level, and
writes ``samples/compare/index.html`` with the whole index inlined, so it works
from a plain HTTP server with no backend:

    python scratch/build_compare_page.py
    python -m http.server 8000 --directory samples
    # then http://localhost:8000/compare/  (SSH tunnel if remote)

Audio is referenced relatively (``../<run>/<tag>_gen.wav``), plus ``_orig`` and
``_oracle`` when present.  The page groups by item, so the same utterance can be
A/B'd across runs; it shows per-item WER, a word-level diff, and keyboard
control (space play/pause, up/down item, left/right run).
"""
from __future__ import annotations

import argparse
import difflib
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "25_transformer"))
from stage2_wer import normalize_text, wer_per_item  # noqa: E402
PUNCT = re.compile(r"[^a-z0-9' ]+")
WORD = re.compile(r"[A-Za-z0-9']+")


def err_flags(ref: str, hyp: str) -> list[bool]:
    """Per-reference-word error flags for one hypothesis."""
    rn = normalize_text(ref).split()
    hn = normalize_text(hyp).split()
    flags = [False] * len(rn)
    sm = difflib.SequenceMatcher(a=rn, b=hn, autojunk=False)
    for op, i1, i2, _j1, _j2 in sm.get_opcodes():
        if op != "equal":
            for i in range(i1, i2):
                flags[i] = True
    return flags


def diff_html(ref: str, hyp: str,
              of: list[bool] | None = None) -> tuple[str, int, int]:
    """Word-level HTML diff of hyp vs ref; returns (html, errors, n_ref).

    ``of`` are the oracle's per-reference-word error flags: an error the oracle
    also makes is very likely the ASR's, not the model's, so it is marked with
    a dotted underline instead of the solid red that means "this run got it
    wrong and the codec floor does not".
    """
    rn = normalize_text(ref).split()
    hn = normalize_text(hyp).split()
    rw, hw = rn, hn
    sm = difflib.SequenceMatcher(a=rn, b=hn, autojunk=False)
    out: list[str] = []
    err = 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            out.extend(html.escape(w) for w in hw[j1:j2])
        elif op == "replace":
            err += max(i2 - i1, j2 - j1)
            asr = of is not None and any(of[i] for i in range(i1, i2))
            cls = "sub asr" if asr else "sub"
            out.append(f'<b class="{cls}">' + " ".join(
                html.escape(w) for w in hw[j1:j2]) + "</b>")
        elif op == "delete":
            err += i2 - i1
            asr = of is not None and any(of[i] for i in range(i1, i2))
            cls = "del asr" if asr else "del"
            out.append(f'<del class="{cls}">' + " ".join(
                html.escape(w) for w in rw[i1:i2]) + "</del>")
        elif op == "insert":
            err += j2 - j1
            out.append('<i class="ins">' + " ".join(
                html.escape(w) for w in hw[j1:j2]) + "</i>")
    return " ".join(out), err, len(rw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=str(ROOT / "samples"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-items", type=int, default=100,
                    help="skip runs with fewer items (old probes had 48)")
    ap.add_argument("--match", default=r"^v(1[4-9]|[2-9][0-9])",
                    help="regex on the run directory name; default = v14+")
    ap.add_argument("--all", action="store_true", help="ignore --match")
    ap.add_argument("--exclude", default=r"noconv|smoke",
                    help="regex on the run directory name to skip")
    ap.add_argument("--default-all", action="store_true",
                    help="check every run on first load instead of mean/refine/full")
    args = ap.parse_args()

    samples = Path(args.samples)
    out_dir = Path(args.out) if args.out else samples / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = ROOT / "data/genshin_plus_extras/wer_references_clean.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    untrusted = {"prefix_truncated", "suffix_truncated", "mismatch",
                 "asr_short", "asr_empty", "empty_reference", "audio_missing"}

    runs: list[dict] = []
    items: dict[str, dict] = {}
    pat = None if args.all else re.compile(args.match)
    skip = re.compile(args.exclude) if args.exclude else None

    # Control transcripts: the real recording and the clip's own codes through
    # the same ASR.  Written by `scratch/asr_saved_wavs.py`; the audio and the
    # transcript are model-independent, so one dir per item set is enough and
    # they are collected from every run dir by tag.
    def load_ctl(kind: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for p in samples.glob(f"*/{kind}_manifest.jsonl"):
            with p.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    out.setdefault(r["tag"], r["hyp"])
        return out

    ctl_hyp = {"orig": load_ctl("orig"), "oracle": load_ctl("oracle")}
    if ctl_hyp["orig"] or ctl_hyp["oracle"]:
        print(f"control transcripts: {len(ctl_hyp['orig'])} orig, "
              f"{len(ctl_hyp['oracle'])} oracle")

    for man in sorted(samples.glob("*/manifest.jsonl")):
        run = man.parent.name
        if pat is not None and not pat.search(run):
            continue
        if skip is not None and skip.search(run):
            continue
        rows = []
        with man.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if len(rows) < args.min_items:
            continue
        tot_err = tot_w = 0
        per: dict[str, dict] = {}
        for row in rows:
            tag = row["tag"]
            o_hyp = ctl_hyp["oracle"].get(tag)
            oflags = err_flags(row["ref"], o_hyp) if o_hyp else None
            d, _, _ = diff_html(row["ref"], row["hyp"], oflags)
            e = wer_per_item([(row["ref"], row["hyp"])])[0]
            n = int(e["words"])
            base = tag.split("_", 1)[1] + ".wav" if "_" in tag else tag
            rec = audit.get(base, {}) if isinstance(audit, dict) else {}
            cls = rec.get("class", "match") if isinstance(rec, dict) else "match"
            trusted = cls not in untrusted
            if trusted:
                tot_err += int(e["errors"])
                tot_w += n
            per[tag] = {"wer": 100.0 * e["errors"] / max(n, 1), "diff": d,
                        "n": n, "err": int(e["errors"]),
                        "trusted": trusted}
            it = items.setdefault(tag, {
                "tag": tag, "index": int(str(tag).split("_")[0]),
                "ref": row["ref"], "runs": {},
                "ref_class": cls, "trusted": trusted,
            })
            for kind in ("orig", "oracle"):
                if kind in it:
                    continue
                hyp = ctl_hyp[kind].get(tag)
                if hyp is None:
                    continue
                dd, _, _ = diff_html(row["ref"], hyp)
                # Score the control with the same word-error definition as the
                # runs (diff_html's opcode counts are for display only: difflib
                # merges a whole replace block, which over-counts).
                ce = wer_per_item([(row["ref"], hyp)])[0]
                it[kind] = {"hyp": hyp, "diff": dd,
                            "wer": 100.0 * ce["errors"] / max(int(ce["words"]), 1),
                            "n": int(ce["words"])}
            it["runs"][run] = per[tag]
            for kind in ("orig", "oracle"):
                if (man.parent / f"{tag}_{kind}.wav").exists():
                    it.setdefault(f"{kind}_audio", run)
        runs.append({"name": run, "n": len(rows),
                     "wer": 100.0 * tot_err / max(tot_w, 1)})

    if not runs:
        print("no manifests found under", samples)
        return 1
    for it in items.values():
        it["n"] = max((r["n"] for r in it["runs"].values()), default=0)

    # Per-run excess over the codec floor: mean per-item WER minus the mean
    # per-item oracle WER on the same items.
    for r in runs:
        xs = [it for it in items.values() if r["name"] in it["runs"]]
        # NB: a perfect (0.0) oracle item must still count -- `if ... wer`
        # silently averaged only the items with errors and doubled the floor.
        orc = [it["oracle"]["wer"] for it in xs
               if it.get("oracle", {}).get("wer") is not None]
        if orc:
            r["oracle"] = sum(orc) / len(orc)
            r["excess"] = sum(it["runs"][r["name"]]["wer"] for it in xs) / \
                len(xs) - r["oracle"]

    order = ["mean", "refine", "full", "jitter"]

    def rank(name):
        for i, o in enumerate(order):
            if name.endswith("_" + o):
                return i
        return len(order)

    runs.sort(key=lambda r: (rank(r["name"]), r["name"]))
    default_runs = [r["name"] for r in runs
                    if r["name"].endswith(("_mean", "_refine", "_full"))] or \
        [r["name"] for r in runs]
    if args.default_all:
        default_runs = [r["name"] for r in runs]
    payload = {"runs": runs, "default": default_runs,
               "items": sorted(items.values(), key=lambda x: x["index"])}
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    page = TEMPLATE.replace("__DATA__", data)
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {out_dir / 'index.html'}  ({len(items)} items, "
          f"{len(runs)} runs, {len(page) / 1024:.0f} KB)")
    for r in runs:
        print(f"  {r['name']:22s} {r['n']:4d} items  WER {r['wer']:5.2f}%")
    print("\nserve with:  python -m http.server 8000 --directory "
          f"{samples}")
    print(f"             http://localhost:8000/{out_dir.name}/")
    return 0


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>guided-tts sample compare</title>
<style>
:root{--bg:#111417;--panel:#181d22;--line:#2a323a;--fg:#d9e1e8;--dim:#8b98a5;
      --accent:#5aa9e6;--good:#4caf7d;--bad:#e06c75;--warn:#d6a24a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
     font:14px/1.45 ui-sans-serif,system-ui,-apple-system,sans-serif}
header{position:sticky;top:0;z-index:5;background:#0d1013;border-bottom:1px solid var(--line);
       padding:10px 14px;display:flex;gap:18px;align-items:center;flex-wrap:wrap}
header h1{font-size:14px;margin:0;font-weight:600;letter-spacing:.02em}
header .sp{flex:1}
label{color:var(--dim);font-size:12px}
input[type=search],select{background:var(--panel);border:1px solid var(--line);
     color:var(--fg);border-radius:6px;padding:4px 7px;font:inherit}
#wrap{display:grid;grid-template-columns:220px 1fr;gap:0;min-height:100vh}
#side{border-right:1px solid var(--line);padding:12px;position:sticky;top:54px;
      align-self:start;max-height:calc(100vh - 54px);overflow:auto}
#side h2{font-size:11px;text-transform:uppercase;color:var(--dim);margin:14px 0 6px;
         letter-spacing:.08em}
.run{display:flex;align-items:center;gap:7px;padding:3px 0;cursor:pointer;user-select:none}
.run input{accent-color:var(--accent)}
.run .nm{flex:1;font-family:ui-monospace,monospace;font-size:12px}
.run .w{color:var(--dim);font-size:11px;font-variant-numeric:tabular-nums}
#main{padding:12px 16px 120px}
.item{border:1px solid var(--line);border-radius:8px;margin:0 0 12px;background:var(--panel)}
.item .hd{display:flex;gap:10px;align-items:baseline;padding:7px 10px;border-bottom:1px solid var(--line)}
.item .tag{font-family:ui-monospace,monospace;color:var(--dim);font-size:12px}
.item .ref{flex:1;color:#e8eef4}
.item .spread{font-size:11px;color:var(--warn);font-variant-numeric:tabular-nums}
.row{display:grid;grid-template-columns:26px 150px 52px 1fr;gap:8px;align-items:start;
     padding:5px 10px;border-top:1px solid rgba(255,255,255,.04)}
.row:first-child{border-top:0}
.row .play{width:24px;height:24px;border-radius:50%;border:1px solid var(--line);
      background:#0e1216;color:var(--fg);cursor:pointer;font-size:11px;line-height:1}
.row .play.on{background:var(--accent);color:#06121c;border-color:var(--accent)}
.row .rn{font-family:ui-monospace,monospace;font-size:11.5px;color:var(--dim);padding-top:4px}
.row .wer{font-family:ui-monospace,monospace;font-size:11.5px;text-align:right;
      padding-top:4px;font-variant-numeric:tabular-nums}
.row .hy{font-size:13px;padding-top:3px;color:#cfd8e0;word-break:break-word}
.sub{color:var(--bad);font-weight:600}
.del{color:var(--bad);opacity:.75;text-decoration:line-through}
.ins{color:var(--warn);font-style:normal;opacity:.85}
/* an error the oracle makes too: ASR/codec floor, not this run's fault */
.asr{text-decoration:underline dotted var(--warn);text-decoration-thickness:1px;
     text-underline-offset:2px}
b.asr,del.asr{opacity:.8}
.refrow .wer{flex:0 0 52px;font-family:ui-monospace,monospace;font-size:11.5px;
     text-align:right;padding-top:4px;font-variant-numeric:tabular-nums}
.badge.orc{color:var(--good);border-color:#2f4a3a}
.w2{color:var(--warn);font-size:10.5px}
.refrow{display:flex;gap:8px;padding:5px 10px;border-top:1px solid rgba(255,255,255,.04)}
.refrow .play{flex:0 0 24px}
.refrow .rn{flex:0 0 150px;font-family:ui-monospace,monospace;font-size:11.5px;color:var(--dim);padding-top:4px}
.refrow .hy{flex:1}
#bar{position:fixed;bottom:0;left:0;right:0;background:#0d1013;border-top:1px solid var(--line);
     padding:8px 14px;display:flex;gap:12px;align-items:center;font-size:12px;color:var(--dim)}
#bar audio{height:30px;flex:1;max-width:520px}
kbd{background:#20272e;border:1px solid var(--line);border-radius:4px;padding:0 4px;
    font-family:ui-monospace,monospace;font-size:11px}
.runbtns{display:flex;gap:6px;margin:0 0 8px}
.runbtns button{flex:1;background:#20272e;color:var(--fg);border:1px solid var(--line);
  border-radius:5px;padding:4px 6px;font:11.5px inherit;cursor:pointer}
.runbtns button:hover{border-color:#3b4652}
.muted{color:var(--dim)}
.badge{font-size:10.5px;color:var(--warn);border:1px solid #5a4a26;
       border-radius:4px;padding:0 5px;white-space:nowrap}
</style></head><body>
<header>
  <h1>guided-tts · sample compare</h1>
  <input id="q" type="search" placeholder="filter text / tag" size="26">
  <label><input id="dis" type="checkbox" checked> only disagreements</label>
  <label>sort
    <select id="sort">
      <option value="spread">spread</option>
      <option value="wer">worst WER</option>
      <option value="index">index</option>
    </select>
  </label>
  <label>min WER <input id="minw" type="number" value="0" min="0" max="100" step="1" style="width:56px"></label>
  <span class="sp"></span>
  <span id="count" class="muted"></span>
</header>
<div id="wrap">
  <aside id="side">
    <h2>runs</h2>
    <div class="runbtns"><button id="allOn">all on</button><button id="allOff">all off</button></div>
    <div id="runs"></div>
    <h2>keys</h2>
    <div class="muted" style="font-size:11.5px;line-height:1.7">
      <kbd>space</kbd> play/pause<br>
      <kbd>←</kbd><kbd>→</kbd> previous / next run<br>
      <kbd>↑</kbd><kbd>↓</kbd> previous / next item<br>
      <kbd>r</kbd> replay<br>
      <kbd>o</kbd> original · <kbd>k</kbd> oracle
      <div style="margin-top:6px">errors the <b>oracle</b> makes too are
      <span class="asr">dotted</span> — ASR / codec, not the model</div>
    </div>
  </aside>
  <main id="main"></main>
</div>
<div id="bar">
  <audio id="au" controls preload="none"></audio>
  <span id="now" class="muted">—</span>
  <label><input id="loop" type="checkbox"> loop</label>
</div>
<script>
const DATA = __DATA__;
const $ = s => document.querySelector(s);
const esc = s => s.replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const state = {
  runs: new Set(DATA.default || DATA.runs.map(r => r.name)),
  sort: 'spread', q: '', onlyDis: true, minW: 0,
  item: null, run: null, mode: 'gen'
};
try {
  const s = JSON.parse(localStorage.getItem('cmp') || '{}');
  if (s.runs) state.runs = new Set(s.runs.filter(r => DATA.runs.some(x => x.name === r)));
  Object.assign(state, {sort: s.sort || state.sort, onlyDis: s.onlyDis ?? true,
                        minW: s.minW || 0});
} catch (e) {}
const save = () => localStorage.setItem('cmp', JSON.stringify(
  {runs: [...state.runs], sort: state.sort, onlyDis: state.onlyDis, minW: state.minW}));

function selectedRuns() { return DATA.runs.filter(r => state.runs.has(r.name)); }
function itemWER(it) {
  const v = selectedRuns().map(r => it.runs[r.name]?.wer).filter(x => x != null);
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0;
}
function spread(it) {
  const v = selectedRuns().map(r => it.runs[r.name]?.wer).filter(x => x != null);
  return v.length > 1 ? Math.max(...v) - Math.min(...v) : 0;
}
function visible() {
  const q = state.q.toLowerCase();
  let xs = DATA.items.filter(it => {
    if (state.onlyDis && spread(it) < 0.01) return false;
    if (state.minW && itemWER(it) < state.minW) return false;
    if (!q) return true;
    const hay = (it.tag + ' ' + it.ref + ' ' +
      selectedRuns().map(r => it.runs[r.name]?.diff || '').join(' ')).toLowerCase();
    return hay.includes(q);
  });
  if (state.sort === 'spread') xs.sort((a, b) => spread(b) - spread(a));
  else if (state.sort === 'wer') xs.sort((a, b) => itemWER(b) - itemWER(a));
  else xs.sort((a, b) => a.index - b.index);
  return xs;
}
function buildSide() {
  const box = $('#runs');
  box.innerHTML = DATA.runs.map(r => `
    <label class="run"><input type="checkbox" data-r="${esc(r.name)}"
      ${state.runs.has(r.name) ? 'checked' : ''}>
      <span class="nm">${esc(r.name)}</span>
      <span class="w">${r.wer.toFixed(1)}%${
        r.excess != null ? `<span class="w2" title="per-item mean minus the oracle on the same items">${
          (r.excess >= 0 ? '+' : '') + r.excess.toFixed(1)}</span>` : ''}</span></label>`).join('');
  box.querySelectorAll('input').forEach(el => el.onchange = () => {
    el.checked ? state.runs.add(el.dataset.r) : state.runs.delete(el.dataset.r);
    save(); render();
  });
}
function setAll(on) {
  state.runs = on ? new Set(DATA.runs.map(r => r.name)) : new Set();
  save(); buildSide(); render();
}
$('#allOn').onclick = () => setAll(true);
$('#allOff').onclick = () => setAll(false);
function rowHTML(it, r, kind) {
  const d = it.runs[r.name];
  const on = (state.item === it.tag && state.run === r.name && state.mode === kind);
  const cls = on ? 'play on' : 'play';
  const sym = on ? '❚❚' : '▶';
  const wer = kind === 'gen' ? `<div class="wer">${d.wer.toFixed(1)}%</div>` : '<div class="wer"></div>';
  return `<div class="row" data-tag="${esc(it.tag)}" data-run="${esc(r.name)}" data-kind="${kind}">
    <button class="${cls}" title="play">${sym}</button>
    <div class="rn">${esc(r.name)}</div>${wer}
    <div class="hy">${kind === 'gen' ? d.diff : ''}</div></div>`;
}
function render() {
  buildSide();
  const xs = visible();
  $('#count').textContent = `${xs.length} / ${DATA.items.length} items`;
  $('#main').innerHTML = xs.map(it => {
    const sp = spread(it);
    const canOrig = !!it.orig_audio, canOrc = !!it.oracle_audio;
    const o = it.oracle, g = it.orig;
    return `<div class="item" data-tag="${esc(it.tag)}">
      <div class="hd"><span class="tag">${esc(it.tag)}</span>
        <span class="ref">${esc(it.ref)}</span>
        ${it.trusted ? '' : `<span class="badge" title="audit_transcripts class; excluded from the run WER">ref ${esc(it.ref_class)}</span>`}
        ${o ? `<span class="badge orc" title="the clip's own codes through the same ASR: the codec+ASR floor">oracle ${o.wer.toFixed(1)}%</span>` : ''}
        ${sp > 0.01 ? `<span class="spread">spread ${sp.toFixed(1)} pp</span>` : ''}</div>
      ${canOrig ? `<div class="refrow" data-tag="${esc(it.tag)}" data-kind="orig">
        <button class="play">▶</button><div class="rn">original</div>
        <div class="wer">${g ? g.wer.toFixed(1) + '%' : ''}</div>
        <div class="hy muted">${g ? g.diff : 'real recording'}</div></div>` : ''}
      ${canOrc ? `<div class="refrow" data-tag="${esc(it.tag)}" data-kind="oracle">
        <button class="play">▶</button><div class="rn">oracle</div>
        <div class="wer">${o ? o.wer.toFixed(1) + '%' : ''}</div>
        <div class="hy muted">${o ? o.diff : "the clip's own stage-1 codes (codec floor)"}</div></div>` : ''}
      ${selectedRuns().filter(r => it.runs[r.name]).map(r => rowHTML(it, r, 'gen')).join('')}
    </div>`;
  }).join('');
  document.querySelectorAll('.row,.refrow').forEach(el => {
    el.querySelector('.play').onclick = () => play(el.dataset.tag, el.dataset.run || el.dataset.kind, el.dataset.kind);
  });
}
function itemOf(tag) { return DATA.items.find(i => i.tag === tag); }
function src(tag, run, kind) {
  if (kind === 'orig' || kind === 'oracle') {
    const it = itemOf(tag) || {};
    const r = kind === 'orig' ? it.orig_audio : it.oracle_audio;
    return `../${r || DATA.runs[0].name}/${tag}_${kind}.wav`;
  }
  return `../${run}/${tag}_gen.wav`;
}
function paint(tag, run, kind, on) {
  document.querySelectorAll('.row,.refrow').forEach(el => {
    const same = el.dataset.tag === tag &&
      (kind === 'gen' ? el.dataset.run === run && el.dataset.kind === 'gen'
                      : el.dataset.kind === kind);
    const b = el.querySelector('.play');
    if (!b) return;
    b.textContent = (same && on) ? '❚❚' : '▶';
    b.classList.toggle('on', same && on);
  });
}
function play(tag, run, kind) {
  const au = $('#au');
  const same = state.item === tag && state.run === run && state.mode === kind;
  state.item = tag; state.run = run; state.mode = kind;
  $('#now').textContent = `${tag} · ${kind === 'gen' ? run : kind}`;
  if (same && au.src && !au.paused) { au.pause(); return; }
  if (same && au.src && au.paused && au.currentTime > 0) {
    au.play().catch(() => {}); return;
  }
  au.src = src(tag, run, kind);
  au.currentTime = 0;
  au.play().catch(() => {});
}
$('#au').onplay = () => paint(state.item, state.run, state.mode, true);
$('#au').onpause = () => paint(state.item, state.run, state.mode, false);
function moveItem(dir) {
  const xs = visible(); if (!xs.length) return;
  let i = xs.findIndex(x => x.tag === state.item);
  i = (i < 0) ? 0 : Math.max(0, Math.min(xs.length - 1, i + dir));
  const it = xs[i];
  const runs = selectedRuns().filter(r => it.runs[r.name]);
  const r = runs.find(x => x.name === state.run) || runs[0];
  if (!r) return;
  play(it.tag, r.name, 'gen');
  document.querySelector(`.item[data-tag="${CSS.escape(it.tag)}"]`)
    ?.scrollIntoView({block: 'center', behavior: 'smooth'});
}
function moveRun(dir) {
  const runs = selectedRuns(); if (!runs.length) return;
  let i = runs.findIndex(r => r.name === state.run);
  i = (i < 0) ? 0 : (i + dir + runs.length) % runs.length;
  if (state.item) play(state.item, runs[i].name, 'gen');
}
$('#au').onended = () => { if ($('#loop').checked) $('#au').play().catch(() => {}); };
$('#q').oninput = e => { state.q = e.target.value; render(); };
$('#dis').onchange = e => { state.onlyDis = e.target.checked; save(); render(); };
$('#sort').onchange = e => { state.sort = e.target.value; save(); render(); };
$('#minw').onchange = e => { state.minW = +e.target.value; save(); render(); };
document.addEventListener('keydown', e => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
  if (e.code === 'Space') { e.preventDefault();
    const au = $('#au'); if (!au.src) return; au.paused ? au.play() : au.pause(); }
  else if (e.key === 'ArrowDown') { e.preventDefault(); moveItem(1); }
  else if (e.key === 'ArrowUp') { e.preventDefault(); moveItem(-1); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); moveRun(1); }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); moveRun(-1); }
  else if (e.key === 'r') { const au = $('#au'); au.currentTime = 0; au.play(); }
  else if (e.key === 'o') { if (state.item) play(state.item, 'orig', 'orig'); }
  else if (e.key === 'k') { if (state.item) play(state.item, 'oracle', 'oracle'); }
});
$('#sort').value = state.sort; $('#dis').checked = state.onlyDis;
$('#minw').value = state.minW;
render();
</script></body></html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
