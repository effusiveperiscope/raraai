"""Build ``samples/diag_books/index.html`` -- code-substitution listening test.

Each card is one clip.  The variants isolate where an artefact comes from:

* ``gen``                     -- v21 refine, everything generated
* ``gen_spec_oracle_pitch``   -- generated spec codes, ground-truth pitch
* ``oracle_spec_gen_pitch``   -- ground-truth spec, generated pitch
* ``gen_coarse_oracle_fine``  -- generated books 0-3, oracle books 4-7
* ``oracle_coarse_gen_fine``  -- oracle books 0-3, generated books 4-7
* ``oracle``                  -- all ground-truth codes (codec floor)
* ``orig``                    -- the real recording

The web page uses one shared player per card, so A/B is a single click (or the
number keys 1-7).  Rebuild with::

    python scratch/build_diag_books_page.py
    python -m http.server 8010 --directory samples
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
S = ROOT / "samples"

VARIANTS = [
    ("gen", "v21 refine (all generated)"),
    ("gen_spec_oracle_pitch", "gen spec + oracle pitch"),
    ("oracle_spec_gen_pitch", "oracle spec + gen pitch"),
    ("gen_coarse_oracle_fine", "gen books 0-3 + oracle 4-7"),
    ("oracle_coarse_gen_fine", "oracle books 0-3 + gen 4-7"),
    ("oracle", "oracle (all GT codes)"),
    ("orig", "original recording"),
]

FALLBACK_SOURCES = ["v21_mean", "v20_mean", "v20_refine", "v19_mean"]


def load_refs() -> dict[str, str]:
    refs: dict[str, str] = {}
    for man in S.glob("*/manifest.jsonl"):
        try:
            for line in man.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                tag = row.get("tag")
                if tag and tag not in refs and row.get("ref"):
                    refs[tag] = row["ref"]
        except (OSError, json.JSONDecodeError):
            continue
    return refs


def ensure_sidecars(out_dir: Path, tags: list[str]) -> None:
    """Copy orig/oracle audio next to the variants when it lives elsewhere."""
    for tag in tags:
        for kind in ("orig", "oracle"):
            dst = out_dir / f"{tag}_{kind}.wav"
            if dst.exists():
                continue
            for src_dir in FALLBACK_SOURCES:
                src = S / src_dir / f"{tag}_{kind}.wav"
                if src.exists():
                    shutil.copyfile(src, dst)
                    break


def build(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    tags = sorted({p.name[: -len("_gen.wav")] for p in out_dir.glob("*_gen.wav")})
    if not tags:
        print(f"no *_gen.wav in {out_dir}; run the diagnostic first")
        return 1
    ensure_sidecars(out_dir, tags)
    refs = load_refs()

    items = []
    for tag in tags:
        runs = []
        for key, label in VARIANTS:
            path = out_dir / f"{tag}_{key}.wav"
            if path.exists():
                runs.append({"key": key, "label": label, "file": path.name})
        items.append({
            "tag": tag,
            "title": tag.split("_", 1)[1].replace("_English", ""),
            "ref": refs.get(tag, ""),
            "runs": runs,
        })

    payload = json.dumps({"items": items}, ensure_ascii=False, separators=(",", ":"))
    page = TEMPLATE.replace("__DATA__", payload)
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {out_dir / 'index.html'} ({len(items)} items)")
    for it in items:
        print(f"  {it['tag']}: {len(it['runs'])} variants")
    return 0


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>guided-tts code-substitution test</title>
<style>
:root{--bg:#111417;--panel:#181d22;--line:#2a323a;--fg:#d9e1e8;--dim:#8b98a5;
      --accent:#5aa9e6;--good:#4caf7d;--warn:#d6a24a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 ui-sans-serif,system-ui,sans-serif}
header{padding:18px 22px;border-bottom:1px solid var(--line)}
h1{margin:0 0 4px;font-size:18px;font-weight:650}
.sub{color:var(--dim);font-size:12.5px;max-width:1000px}
main{padding:16px 22px 60px;max-width:1100px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:14px 0}
.meta{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;margin-bottom:4px}
.tag{font-family:ui-monospace,monospace;color:var(--dim);font-size:12px}
.ref{color:var(--fg);margin:2px 0 10px;font-size:13.5px}
.row{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px}
button{background:#20272e;color:var(--fg);border:1px solid var(--line);border-radius:7px;
       padding:6px 9px;font:12px/1.2 inherit;cursor:pointer;text-align:left}
button:hover{border-color:#3b4652}
button.on{background:#24425a;border-color:var(--accent)}
button .n{color:var(--dim);margin-right:5px}
audio{width:100%;height:36px;margin-top:2px}
.note{color:var(--dim);font-size:12px;margin-top:10px}
kbd{background:#20272e;border:1px solid var(--line);border-radius:4px;padding:0 4px;font-size:11px}
details{margin-top:10px;color:var(--dim);font-size:12px}
</style></head><body>
<header>
<h1>Code-substitution listening test</h1>
<div class="sub">
  One player per clip. Click a variant (or press <kbd>1</kbd>-<kbd>7</kbd>, <kbd>space</kbd> to play/pause).
  <b>gen</b> = v21 refine. The substitutions ask whether the artefact comes from the generated pitch,
  the coarse spec books (0-3), or the fine spec books (4-7). <b>oracle</b> is the codec floor.
</div>
</header>
<main id="app"></main>
<script>
const DATA = __DATA__;
const state = {items: DATA.items};
const esc = s => s.replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function card(it, ci){
  const runs = it.runs.map((r, i) => `<button data-i="${ci}" data-r="${i}" class="${i?'':'on'}" title="${esc(r.label)}"><span class="n">${i+1}</span>${esc(r.label)}</button>`).join('');
  return `<section class="card" data-card="${ci}">
    <div class="meta"><span class="tag">${esc(it.tag)}</span></div>
    <div class="ref">${esc(it.ref || '')}</div>
    <div class="row">${runs}</div>
    <audio controls preload="none" src="${it.runs[0].file}"></audio>
  </section>`;
}
document.getElementById('app').innerHTML = state.items.map(card).join('');
function select(cardEl, runIdx, play=true){
  const ci = +cardEl.dataset.card, it = state.items[ci];
  const au = cardEl.querySelector('audio');
  const btn = cardEl.querySelectorAll('button')[runIdx];
  cardEl.querySelectorAll('button').forEach(b => b.classList.remove('on'));
  btn.classList.add('on');
  const wasPlaying = !au.paused;
  au.src = it.runs[runIdx].file;
  au.load();
  if (play && (wasPlaying || true)) au.play().catch(()=>{});
}
document.querySelectorAll('.card').forEach(el => {
  el.querySelectorAll('button').forEach(b => b.onclick = () => select(el, +b.dataset.r));
});
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  const cards = [...document.querySelectorAll('.card')];
  const active = document.activeElement?.closest?.('.card');
  const card = active || cards.find(c => !c.querySelector('audio').paused) || cards[0];
  if (!card) return;
  if (e.key === ' ') { const a=card.querySelector('audio'); a.paused?a.play():a.pause(); e.preventDefault(); return; }
  if (/^[1-7]$/.test(e.key)) { const i=+e.key-1; if (i < card.querySelectorAll('button').length) select(card, i); }
});
</script>
</body></html>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(S / "diag_books"))
    args = ap.parse_args()
    return build(Path(args.dir))


if __name__ == "__main__":
    raise SystemExit(main())
