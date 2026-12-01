#!/usr/bin/env python
"""wav2vec2 CTC forced alignment (the stage whisperx uses) for word timings.

`Qwen/Qwen3-ForcedAligner-0.6B` emits word starts on an 80 ms grid and collides
~5 % of adjacent words (clamped to a 40 ms slot); see AGENTS.md.  This script
aligns the *source audio* to the transcript with
`torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H` + `functional.forced_align`
(20 ms frames) and can rewrite a clip's `.cond` word fields.

    # acoustic consistency report, no writes
    python scratch/realign_words.py --check --limit 100

    # rewrite the word fields of the eval clips and build a plan cache
    python scratch/realign_words.py --write --run v18_mean \
        --cache-out plans_ctc --backup /tmp/cond_backup
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "25_transformer"))

import shared  # noqa: E402,F401
from audio_utils import log_mel_db, original_wave  # noqa: E402
from dataset_plan import PlanDataset  # noqa: E402
from plan import PlanError  # noqa: E402
from stage2_wer import (item_basename, load_references,  # noqa: E402
                        resolve_source_filelists)

_BUNDLE = None


def _load():
    global _BUNDLE
    if _BUNDLE is None:
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        model = bundle.get_model()
        if torch.cuda.is_available():
            model = model.cuda()
        model.eval()
        labels = bundle.get_labels()
        _BUNDLE = (model, labels, {c: i for i, c in enumerate(labels)})
    return _BUNDLE


def _targets(text, ch2id):
    s = text.upper().replace("\u2019", "'")
    s = re.sub(r"[^A-Z' ]+", " ", s)
    out = []
    for w in s.split():
        out += [ch2id[c] for c in w if c in ch2id] + [ch2id["|"]]
    return out


@torch.no_grad()
def align_words(wav16: np.ndarray, text: str):
    """Return ``[(start_s, end_s, word_text)]`` at 20 ms resolution."""
    model, labels, ch2id = _load()
    dev = next(model.parameters()).device
    x = torch.from_numpy(np.asarray(wav16, dtype=np.float32)).unsqueeze(0).to(dev)
    logits, _ = model(x)
    log_probs = torch.log_softmax(logits, dim=-1)
    tt = _targets(text, ch2id)
    if not tt:
        return []
    # CTC needs at least one frame per target plus a blank between repeats.
    repeats = sum(1 for a, b in zip(tt, tt[1:]) if a == b)
    if log_probs.shape[1] < len(tt) + repeats:
        return []
    tgt = torch.tensor([tt], dtype=torch.long, device=dev)
    try:
        aligned, scores = torchaudio.functional.forced_align(
            log_probs, tgt, blank=0)
    except RuntimeError:
        return []
    spans = torchaudio.functional.merge_tokens(aligned[0], scores[0].exp())
    words, cur, chars = [], None, []
    for tok, sp in zip(tt, spans):
        if labels[tok] == "|":
            if cur is not None:
                words.append((cur[0], cur[1], "".join(chars)))
                cur, chars = None, []
        else:
            if cur is None:
                cur = [sp.start, sp.end]
            else:
                cur[1] = sp.end
            chars.append(labels[tok])
    if cur is not None:
        words.append((cur[0], cur[1], "".join(chars)))
    hop = 0.02
    return [(s * hop, (e + 1) * hop, w) for s, e, w in words]


def _norm(w: str) -> str:
    return re.sub(r"[^a-z0-9']+", "", w.lower())


def transfer_words(ctc_words, transcript: str, n_word: int):
    """Map CTC word spans onto the plan's word indices when counts differ.

    The plan's word list is the phonemizer's; the transcript's whitespace words
    almost always match it (93 %), while the CTC aligner's tokenisation differs
    on contractions/numbers.  Match CTC -> whitespace words with difflib, assign
    the matched spans, and interpolate the unmatched indices in the gaps.
    Returns ``[(start, end)] * n_word`` or ``None`` when the whitespace count
    does not match the plan's.
    """
    tw = transcript.split()
    if len(tw) != n_word or not ctc_words:
        return None
    a = [_norm(w) for w in tw]
    b = [_norm(w) for _, _, w in ctc_words]
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    starts = [None] * n_word
    ends = [None] * n_word
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
            for k in range(i2 - i1):
                st, en, _ = ctc_words[j1 + k]
                starts[i1 + k], ends[i1 + k] = st, en
    if all(v is not None for v in starts):
        return list(zip(starts, ends))
    known = [i for i in range(n_word) if starts[i] is not None]
    if not known:
        return None
    # interpolate the gaps between matched words by character length
    for i in range(n_word):
        if starts[i] is not None:
            continue
        prev = max((k for k in known if k < i), default=None)
        nxt = min((k for k in known if k > i), default=None)
        lo = ends[prev] if prev is not None else 0.0
        hi = starts[nxt] if nxt is not None else (ends[prev] if prev is not None
                                                 else 0.0)
        if nxt is None and prev is not None:
            hi = lo + 0.1
        if prev is None and nxt is not None:
            lo = max(0.0, hi - 0.1)
        span = list(range((prev + 1) if prev is not None else 0,
                          (nxt if nxt is not None else n_word)))
        weights = [max(1, len(tw[k])) for k in span]
        tot = sum(weights)
        pos = lo
        for k, wt in zip(span, weights):
            dur = (hi - lo) * wt / tot
            starts[k], ends[k] = pos, pos + dur
            pos += dur
    return list(zip(starts, ends))


def resample16(wav, sr=48000):
    x = torch.from_numpy(np.asarray(wav, dtype=np.float32))
    if int(sr) != 16000:
        x = torchaudio.functional.resample(x, int(sr), 16000)
    return x.numpy()


def load_audio(item):
    w = original_wave(str(item["phone"]))
    if isinstance(w, tuple):
        w = w[0]
    return w


def speech_metrics(wav, sr, spans):
    """Acoustic sanity of a word-span list.

    Returns ``(dead_frac, internal_gap_frac, coverage)``:
    fraction of words with <20 % speech frames, fraction with an internal
    silence run >= 80 ms, and the fraction of speech frames not covered by any
    word span.
    """
    m = log_mel_db(wav, sr)
    e = 10.0 * np.log10(np.mean(10.0 ** (m / 10.0), axis=0).clip(min=1e-10))
    thr = float(np.percentile(e, 90)) - 35.0
    sp = e > thr
    covered = np.zeros(len(e), dtype=bool)
    dead = gaps = 0
    for s, t in spans:
        i0, i1 = int(s * 100), min(int(t * 100), len(e))
        if i1 <= i0:
            dead += 1
            continue
        seg = sp[i0:i1]
        covered[i0:i1] = True
        if seg.mean() < 0.2:
            dead += 1
        # internal silence runs, ignoring 2 frames at each edge
        sm = ~seg
        run = 0
        found = False
        for k in range(2, len(sm) - 2):
            if sm[k]:
                run += 1
                if run >= 8:
                    found = True
            else:
                run = 0
        gaps += int(found)
    cov = float(sp[~covered].sum() / max(sp.sum(), 1))
    return dead / max(len(spans), 1), gaps / max(len(spans), 1), cov


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--filelist", default="data/genshin_plus_extras/"
                    "val_stage2.txt")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--stride", type=int, default=50)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--all", action="store_true",
                    help="every item in --filelist (no 120-clip selection)")
    ap.add_argument("--run", default="v18_mean",
                    help="samples/<run> whose manifest tags select the clips")
    ap.add_argument("--cache-out", default="plans_ctc")
    ap.add_argument("--only-missing", action="store_true",
                    help="only clips that do NOT have a sidecar (probe/patch)")
    ap.add_argument("--resume", action="store_true",
                    help="skip clips that already have a word_timing sidecar")
    args = ap.parse_args()

    ds = PlanDataset(args.filelist, max_frames=None, train=False,
                     cache_dir="plans", require_cache=False)
    refs = load_references(resolve_source_filelists(None))

    picks = []
    if args.all:
        picks = list(range(len(ds)))
        print(f"{len(picks)} filelist clips")
    elif args.write:
        man = ROOT / "samples" / args.run / "manifest.jsonl"
        tags = [json.loads(l)["tag"] for l in man.open() if l.strip()]
        stems = {t.split("_", 1)[1] for t in tags}
        for i in range(len(ds)):
            base = item_basename(str(ds.items[i]["phone"]))
            if Path(base).stem in stems:
                picks.append(i)
        print(f"{len(picks)} manifest clips")
    else:
        for i in range(0, len(ds), args.stride):
            picks.append(i)
            if len(picks) >= args.limit:
                break
        print(f"{len(picks)} sampled clips")

    if args.write:
        cache = ROOT / args.cache_out
        cache.mkdir(parents=True, exist_ok=True)

    n_ok = n_used = n_plan_skip = 0
    qwen_dead = ctc_dead = 0.0
    qwen_gap = ctc_gap = 0.0
    qwen_cov = ctc_cov = 0.0
    n_metrics = 0
    patched = []
    for n_seen, i in enumerate(picks, 1):
        if n_seen % 500 == 0:
            print(f"  {n_seen}/{len(picks)} aligned", flush=True)
        try:
            it = ds[i]
        except PlanError:
            n_plan_skip += 1
            continue
        base = item_basename(str(it["phone"]))
        if base not in refs:
            continue
        sidecar_probe = Path(str(it["phone"]).replace(
            ".phone_ids", ".word_timing.json"))
        if args.resume and sidecar_probe.exists():
            continue
        if args.only_missing and sidecar_probe.exists():
            continue
        w48 = load_audio(it)
        if w48 is None:
            continue
        w16 = resample16(w48)
        words = align_words(w16, refs[base])
        if len(words) < 2:
            continue
        cond_path = Path(str(it["phone"]).replace(".phone_ids", ".cond"))
        if not cond_path.exists():
            continue
        cond = torch.load(cond_path, map_location="cpu", weights_only=False)
        ws = np.asarray(cond.get("word_start_f"))
        n_word = int(ws.size)
        n_ok += int(len(words) == n_word)

        if args.check and n_metrics < args.limit:
            q_spans = [(float(s) * 0.04, float(s + d) * 0.04)
                       for s, d in zip(ws, cond.get("word_slot_f"))]
            c_spans = [(s, e) for s, e, _ in words]
            qd, qg, qc = speech_metrics(w48, 48000, q_spans)
            cd, cg, cc = speech_metrics(w48, 48000, c_spans)
            qwen_dead += qd; qwen_gap += qg; qwen_cov += qc
            ctc_dead += cd; ctc_gap += cg; ctc_cov += cc
            n_metrics += 1

        mapped = None
        if args.write and len(words) != n_word:
            mapped = transfer_words(words, refs[base], n_word)
        if args.write and (len(words) == n_word or mapped is not None):
            T = int(it["n_frames"])
            pairs = [(s, e) for s, e, _ in words] if mapped is None else mapped
            starts = np.rint(np.array([s for s, _ in pairs]) * 25.0).astype(int)
            ends = np.rint(np.array([e for _, e in pairs]) * 25.0).astype(int)
            starts = np.clip(starts, 0, T)
            starts = np.maximum.accumulate(starts)
            nxt = np.append(starts[1:], T)
            ends = np.clip(ends, starts, nxt)
            ends = np.maximum.accumulate(ends)
            sidecar = cond_path.with_name(
                cond_path.name.replace(".cond", ".word_timing.json"))
            sidecar.write_text(json.dumps({
                "version": 1, "aligner": "wav2vec2-base-960h",
                "n_word": n_word,
                "start_f": [int(v) for v in starts],
                "end_f": [int(v) for v in ends],
            }))
            # Invalidate the shared cache entry: its plan was derived from the
            # old timing.  A later load rebuilds it from the sidecar.
            from dataset_plan import cache_path as _cache_path
            old = _cache_path(str(ROOT / "plans"), str(it["phone"]))
            if old.exists() and ROOT / args.cache_out != ROOT / "plans":
                old.unlink()
            patched.append((i, it))
            n_used += 1

    total = len(picks)
    print(f"word-count match {n_ok}/{total} ({100 * n_ok / max(total, 1):.1f}%)")
    if args.check and n_metrics:
        print(f"acoustic check on {n_metrics} clips (dead / internal-gap / "
              f"uncovered speech):")
        print(f"  qwen  {100 * qwen_dead / n_metrics:5.1f}%  "
              f"{100 * qwen_gap / n_metrics:5.1f}%  "
              f"{100 * qwen_cov / n_metrics:5.1f}%")
        print(f"  ctc   {100 * ctc_dead / n_metrics:5.1f}%  "
              f"{100 * ctc_gap / n_metrics:5.1f}%  "
              f"{100 * ctc_cov / n_metrics:5.1f}%")
    if args.write:
        print(f"wrote {n_used} word_timing sidecars; rebuilding plan cache "
              f"-> {args.cache_out}")
        from plan import load_plan, save_plan_cache
        from dataset_plan import cache_path
        n_copy = 0
        for i in picks:
            item = ds.items[i]
            try:
                plan = load_plan(str(item["phone"]), with_spec=True,
                                 speaker=int(item["sid"]))
                save_plan_cache(plan, cache_path(str(ROOT / args.cache_out),
                                                 str(item["phone"])))
            except PlanError:
                src = cache_path(str(ROOT / "plans"), str(item["phone"]))
                dst = cache_path(str(ROOT / args.cache_out),
                                 str(item["phone"]))
                if src.exists() and not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    n_copy += 1
        print(f"  plan failures {n_plan_skip}; old cache copied {n_copy}")
        print(f"done: eval with --cache-dir {args.cache_out} --require-cache")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
