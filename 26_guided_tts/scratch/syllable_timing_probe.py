#!/usr/bin/env python
"""Is the within-word timing the mean path produces actually right?

The plan allocates phone frames *uniformly* inside each word
(``plan.py``: ``phone_dur = _allocate(4*word_dur, ones)``), so a word's internal
syllable timing is not represented at all -- only the word's start, duration and
level are.  This probe measures, per reference word:

* how much within-word envelope structure the **oracle** (true codes) has,
  i.e. how much the uniform plan is throwing away (grows with syllables),
* whether the generated envelope matches the oracle's inside the word
  (Pearson r of the 100 Hz energy envelope over the plan's word span),
* the best lag between the two envelopes (a crude "is the energy in the right
  place" measure).

Run against several `--save-audio` dirs (mean / refine / full).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shared  # noqa: E402,F401
from audio_utils import log_mel_db  # noqa: E402
from dataset_plan import PlanDataset  # noqa: E402
from stage2_wer import (item_basename, load_references,  # noqa: E402
                        pick_indices, resolve_source_filelists)

_PUNCT = re.compile(r"[^a-z0-9' ]+")
_VOWEL = re.compile(r"[AEIOU].*\d$|^[AEIOU]$")


def norm_words(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    text = _PUNCT.sub(" ", text)
    return [w for w in text.split() if w]


def syllables(word: str, g2p) -> int:
    try:
        ph = g2p(word)
    except Exception:  # noqa: BLE001
        return 1
    return max(1, sum(1 for p in ph if _VOWEL.match(p)))


def envelope(wav: np.ndarray, sr: int) -> np.ndarray:
    """100 Hz frame energy in dB relative to the clip's median speech frame."""
    m = log_mel_db(wav, sr)
    e = 10.0 * np.log10(np.mean(10.0 ** (m / 10.0), axis=0).clip(min=1e-10))
    ref = np.median(e) + 1e-6
    return e - ref


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


def best_lag(a: np.ndarray, b: np.ndarray, max_lag: int = 20):
    """Lag (frames, +ve = gen late) maximising correlation, and r there."""
    best, best_l = corr(a, b), 0
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            aa, bb = a[-lag:], b[:len(b) + lag]
        elif lag > 0:
            aa, bb = a[:len(a) - lag], b[lag:]
        else:
            aa, bb = a, b
        if len(aa) < 6:
            continue
        r = corr(aa, bb)
        if r > best:
            best, best_l = r, lag
    return best_l, best


def bucket(n: int):
    for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 99)):
        if lo <= n <= hi:
            return (lo, hi)
    return (7, 99)


def blabel(b):
    lo, hi = b
    if lo == hi:
        return str(lo)
    return f"{lo}+" if hi == 99 else f"{lo}-{hi}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="samples/<run> dirs with manifest")
    ap.add_argument("--num-items", type=int, default=120)
    ap.add_argument("--min-frames", type=int, default=8,
                    help="skip words shorter than this (100 Hz frames)")
    args = ap.parse_args()

    from g2p_en import G2p
    g2p = G2p()

    ds = PlanDataset("data/genshin_plus_extras/val_stage2.txt", max_frames=None,
                     train=False, cache_dir="plans", require_cache=True)
    refs = load_references(resolve_source_filelists(None))
    avail = [i for i in range(len(ds))
             if item_basename(str(ds.items[i]["phone"])) in refs]
    pick = pick_indices(avail, args.num_items)

    # tag -> dataset index, and per-index word spans + syllables
    words: dict[str, list[tuple[int, int, int, str]]] = {}
    for idx in pick:
        item = ds[idx]
        path = str(item["phone"])
        ref = refs[item_basename(path)]
        rw = norm_words(ref)
        nw = int(np.asarray(item["word_start"]).size)
        if len(rw) != nw:
            print(f"skip {idx}: {len(rw)} ref words vs {nw} plan words")
            continue
        tag = f"{int(item['index']):05d}_{Path(item_basename(path)).stem}"
        ws = np.asarray(item["word_start"]).tolist()
        wd = np.asarray(item["word_dur"]).tolist()
        words[tag] = [(int(s), int(d), syllables(w, g2p), w)
                      for s, d, w in zip(ws, wd, rw)]
    print(f"{len(words)} items with word spans")

    for d in args.dirs:
        d = Path(d)
        items = {}
        with (d / "manifest.jsonl").open() as f:
            for line in f:
                line = line.strip()
                if line:
                    it = json.loads(line)
                    items[it["tag"]] = it
        tags = [t for t in words if t in items]
        sr = None
        per_bucket = defaultdict(list)
        mod = defaultdict(list)
        for tag in tags:
            gen_p = d / f"{tag}_gen.wav"
            orc_p = d / f"{tag}_oracle.wav"
            if not (gen_p.exists() and orc_p.exists()):
                continue
            gw, sr = sf.read(gen_p)
            ow, _ = sf.read(orc_p)
            ge = envelope(gw, sr)
            oe = envelope(ow, sr)
            n = min(len(ge), len(oe))
            for s, dur, syl, w in words[tag]:
                a, b = 4 * s, min(4 * (s + dur), n)
                if b - a < args.min_frames:
                    continue
                ga, oa = ge[a:b], oe[a:b]
                bkt = bucket(syl)
                per_bucket[bkt].append((corr(ga, oa), *best_lag(ga, oa)))
                mod[bkt].append(float(np.std(oa)))
        print(f"\n== {d.name}  ({len(tags)} items, sr {sr})")
        print("syll   N    env r (med)  |lag| med   lag p90   oracle env std")
        for bkt in sorted(per_bucket):
            rows = np.array(per_bucket[bkt], dtype=float)
            r = np.median(rows[:, 0])
            lags = rows[:, 1]
            alag = np.median(np.abs(lags))
            p90 = np.percentile(np.abs(lags), 90)
            print(f"{blabel(bkt):5s} {len(rows):5d}   {r:8.3f}   "
                  f"{alag:9.1f}  {p90:8.1f}   {np.median(mod[bkt]):6.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
