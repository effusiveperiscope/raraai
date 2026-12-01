#!/usr/bin/env python
"""Within-word acoustic fidelity vs. the mean phone slot the plan allocates.

For every reference word in the eval subset this compares the generated
envelope with the **oracle** (the clip's own codes) inside the plan's word span:

* Pearson r of the 100 Hz energy envelope,
* best lag (10 ms frames; +ve = generated energy late),
* generated word level relative to the oracle (dB, clip-normalised),

bucketed by syllables and by the plan's mean phone slot ``4*word_dur/n_phones``.
The plan splits a word's frames *uniformly* across its phones
(``plan.py``: ``phone_dur = _allocate(4*word_dur, ones)``), so a short slot is
where the plan gives the renderer the least within-word timing information.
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
from stage2_wer import (item_basename, load_references, pick_indices,  # noqa: E402
                        resolve_source_filelists)

_PUNCT = re.compile(r"[^a-z0-9' ]+")


def norm_words(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    return [w for w in _PUNCT.sub(" ", text).split() if w]


def envelope(wav: np.ndarray, sr: int) -> np.ndarray:
    m = log_mel_db(wav, sr)
    e = 10.0 * np.log10(np.mean(10.0 ** (m / 10.0), axis=0).clip(min=1e-10))
    return e - (np.median(e) + 1e-6)


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


def best_lag(a, b, max_lag=20):
    best, bl = corr(a, b), 0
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
            best, bl = r, lag
    return bl, best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--num-items", type=int, default=120)
    ap.add_argument("--min-frames", type=int, default=8)
    args = ap.parse_args()

    ds = PlanDataset("data/genshin_plus_extras/val_stage2.txt", max_frames=None,
                     train=False, cache_dir="plans", require_cache=True)
    refs = load_references(resolve_source_filelists(None))
    avail = [i for i in range(len(ds))
             if item_basename(str(ds.items[i]["phone"])) in refs]
    pick = pick_indices(avail, args.num_items)

    words = {}
    for idx in pick:
        item = ds[idx]
        path = str(item["phone"])
        rw = norm_words(refs[item_basename(path)])
        ws = np.asarray(item["word_start"])
        wd = np.asarray(item["word_dur"])
        pw = np.asarray(item["phone_word"])
        if len(rw) != ws.size:
            continue
        counts = np.bincount(pw, minlength=ws.size)
        tag = f"{int(item['index']):05d}_{Path(item_basename(path)).stem}"
        words[tag] = [(int(ws[w]), int(wd[w]), int(counts[w]))
                      for w in range(ws.size)]
    print(f"{len(words)} items", flush=True)

    syl_edges = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 99)]
    slot_edges = [(0, 39), (40, 59), (60, 79), (80, 119), (120, 10 ** 9)]

    for spec in args.dirs:
        d = Path(spec)
        items = {}
        with (d / "manifest.jsonl").open() as f:
            for line in f:
                line = line.strip()
                if line:
                    it = json.loads(line)
                    items[it["tag"]] = it
        tags = [t for t in words if t in items]
        by_syl = defaultdict(list)
        by_slot = defaultdict(list)
        for tag in tags:
            gp, op = d / f"{tag}_gen.wav", d / f"{tag}_oracle.wav"
            if not (gp.exists() and op.exists()):
                continue
            gw, sr = sf.read(gp)
            ow, _ = sf.read(op)
            ge, oe = envelope(gw, sr), envelope(ow, sr)
            gm, om = log_mel_db(gw, sr), log_mel_db(ow, sr)
            n = min(len(ge), len(oe))
            for s, dur, nph in words[tag]:
                a, b = 4 * s, min(4 * (s + dur), n)
                if b - a < args.min_frames:
                    continue
                ga, oa = ge[a:b], oe[a:b]
                r = corr(ga, oa)
                lag, _ = best_lag(ga, oa)
                dlevel = float(ga.mean() - oa.mean())
                # spectral identity over the word: log-mel shape cosine
                gs = gm[:, a:b].mean(1)
                os_ = om[:, a:b].mean(1)
                scos = float(
                    np.dot(gs - gs.mean(), os_ - os_.mean()) /
                    (np.linalg.norm(gs - gs.mean()) *
                     np.linalg.norm(os_ - os_.mean()) + 1e-9))
                # high-frequency ratio (4-8 kHz) in the waveform span
                x0 = int(a * sr / 100)
                x1 = max(x0 + 512, int(b * sr / 100))
                gseg = gw[x0:x1].astype(np.float64)
                oseg = ow[x0:x1].astype(np.float64)
                nf = min(len(gseg), len(oseg))
                if nf >= 512:
                    win = np.hanning(nf)
                    gp_ = np.abs(np.fft.rfft(gseg[:nf] * win)) ** 2
                    op_ = np.abs(np.fft.rfft(oseg[:nf] * win)) ** 2
                    f = np.fft.rfftfreq(nf, 1.0 / sr)
                    def hf(sig):
                        return sig[(f >= 4e3) & (f < 8e3)].sum() / \
                            (sig.sum() + 1e-12)
                    hfr = 10.0 * np.log10((hf(gp_) + 1e-9) / (hf(op_) + 1e-9))
                else:
                    hfr = 0.0
                n_syl = max(1, int(round(nph / 2.5)))
                bkt = next((e for e in syl_edges if e[0] <= n_syl <= e[1]),
                           (5, 99))
                by_syl[bkt].append((r, lag, dlevel, scos, hfr))
                slot = 40.0 * dur / max(nph, 1)
                bkt = next(e for e in slot_edges if e[0] <= slot <= e[1])
                by_slot[bkt].append((r, lag, dlevel, scos, hfr))

        def show(title, table, label_fn):
            print(f"\n== {d.name}  {title}")
            print("bucket      N   env r   |lag|  lvl dB   spec cos   HF 4-8k dB")
            for bkt in sorted(table):
                rows = np.array([x[:5] for x in table[bkt]], dtype=float)
                lags = rows[:, 1]
                print(f"{label_fn(bkt,bkt):10s} {len(rows):4d}  "
                      f"{np.median(rows[:, 0]):6.3f}  "
                      f"{np.median(np.abs(lags)):5.1f}  "
                      f"{np.median(rows[:, 2]):+7.2f}  "
                      f"{np.median(rows[:, 3]):8.3f}  "
                      f"{np.median(rows[:, 4]):+8.2f}")

        show("by syllables (n_phones/2.5)", by_syl,
             lambda b, _: f"{b[0]}" if b[0] == b[1] else f"{b[0]}+")
        show("by plan phone slot", by_slot,
             lambda b, _: f"{b[0]}" if b[1] >= 10 ** 9 else f"{b[0]}-{b[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
