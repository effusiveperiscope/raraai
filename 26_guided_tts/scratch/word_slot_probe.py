#!/usr/bin/env python
"""Is the failure word *length* or phone-slot *resolution*?

Buckets the same ref words as ``word_error_by_syllable.py`` by

* phones in the word (from the plan's ``phone_word``), and
* mean phone slot = ``4 * word_dur / n_phones`` (100 Hz frames -> ms),

and reports ASR word error for orig (floor), oracle (codec floor), mean and the
masked decodes.  If the error tracks slot length rather than phone count, the
problem is that the plan's *uniform* within-word phone split gives the L1 mean
too few frames per phone to resolve a consonant/vowel, not word length per se.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shared  # noqa: E402,F401
from dataset_plan import PlanDataset  # noqa: E402
from stage2_wer import (item_basename, load_references, pick_indices,  # noqa: E402
                        resolve_source_filelists)

_PUNCT = re.compile(r"[^a-z0-9' ]+")


def norm_words(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    return [w for w in _PUNCT.sub(" ", text).split() if w]


def align_idx(ref: list[str], hyp: list[str]) -> dict[int, str]:
    sm = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
    out: dict[int, str] = {}
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for k in range(i1, i2):
                out[k] = "C"
        elif op == "replace":
            for k in range(i1, i2):
                out[k] = "S"
        elif op == "delete":
            for k in range(i1, i2):
                out[k] = "D"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifests", nargs="+", help="name=path/manifest.jsonl")
    ap.add_argument("--num-items", type=int, default=120)
    ap.add_argument("--cache-dir", default="plans")
    args = ap.parse_args()

    ds = PlanDataset("data/genshin_plus_extras/val_stage2.txt", max_frames=None,
                     train=False, cache_dir=args.cache_dir, require_cache=True)
    refs = load_references(resolve_source_filelists(None))
    # The eval's index pick depends on its audited avail list, so do not
    # re-pick here: build metadata for every cached item and intersect with the
    # manifests by tag.
    avail = [i for i in range(len(ds))
             if item_basename(str(ds.items[i]["phone"])) in refs]

    # tag -> per-word (n_phones, slot_ms)
    meta: dict[str, list[tuple[int, float]]] = {}
    for idx in avail:
        item = ds[idx]
        path = str(item["phone"])
        ref = refs[item_basename(path)]
        rw = norm_words(ref)
        pw = np.asarray(item["phone_word"])
        ws = np.asarray(item["word_start"])
        wd = np.asarray(item["word_dur"])
        nw = ws.size
        if len(rw) != nw:
            continue
        counts = np.bincount(pw, minlength=nw)
        tag = f"{int(item['index']):05d}_{Path(item_basename(path)).stem}"
        meta[tag] = [(int(counts[w]), 40.0 * float(wd[w]) / max(int(counts[w]), 1))
                     for w in range(nw)]
    print(f"{len(meta)} items with plan word metadata")

    conds = {}
    for spec in args.manifests:
        name, path = spec.split("=", 1)
        rows = {}
        with Path(path).open() as f:
            for line in f:
                line = line.strip()
                if line:
                    it = json.loads(line)
                    rows[it["tag"]] = it
        conds[name] = rows

    tags = sorted(set(meta).intersection(*(set(v) for v in conds.values())))
    labels: dict[str, dict[str, dict[int, str]]] = {}
    for name, rows in conds.items():
        per = {}
        for tag in tags:
            ref = norm_words(rows[tag]["ref"])
            hyp = norm_words(rows[tag]["hyp"])
            per[tag] = align_idx(ref, hyp)
        labels[name] = per

    def report(keyfn, edges, title):
        print(f"\n{title}")
        hdr = f"{'bucket':12s} " + "".join(f"{n:>16s}" for n in conds)
        print(hdr)
        for lo, hi in edges:
            label = f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10 ** 9 else f"{lo}+")
            agg = {n: [0, 0, 0] for n in conds}
            for tag in tags:
                for w, (np_, slot) in enumerate(meta[tag]):
                    v = keyfn(np_, slot)
                    if not (lo <= v <= hi):
                        continue
                    for n in conds:
                        lab = labels[n][tag].get(w)
                        if lab is None:
                            continue
                        agg[n][0] += 1
                        agg[n][1] += int(lab != "C")
                        agg[n][2] += int(lab == "D")
            cells = "".join(
                f"{100.0 * agg[n][1] / max(agg[n][0], 1):9.1f}%"
                f"{100.0 * agg[n][2] / max(agg[n][0], 1):6.1f}%"
                for n in conds)
            print(f"{label:12s} {cells}   (n={agg[next(iter(conds))][0]})")

    report(lambda p, s: p, [(1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 9),
                            (10, 10 ** 9)], "word error (del%) by phones in the word")
    report(lambda p, s: s, [(0, 39), (40, 59), (60, 79), (80, 119),
                            (120, 10 ** 9)],
           "word error (del%) by mean phone slot (ms)")
    if "mean" in conds and "orig" in conds:
        print("\nwhere the mean's errors live (by plan token slot):")
        agg = {}
        tot_n = tot_e = 0
        for lo, hi in [(0, 39), (40, 59), (60, 79), (80, 119),
                       (120, 10 ** 9)]:
            n = e = e_orig = e_orc = 0
            for tag in tags:
                for w, (np_, slot) in enumerate(meta[tag]):
                    if not (lo <= slot <= hi):
                        continue
                    lm = labels["mean"][tag].get(w)
                    if lm is None:
                        continue
                    n += 1
                    e += int(lm != "C")
                    lo_ = labels["orig"][tag].get(w, "C")
                    e_orig += int(lo_ != "C")
                    if "oracle" in labels:
                        oc = labels["oracle"][tag].get(w, "C")
                        e_orc += int(oc != "C")
            agg[(lo, hi)] = (n, e, e_orig, e_orc)
            tot_n += n
            tot_e += e
        print("slot          N    %words  mean WER  orig WER  excess  %errors")
        for (lo, hi), (n, e, eo, eorc) in agg.items():
            label = f"{lo}" if hi >= 10 ** 9 else f"{lo}-{hi}"
            print(f"{label:10s} {n:5d}   {100.0 * n / tot_n:5.1f}%   "
                  f"{100.0 * e / max(n, 1):7.1f}%  "
                  f"{100.0 * eo / max(n, 1):7.1f}%  "
                  f"{100.0 * (e - eo) / max(n, 1):6.1f}%  "
                  f"{100.0 * e / max(tot_e, 1):6.1f}%")
    report(lambda p, s: s if p >= 4 else -1,
           [(0, 39), (40, 59), (60, 79), (80, 10 ** 9)],
           "word error (del%) by slot (ms) for words with >= 4 phones")
    report(lambda p, s: s if p <= 2 else -1,
           [(0, 39), (40, 59), (60, 79), (80, 10 ** 9)],
           "word error (del%) by slot (ms) for words with <= 2 phones")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
