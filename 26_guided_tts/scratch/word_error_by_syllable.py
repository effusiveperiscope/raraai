#!/usr/bin/env python
"""Per-word ASR error vs. syllable count, and whether the mask refiner fixes
the words the mean path gets wrong.

Reads the ``manifest.jsonl`` written by ``eval_renderer.py --save-audio`` (it
stores ref + hyp per item), aligns reference words to hypothesis words with
``difflib``, and buckets each *reference* word by its syllable count (vowels in
the g2p_en phonemisation).  Reports, per decode condition:

* word error rate (S+D)/N per syllable bucket,
* deletion rate (the "word/syllable dropped" failure),
* the mean->refine / mean->full conditioning table.

The hypothesis under test: the plan allocates phone frames *uniformly* inside a
word (``plan.py``: ``phone_dur = _allocate(4*word_dur, ones)``), so long words
have no within-word timing structure to render, the mean L1 path drops or
smears them, and the mask head (no temporal context) cannot repair it.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g2p_en import G2p  # noqa: E402

_PUNCT = re.compile(r"[^a-z0-9' ]+")
_VOWEL = re.compile(r"[AEIOU].*\d$|^[AEIOU]$")
_G2P = None
_SYL: dict[str, int] = {}


def norm_words(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    text = _PUNCT.sub(" ", text)
    return [w for w in text.split() if w]


def syllables(word: str) -> int:
    global _G2P
    if word in _SYL:
        return _SYL[word]
    if _G2P is None:
        _G2P = G2p()
    try:
        ph = _G2P(word)
    except Exception:  # noqa: BLE001
        ph = []
    n = sum(1 for p in ph if _VOWEL.match(p))
    n = max(n, 1)
    _SYL[word] = n
    return n


def align(ref: list[str], hyp: list[str]):
    """Yield (ref_index, ref_word, label) with label in C/S/D."""
    sm = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                out.append((i1 + k, ref[i1 + k], "C"))
        elif op == "replace":
            for k in range(i1, i2):
                out.append((k, ref[k], "S"))
        elif op == "delete":
            for k in range(i1, i2):
                out.append((k, ref[k], "D"))
    return out


def load(manifest: Path):
    items = []
    with manifest.open() as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifests", nargs="+", help="name=path/to/manifest.jsonl")
    ap.add_argument("--min-syllables", type=int, default=1)
    args = ap.parse_args()

    conds = {}
    for spec in args.manifests:
        name, path = spec.split("=", 1)
        conds[name] = {it["tag"]: it for it in load(Path(path))}

    tags = sorted(set.intersection(*(set(v) for v in conds.values())))
    print(f"{len(tags)} common items, conditions: {', '.join(conds)}")

    # ref-word correctness per condition: tag -> list of (word, syl, label)
    corr: dict[str, dict[str, list[tuple[str, int, str]]]] = {}
    for name, items in conds.items():
        per_tag = {}
        for tag in tags:
            it = items[tag]
            ref = norm_words(it["ref"])
            hyp = norm_words(it["hyp"])
            per_tag[tag] = align(ref, hyp)
        corr[name] = per_tag

    # sanity: alignment-derived WER vs the reported one
    for name in conds:
        n_ref = n_err = 0
        for tag in tags:
            ref = norm_words(conds[name][tag]["ref"])
            n_ref += len(ref)
            n_err += sum(1 for _, _, lab in corr[name][tag] if lab != "C")
        print(f"{name:16s} alignment WER {100.0 * n_err / max(n_ref, 1):5.2f}%")

    buckets = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 99)]

    def bucket(n: int) -> tuple[int, int]:
        for lo, hi in buckets:
            if lo <= n <= hi:
                return lo, hi
        return buckets[-1]

    syl_cache: dict[str, int] = {}
    rows = {}
    for name, per_tag in corr.items():
        agg = defaultdict(lambda: [0, 0, 0])  # n, err, del
        for tag in tags:
            for _, word, lab in per_tag[tag]:
                s = syl_cache.setdefault(word, syllables(word))
                b = bucket(s)
                agg[b][0] += 1
                agg[b][1] += int(lab != "C")
                agg[b][2] += int(lab == "D")
        rows[name] = agg

    hdr = "syllables     " + "".join(f"{n:>22s}" for n in conds)
    print("\n" + hdr)
    print("               " + "".join(f"{'N':>7s}{'WER':>8s}{'del':>7s}"
                                    for _ in conds))
    for lo, hi in buckets:
        label = f"{lo}" if lo == hi else f"{lo}-{hi}" if hi < 99 else f"{lo}+"
        if hi == 99 and lo == 7:
            label = "7+"
        cells = []
        for name in conds:
            n, e, d = rows[name].get((lo, hi), [0, 0, 0])
            cells.append(f"{n:7d}{100.0 * e / max(n, 1):7.1f}%{100.0 * d / max(n, 1):6.1f}%")
        print(f"{label:12s}  " + "  ".join(f"{c}" for c in cells))

    # conditioning: given the mean path's label, what do the others do?
    if "mean" in conds and len(conds) > 1:
        print("\nconditioned on the mean path (ref words, by mean label):")
        for name in conds:
            if name == "mean":
                continue
            tab = defaultdict(lambda: [0, 0])
            for tag in tags:
                m = {i: lab for i, _, lab in corr["mean"][tag]}
                o = {i: lab for i, _, lab in corr[name][tag]}
                for i, lab in m.items():
                    tab[lab][0] += 1
                    tab[lab][1] += int(o.get(i, "D") != "C")
            print(f"  mean -> {name}")
            for lab, lbl in (("C", "mean correct"), ("S", "mean substituted"),
                             ("D", "mean deleted")):
                n, e = tab[lab]
                print(f"    {lbl:16s} n={n:5d}  error under {name}: "
                      f"{100.0 * e / max(n, 1):5.1f}%")

    # syllable-resolved conditioning: does the refiner fix long words?
    if "mean" in conds and len(conds) > 1:
        print("\nmean-wrong words, fixed by the other decodes (by syllables):")
        for name in conds:
            if name == "mean":
                continue
            tab = defaultdict(lambda: [0, 0])
            for tag in tags:
                m = {i: (w, lab) for i, w, lab in corr["mean"][tag]}
                o = {i: lab for i, _, lab in corr[name][tag]}
                for i, (w, lab) in m.items():
                    if lab == "C":
                        continue
                    s = syl_cache.setdefault(w, syllables(w))
                    b = bucket(s)
                    tab[b][0] += 1
                    tab[b][1] += int(o.get(i, "D") == "C")
            print(f"  {name}")
            for (lo, hi), (n, fixed) in sorted(tab.items()):
                label = f"{lo}" if lo == hi else (f"{lo}+" if hi == 99 else f"{lo}-{hi}")
                print(f"    {label:6s} n={n:5d}  fixed {100.0 * fixed / max(n, 1):5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
