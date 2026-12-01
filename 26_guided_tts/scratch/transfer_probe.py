#!/usr/bin/env python
"""How much sidecar coverage would a second ``transfer_words`` pass add?

The first training-corpus pass ran before ``transfer_words`` existed, so any
clip whose CTC tokenisation differed from the phonemizer's word count (by a
contraction, a number, a hyphen) got no sidecar even though the timing is
recoverable.  This samples clips *without* a sidecar, runs the CTC aligner and
the difflib transfer, and reports the recovery rate and the resulting span
sanity (no collisions, no absurd durations).

Usage (from ``26_guided_tts``)::

    python scratch/transfer_probe.py --filelist data/genshin_plus_extras/train_stage2.txt --n 200
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared  # noqa: E402,F401
from dataset_plan import PlanDataset  # noqa: E402
from plan import PlanError  # noqa: E402
from realign_words import (align_words, item_basename, load_audio,  # noqa: E402
                           resample16, transfer_words)
from stage2_wer import (load_references,  # noqa: E402
                        resolve_source_filelists)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--filelist", default="data/genshin_plus_extras/"
                                         "train_stage2.txt")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache-dir", default="plans")
    args = ap.parse_args()

    ds = PlanDataset(args.filelist, max_frames=None, train=False,
                     cache_dir=args.cache_dir, require_cache=False)
    refs = load_references(resolve_source_filelists(None))
    rng = random.Random(args.seed)

    have = []
    for i in range(len(ds)):
        phone = str(ds.items[i]["phone"])
        side = Path(phone.replace(".phone_ids", ".word_timing.json"))
        if side.exists() or item_basename(phone) not in refs:
            continue
        have.append(i)
    print(f"{len(have)} clips without a sidecar; sampling {args.n}")
    picks = rng.sample(have, min(args.n, len(have)))

    n_align = n_counts = n_transfer = n_fail = 0
    durs: list[float] = []
    collide = 0
    for k, i in enumerate(picks, 1):
        if k % 50 == 0:
            print(f"  {k}/{len(picks)}", flush=True)
        phone = str(ds.items[i]["phone"])
        cond = Path(phone.replace(".phone_ids", ".cond"))
        if not cond.exists():
            continue
        try:
            import torch
            n_word = int(torch.load(cond, map_location="cpu",
                                    weights_only=False)["word_start_f"].numel())
        except Exception:
            continue
        w48 = load_audio(ds.items[i])
        if w48 is None:
            continue
        text = refs[item_basename(phone)]
        words = align_words(resample16(w48), text)
        if len(words) < 2:
            n_fail += 1
            continue
        n_align += 1
        if len(words) == n_word:
            n_counts += 1
            pairs = [(s, e) for s, e, _ in words]
        else:
            mapped = transfer_words(words, text, n_word)
            if mapped is None:
                n_fail += 1
                continue
            n_transfer += 1
            pairs = mapped
        d = [e - s for s, e in pairs]
        durs.extend(d)
        starts = [s for s, _ in pairs]
        if any(b - a <= 0.001 for a, b in zip([0] + starts, starts)):
            collide += 1

    n = max(len(picks), 1)
    print(f"\nrecovered {n_align}/{len(picks)} aligned; "
          f"{n_counts} exact, {n_transfer} transferred, {n_fail} unmapped")
    if durs:
        durs.sort()
        print(f"word dur ms: median {1000 * statistics.median(durs):.0f}  "
              f"p1 {1000 * durs[int(0.01 * len(durs))]:.0f}  "
              f"p99 {1000 * durs[int(0.99 * len(durs))]:.0f}  "
              f"max {1000 * durs[-1]:.0f}")
        print(f"clips with non-increasing starts: {collide}/{n_align}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
