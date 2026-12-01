#!/usr/bin/env python
"""Paired per-item WER comparison between two saved manifests.

The corpus-level WER in ``eval_renderer.py`` mixes items and hides whether a
change is uniform.  This matches manifests by tag, scores each item with
``stage2_wer.wer_per_item`` (the same aligner the compare page uses), and
bootstrap-resamples the *difference* in per-item error rate.

Usage (from ``26_guided_tts``)::

    python scratch/paired_wer.py \
        v18_ctc=samples/v18_ctc_mean/manifest.jsonl \
        v19=samples/v19_mean/manifest.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "25_transformer"))

from stage2_wer import wer_per_item  # noqa: E402


def load(path: str) -> dict[str, dict]:
    rows = {}
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if line:
                it = json.loads(line)
                rows[it["tag"]] = it
    return rows


def item_rate(err: dict) -> float:
    w = max(err["words"], 1)
    return (err["sub"] + err["ins"] + err["del"]) / w


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifests", nargs="+", help="name=path/to/manifest.jsonl")
    ap.add_argument("--baseline", default=None,
                    help="name to diff against (default: first)")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs = {}
    for spec in args.manifests:
        name, path = spec.split("=", 1)
        runs[name] = load(path)
    names = list(runs)
    common = sorted(set.intersection(*(set(r) for r in runs.values())))
    if not common:
        print("no overlapping tags")
        return 1
    base_name = args.baseline or names[0]
    if base_name not in runs:
        print(f"unknown baseline {base_name!r} (have {names})")
        return 1

    rates: dict[str, list[float]] = {n: [] for n in names}
    errs: dict[str, list[dict]] = {n: [] for n in names}
    for tag in common:
        ref = runs[base_name][tag]["ref"]
        for n in names:
            e = wer_per_item([(ref, runs[n][tag]["hyp"])])[0]
            errs[n].append(e)
            rates[n].append(item_rate(e))

    print(f"{len(common)} paired items")
    print(f"{'run':12s} {'WER':>7s} {'S':>6s} {'D':>6s} {'I':>6s}")
    for n in names:
        s = sum(e["sub"] for e in errs[n])
        d = sum(e["del"] for e in errs[n])
        i = sum(e["ins"] for e in errs[n])
        w = sum(e["words"] for e in errs[n])
        print(f"{n:12s} {100.0 * (s + d + i) / max(w, 1):6.2f}% "
              f"{s:6d} {d:6d} {i:6d}")

    rng = random.Random(args.seed)
    n = len(common)
    for name in names:
        if name == base_name:
            continue
        diffs = [rates[name][k] - rates[base_name][k] for k in range(n)]
        mean = sum(diffs) / n
        boots = []
        for _ in range(args.iters):
            boots.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
        boots.sort()
        lo = boots[int(0.025 * args.iters)]
        hi = boots[int(0.975 * args.iters)]
        wins = sum(1 for d in diffs if d < -1e-9)
        losses = sum(1 for d in diffs if d > 1e-9)
        print(f"\n{name} - {base_name}: {100.0 * mean:+.2f} pp "
              f"95% CI [{100.0 * lo:+.2f}, {100.0 * hi:+.2f}]  "
              f"better {wins}, worse {losses}, tie {n - wins - losses}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
