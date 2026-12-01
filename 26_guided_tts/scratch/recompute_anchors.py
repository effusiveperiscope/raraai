#!/usr/bin/env python
"""Recompute a clip's per-word pitch anchors for its CTC word spans.

The `word_timing.json` sidecar changes the *word spans*, but the `.cond`'s
`pitch_anchors_*` were fitted to the old (Qwen) spans.  The anchors are stored
as ``(position, semitones)`` inside the word, so stretching them over a new span
keeps the shape but samples the wrong audio: measured over 25 val clips, the
plan's pitch contour matches the source at corr 0.80 with Qwen spans and 0.65
with the CTC spans.  This script refits the anchors from the clip's 100 Hz
``.f0`` track (the same track `hints/build.py` uses, verified to reproduce the
stored anchors exactly on 5 clips), and writes them into the sidecar:

    "register_st": ..., "pitch_anchors_st": [[...]], "pitch_anchors_pos": [[...]],
    "pitch_anchor_n": [...]

`plan.py` prefers these when it applies sidecar timing, so `.cond` stays
untouched.

Usage (from ``26_guided_tts``)::

    python scratch/recompute_anchors.py --filelist data/genshin_plus_extras/val_stage2.txt --dry-run
    python scratch/recompute_anchors.py --all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "25_transformer"))
import shared  # noqa: E402,F401
from dataset_plan import PlanDataset, f0_path  # noqa: E402
from features import _mean_bins  # noqa: E402
from hints.levels import DEFAULT_PITCH_ANCHORS, detect_pitch_anchors  # noqa: E402


def anchors_for(f0: np.ndarray, starts: np.ndarray, slot_end: int,
                n_anchor: int):
    """``(register_st, st[n, A], pos[n, A], n[n])`` for start-to-start spans."""
    W = int(starts.size)
    st = np.zeros((W, n_anchor), dtype=np.float32)
    pos = np.zeros((W, n_anchor), dtype=np.float32)
    cnt = np.zeros(W, dtype=np.int32)
    means = np.zeros(W, dtype=np.float64)
    spans = []
    for w in range(W):
        s = int(starts[w])
        e = int(starts[w + 1]) if w + 1 < W else int(slot_end)
        e = max(e, s + 1)
        spans.append((s, e))
        seg = f0[4 * s:4 * e]
        seg = seg[seg > 0]
        if seg.size:
            means[w] = float(np.mean(seg))
    voiced = means > 0
    ref = float(np.median(means[voiced])) if voiced.any() else 0.0
    register = 12.0 * np.log2(ref / 100.0) if ref > 0 else float("nan")
    if ref <= 0:
        return register, st, pos, cnt
    for w, (s, e) in enumerate(spans):
        contour = f0[4 * s:4 * e]
        cc = _mean_bins(contour, max(1, e - s))
        v, p, n = detect_pitch_anchors(cc, ref, max_anchors=n_anchor)
        st[w], pos[w], cnt[w] = v, p, n
    return register, st, pos, cnt


def plan_pitch_corr(plan, f0: np.ndarray) -> float:
    hz = 100.0 * np.exp2((plan.register_st + plan.pitch_st) / 12.0)
    hz = np.where(plan.voiced, hz, 0.0)
    n = min(hz.size, f0.size)
    m = (hz[:n] > 0) & (f0[:n] > 0)
    if m.sum() < 50:
        return float("nan")
    return float(np.corrcoef(np.log2(hz[:n][m]), np.log2(f0[:n][m]))[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--filelist", default="data/genshin_plus_extras/"
                                         "val_stage2.txt")
    ap.add_argument("--all", action="store_true",
                    help="every item in --filelist (default: first 25)")
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--anchors", type=int, default=DEFAULT_PITCH_ANCHORS)
    ap.add_argument("--dry-run", action="store_true",
                    help="only report the plan-vs-source f0 gain (val probe)")
    ap.add_argument("--cache-dir", default="plans_ctc")
    args = ap.parse_args()

    ds = PlanDataset(args.filelist, max_frames=None, train=False,
                     cache_dir=args.cache_dir, require_cache=False,
                     verbose=False)
    import plan as P

    idx = list(range(len(ds))) if args.all else list(range(min(args.limit,
                                                               len(ds))))
    n_done = n_skip = 0
    corr_old: list[float] = []
    corr_new: list[float] = []
    for k, i in enumerate(idx, 1):
        if k % 1000 == 0:
            print(f"  {k}/{len(idx)}", flush=True)
        it = ds.items[i]
        side = Path(str(it["phone"]).replace(".phone_ids",
                                             ".word_timing.json"))
        if not side.exists():
            n_skip += 1
            continue
        fp = f0_path(it["codes"])
        if fp is None:
            n_skip += 1
            continue
        meta = json.loads(side.read_text())
        starts = np.asarray(meta["start_f"], dtype=np.int64)
        # The clip's code-frame count does not depend on word timing, so take it
        # from the (possibly stale) plan cache and avoid two torch loads/clip.
        T = _n_frames(it)
        if T <= 0:
            n_skip += 1
            continue
        f0 = torch.load(fp, map_location="cpu",
                        weights_only=False).float().reshape(-1).numpy()
        register, st, pos, cnt = anchors_for(f0, starts, T, args.anchors)

        if args.dry_run:
            old = P.load_plan(str(it["phone"]), with_spec=False,
                              speaker=int(it["sid"]))
            corr_old.append(plan_pitch_corr(old, f0))
            meta_new = dict(meta)
            meta_new.update({
                "register_st": float(register),
                "pitch_anchors_st": st.tolist(),
                "pitch_anchors_pos": pos.tolist(),
                "pitch_anchor_n": cnt.tolist(),
            })
            new = _plan_with_meta(it, meta_new)
            corr_new.append(plan_pitch_corr(new, f0))
            continue

        meta.update({
            "register_st": float(register),
            "pitch_anchors_st": st.tolist(),
            "pitch_anchors_pos": pos.tolist(),
            "pitch_anchor_n": cnt.tolist(),
        })
        side.write_text(json.dumps(meta))
        n_done += 1

    if args.dry_run:
        a = np.array(corr_old, dtype=float)
        b = np.array(corr_new, dtype=float)
        m = np.isfinite(a) & np.isfinite(b)
        print(f"{int(m.sum())} clips: plan-vs-source f0 corr "
              f"old {np.median(a[m]):.3f} -> new {np.median(b[m]):.3f} "
              f"(better in {int(np.sum(b[m] > a[m]))}/{int(m.sum())})")
    else:
        print(f"wrote anchors into {n_done} sidecars ({n_skip} skipped)")
    return 0


def _n_frames(item) -> int:
    from dataset_plan import cache_path
    c = cache_path(ROOT / "plans_ctc", item["phone"])
    if c.exists():
        try:
            with np.load(c) as z:
                return int(z["n_frames"])
        except Exception:
            pass
    try:
        return int(torch.load(item["codes"], map_location="cpu",
                              weights_only=False).shape[1])
    except Exception:
        return 0


def _plan_with_meta(item, meta: dict):
    """Build the plan the way ``load_plan`` would, with an in-memory sidecar."""
    import plan as P
    from dataset_plan import _load
    phone_ids = _load(Path(str(item["phone"]))).long().reshape(-1).numpy()
    cond = torch.load(str(item["phone"]).replace(".phone_ids", ".cond"),
                      map_location="cpu", weights_only=False)
    n = int(torch.load(str(item["codes"]), map_location="cpu",
                       weights_only=False).shape[1])
    cond = dict(cond)
    starts = np.asarray(meta["start_f"], dtype=np.int64)
    if starts.size == int(np.asarray(cond["word_start_f"]).size):
        cond["word_start_f"] = torch.from_numpy(starts.astype(np.int32))
        cond["pitch_anchors_st"] = np.asarray(meta["pitch_anchors_st"],
                                              dtype=np.float32)
        cond["pitch_anchors_pos"] = np.asarray(meta["pitch_anchors_pos"],
                                               dtype=np.float32)
        cond["pitch_anchor_n"] = np.asarray(meta["pitch_anchor_n"],
                                            dtype=np.int64)
        cond["pitch_anchors_source"] = "word_timing"
        cond["register_st"] = np.asarray([float(meta["register_st"])],
                                         dtype=np.float32)
    return P.plan_from_cond(cond, phone_ids, n, spec=None, speaker=-1)


if __name__ == "__main__":
    raise SystemExit(main())
