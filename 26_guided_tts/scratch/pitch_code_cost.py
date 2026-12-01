#!/usr/bin/env python
"""How much f0 error do the *pitch tokens* cost? (gate for a `pq_aux` arm)

The v25 proposal in ``checks/2026-11-30_arch_and_ablation_proposal.md`` argues
that the 2 pitch books are still trained with a metric-blind 128-way CE, the
way the 8 spec books were before ``zq_aux``.  That is only worth a training run
if a wrong pitch code is expensive in f0.

Method: hold the spec codes fixed and swap the generated pitch codes for the
clip's true ones.  The difference between the two decoded f0 contours is then
exactly the error contributed by the pitch path (the vocoder is deterministic
given codes; stage-1 is stochastic in amplitude but the pitch decoder is not).

    python scratch/pitch_code_cost.py --num-items 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import shared  # noqa: E402,F401
from dataset_plan import PlanDataset, collate_plans  # noqa: E402
from audio_utils import codes_to_audio  # noqa: E402
from eval_renderer import MODEL_KEYS, load_model  # noqa: E402
from stage2_wer import (  # noqa: E402
    code_frame_samples, item_basename, load_references, load_sid_map,
    map_sids, pick_indices, resolve_source_filelists)


def cents(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = (a > 0) & (b > 0)
    out = np.full(a.shape, np.nan, dtype=np.float64)
    out[m] = 1200.0 * np.log2(np.maximum(a[m], 1e-3)
                              / np.maximum(b[m], 1e-3))
    return out


def corr(a: np.ndarray, b: np.ndarray) -> float:
    m = (a > 0) & (b > 0)
    if m.sum() < 8:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/renderer_v21_repair/best.ckpt")
    ap.add_argument("--filelist", default="data/genshin_plus_extras/val_stage2.txt")
    ap.add_argument("--cache-dir", default="plans_ctc_val")
    ap.add_argument("--require-cache", action="store_true")
    ap.add_argument("--num-items", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--sid-map", default="speaker_map_genshin.json")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ds = PlanDataset(args.filelist, max_frames=None, train=False,
                     cache_dir=args.cache_dir, require_cache=args.require_cache)
    refs = load_references(resolve_source_filelists(None))
    avail = [i for i in range(len(ds))
             if item_basename(str(ds.items[i]["phone"])) in refs]
    sub = Subset(ds, pick_indices(avail, args.num_items))
    loader = DataLoader(sub, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_plans)

    model, _ = load_model(args.checkpoint, args.device)
    net_g, _cfg = shared.build_stage1(device=args.device)
    codebooks = [l.codebook.detach()
                 for l in net_g.codec.quantizer.codebook.layers]
    if model.mask_head is not None or getattr(model, "zq_codebook_sum", False):
        model.set_spec_codebooks(codebooks)
    sid_map = load_sid_map(args.sid_map)

    # accumulators
    acc = {k: [] for k in ("pitch_only", "gt_vs_gen", "gt_vs_pitchtrue",
                           "plan_vs_gen", "plan_vs_pitchtrue")}
    b0_ok = b1_ok = b0c = b1c = 0
    for batch in loader:
        batch = {k: (v.to(args.device) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        with torch.no_grad():
            out = model(**{k: batch[k] for k in MODEL_KEYS},
                        pitch_targets=None, temperature=0.0, top_k=0)
        spec = out["spec_logits"].argmax(-1).permute(0, 2, 1)     # (B,8,T)
        pitch_gen = out["pitch_codes"]                            # (B,2,T)
        pitch_true = batch["pitch_codes"]
        sids = torch.tensor(map_sids(batch["sid"].tolist(), sid_map),
                            dtype=torch.long, device=args.device)
        lengths = batch["lengths"].tolist()
        B, T = spec.shape[0], spec.shape[-1]
        m = batch["frame_mask"]
        b0_ok += int(((pitch_gen[:, 0] == pitch_true[:, 0]) & m).sum())
        b1_ok += int(((pitch_gen[:, 1] == pitch_true[:, 1]) & m).sum())
        b0c += int(m.sum()); b1c += int(m.sum())

        c_gen = torch.cat([spec, pitch_gen], dim=1)
        c_ptr = torch.cat([spec, pitch_true], dim=1)
        _, f_gen = codes_to_audio(net_g, c_gen, sids, lengths=lengths,
                                  return_f0=True)
        _, f_ptr = codes_to_audio(net_g, c_ptr, sids, lengths=lengths,
                                  return_f0=True)
        for i in range(B):
            n = int(lengths[i])
            g = np.asarray(f_gen[i])[: 4 * n]
            p = np.asarray(f_ptr[i])[: 4 * n]
            gt = batch["f0"][i].cpu().numpy().reshape(-1)[: 4 * n]
            plan = batch["frame_feats"][i, :n, 0].cpu().numpy()
            plan_hz = 100.0 * 2.0 ** (plan / 12.0)
            plan_hz = np.repeat(plan_hz, 4)
            c = cents(g, p)
            if np.isfinite(c).any():
                acc["pitch_only"].append(np.nanmedian(np.abs(c)))
            acc["gt_vs_gen"].append(corr(gt, g))
            acc["gt_vs_pitchtrue"].append(corr(gt, p))
            acc["plan_vs_gen"].append(corr(plan_hz, g))
            acc["plan_vs_pitchtrue"].append(corr(plan_hz, p))

    print(f"items {len(acc['gt_vs_gen'])}")
    print(f"pitch book exact: b0 {b0_ok / max(b0c,1):.3f}  "
          f"b1 {b1_ok / max(b1c,1):.3f}")
    med = np.nanmedian(acc["pitch_only"])
    print(f"f0 cost of the generated pitch tokens alone (median |cents|): "
          f"{med:.1f}  (p10 {np.nanpercentile(acc['pitch_only'],10):.1f}, "
          f"p90 {np.nanpercentile(acc['pitch_only'],90):.1f})")
    for k in ("gt_vs_gen", "gt_vs_pitchtrue", "plan_vs_gen", "plan_vs_pitchtrue"):
        print(f"{k:20s} corr {np.nanmedian(acc[k]):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
