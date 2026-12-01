#!/usr/bin/env python
"""What bounds the mask head: the mean anchor, the backbone, or the head?

Loads a v15 (residual-conditioned) checkpoint and evaluates the masked-token CE
under ablations of the *conditioning*, with the same fixed mask:

* ``normal``   [h, zq_pred, rem]
* ``zq=0``     [h, 0, 0]        -- no mean anchor at all
* ``zq wrong`` [h, zq_other, rem_other]  -- another clip's mean (shuffled)
* ``h=0``      [0, zq_pred, rem] -- no backbone features

If ``zq=0`` / ``zq wrong`` match ``normal``, the mean adds nothing and the head
is running off the backbone.  If ``h=0`` matches, the mean is doing all the
work.  Run on CPU (no GPU while training is using it).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shared  # noqa: E402,F401
from dataset_plan import PlanDataset, collate_plans  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402
import eval_renderer as ev  # noqa: E402
from stage2_wer import item_basename, load_references, resolve_source_filelists  # noqa: E402
from renderer import SPEC_SIZE, N_SPEC_BOOKS, PITCH_SIZE  # noqa: E402

MASK_BOOKS = [0, 2, 4, 6, 8]  # the fixed validation pattern (k=5)


def masked_ce(spec_logits, pitch_logits, spec_codes, pitch_codes, mask, lengths):
    """CE on masked tokens only, plus per-book accuracy, valid frames only.

    ``spec_codes``/``pitch_codes`` are ``(B,T,8)/(B,T,2)`` like
    ``refine_codes``.
    """
    ce, n = 0.0, 0
    acc_spec = {b: [0, 0] for b in range(N_SPEC_BOOKS)}
    B, T = spec_codes.shape[:2]
    for i in range(B):
        L = int(lengths[i])
        for b, logit_b in enumerate(spec_logits):
            if not mask[b]:
                continue
            logit = logit_b[i, :L]
            tgt = spec_codes[i, :L, b]
            ce += F.cross_entropy(logit, tgt, reduction="sum").item()
            acc_spec[b][0] += int((logit.argmax(-1) == tgt).sum())
            acc_spec[b][1] += L
            n += L
        for j, logit_b in enumerate(pitch_logits):
            if not mask[N_SPEC_BOOKS + j]:
                continue
            logit = logit_b[i, :L]
            tgt = pitch_codes[i, :L, j]
            ce += F.cross_entropy(logit, tgt, reduction="sum").item()
            n += L
    return ce / max(n, 1), {b: a / max(c, 1) for b, (a, c) in acc_spec.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-items", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    ds = PlanDataset("data/genshin_plus_extras/val_stage2.txt", max_frames=None,
                     train=False, cache_dir="plans", require_cache=True)
    refs = load_references(resolve_source_filelists(None))
    avail = [i for i in range(len(ds))
             if item_basename(str(ds.items[i]["phone"])) in refs]
    sub = Subset(ds, ev.pick_indices(avail, args.num_items))
    loader = DataLoader(sub, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_plans)

    model, _ = ev.load_model(args.checkpoint, args.device)
    net_g, _ = shared.build_stage1(device=args.device)
    cbs = [l.codebook.detach()
           for l in net_g.codec.quantizer.codebook.layers]
    model.set_spec_codebooks(cbs)

    mask = torch.zeros(10, dtype=torch.bool)
    mask[MASK_BOOKS] = True
    results = {k: [0.0, 0] for k in ("normal", "zq=0", "zq other clip",
                                     "zq frame-shuf", "h=0")}
    accs = {k: {b: [0, 0] for b in range(N_SPEC_BOOKS)}
            for k in results}

    with torch.no_grad():
        for bi, batch in enumerate(loader):
            batch = {k: (v.to(args.device) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
            out = model(**{k: batch[k] for k in ev.MODEL_KEYS},
                        pitch_targets=None, temperature=0.0, top_k=0)
            h, zq = out["hidden"], out["zq_pred"]
            spec = batch["spec_codes"].permute(0, 2, 1)     # (B,T,8)
            pitch = batch["pitch_codes"].permute(0, 2, 1)   # (B,T,2)
            lengths = batch["lengths"]
            B, T = h.shape[:2]
            perm = torch.roll(torch.arange(B), 1)
            zq_shuf = torch.stack([
                zq[i][torch.randperm(zq.shape[1])] for i in range(B)])
            conds = {
                "normal": (h, zq),
                "zq=0": (h, torch.zeros_like(zq)),
                "zq other clip": (h, zq[perm]),
                "zq frame-shuf": (h, zq_shuf),
                "h=0": (torch.zeros_like(h), zq),
            }
            for name, (hh, zz) in conds.items():
                spec_logits, pitch_logits = model.mask_logits(
                    hh, zz, spec, pitch,
                    mask.expand(B, T, 10).to(args.device))
                ce, acc = masked_ce(spec_logits, pitch_logits, spec, pitch,
                                    mask, lengths)
                results[name][0] += ce * int(sum(int(x) for x in lengths))
                results[name][1] += int(sum(int(x) for x in lengths))
                for b in range(N_SPEC_BOOKS):
                    if b in MASK_BOOKS:
                        accs[name][b][0] += int(
                            acc[b] * int(sum(int(x) for x in lengths)))
                        accs[name][b][1] += int(sum(int(x) for x in lengths))

    print(f"checkpoint {args.checkpoint}")
    print(f"mask books {MASK_BOOKS}  (5 of 10, all spec)")
    print(f"{'cond':10s}  mask CE    b0 acc   b2 acc   b4 acc")
    for name in results:
        ce = results[name][0] / max(results[name][1], 1)
        b = [accs[name][x][0] / max(accs[name][x][1], 1) for x in (0, 2, 4)]
        print(f"{name:10s}  {ce:7.4f}   {b[0]:6.3f}   {b[1]:6.3f}   {b[2]:6.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
