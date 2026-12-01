#!/usr/bin/env python
"""Blockwise (coarse-to-fine) decoding of the masked head, zero training.

The parallel decode in ``GuidedRenderer.refine_codes`` fills every frame's
least-confident tokens simultaneously, so a frame with temporal context
(``--mask-temporal`` / ``--mask-temporal-attn``) always sees *half-filled
neighbours*.  This script decodes **blocks of frames in order**: block k is
resolved while blocks < k are final and blocks > k are still fully masked, which
is the regime a temporal head would actually be useful in.

It is deliberately standalone -- it calls ``model.mask_logits`` itself rather
than editing ``renderer.py`` -- so it can run next to a training/eval chain.

    python scratch/blockwise_decode.py --checkpoint checkpoints/renderer_v24_temporal/best.ckpt \
        --cache-dir plans_ctc_val --num-items 120 --modes brute_blockwise
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import shared  # noqa: E402,F401
from dataset_plan import PlanDataset, collate_plans  # noqa: E402
from audio_utils import codes_to_audio  # noqa: E402
from eval_renderer import MODEL_KEYS, load_model  # noqa: E402
from renderer import (N_PITCH_BOOKS, N_SPEC_BOOKS, PITCH_SIZE, SPEC_SIZE,  # noqa: E402
                      dense_frame_neighbors)
from stage2_wer import (  # noqa: E402
    Asr, apply_wer_reference_audit, item_basename, load_references, load_sid_map,
    map_sids, pick_indices, resolve_source_filelists, to_16k, wer_summary)


def _pick(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    probs = logits.softmax(-1)
    return probs.max(-1)


@torch.no_grad()
def decode(model, out, lengths, mode: str, steps: int = 8, block: int = 20,
           frac: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``spec (B,T,8)``, ``pitch (B,T,2)``.

    ``mode``:
      ``parallel_full``  refine_codes(frac=1.0) -- the reference decode.
      ``block_full``     start fully masked, resolve blocks left to right.
      ``block_refine``   start from the deterministic codes with the
                         least-confident ``frac`` masked, then block-resolve.
    """
    hidden, zq = out["hidden"], out["zq_pred"]
    B, T = hidden.shape[:2]
    lengths = torch.as_tensor(lengths, device=hidden.device)
    valid = (torch.arange(T, device=hidden.device).view(1, T) < lengths.view(-1, 1))
    if mode.startswith("parallel"):
        sp, pc = model.refine_codes(hidden, zq, out["spec_logits"],
                                    out["pitch_logits"], steps=steps, frac=frac,
                                    schedule="cosine", lengths=lengths.tolist())
        return sp, pc.permute(0, 2, 1)   # (B,T,8), (B,T,2)

    # deterministic base
    base_s = out["spec_logits"].reshape(B, T, N_SPEC_BOOKS, SPEC_SIZE).argmax(-1)
    base_p = torch.stack([lg.argmax(-1) for lg in out["pitch_logits"]], -1)
    conf = torch.cat(
        [out["spec_logits"].reshape(B, T, N_SPEC_BOOKS, SPEC_SIZE).softmax(-1).max(-1).values]
        + [lg.softmax(-1).max(-1).values.unsqueeze(-1) for lg in out["pitch_logits"]],
        dim=-1)
    codes_s, codes_p = base_s.clone(), base_p.clone()
    if mode == "block_full":
        rem = torch.ones(B, T, 10, dtype=torch.bool, device=hidden.device)
    else:                                     # block_refine
        n = int(round(frac * 10))
        thr = conf.kthvalue(max(1, n), dim=-1, keepdim=True).values
        rem = conf <= thr
    rem = rem & valid.unsqueeze(-1)

    nb = None
    if getattr(model.mask_head, "temporal", False):
        nb = dense_frame_neighbors(lengths.tolist(), T, device=hidden.device)
    n_blocks = max(1, (T + block - 1) // block)
    for k in range(n_blocks):
        lo, hi = k * block, min((k + 1) * block, T)
        # two confidence rounds per block: cheap, and leaves the block's own
        # labels to be revised once before moving on
        for rnd in range(2):
            sl, pl = model.mask_logits(hidden, zq, codes_s, codes_p, rem,
                                       neighbors=nb, frame_mask=valid)
            cs, cp, pconf = [], [], []
            for b in range(N_SPEC_BOOKS):
                c, idx = _pick(sl[b])
                cs.append(idx)
                pconf.append(c.unsqueeze(-1))
            for b in range(N_PITCH_BOOKS):
                c, idx = _pick(pl[b])
                cp.append(idx)
                pconf.append(c.unsqueeze(-1))
            new_s, new_p = torch.stack(cs, -1), torch.stack(cp, -1)
            conf_all = torch.cat(pconf, -1).masked_fill(~rem, float("-inf"))
            tgt = (torch.full((B, T, 1), float(min(10, 5 + 5 * rnd)),
                              device=hidden.device))
            frac_in = (rnd + 1) / 2.0
            want = (rem.sum(-1, keepdim=True).float() * frac_in).ceil().long()
            sel = torch.zeros_like(rem)
            for b in range(B):
                m = torch.zeros(hi - lo, 10, dtype=torch.bool, device=hidden.device)
                n_fill = int(want[b, lo].item())
                if n_fill > 0:
                    order = conf_all[b, lo:hi].sort(-1, descending=True).indices
                    rank = torch.arange(10, device=hidden.device).view(1, 10)
                    take = (rank < min(n_fill, 10)).expand(order.shape)
                    m.scatter_(-1, order, take)
                sel[b, lo:hi] = m
            sel = sel & rem
            codes_s = torch.where(sel[..., :N_SPEC_BOOKS], new_s, codes_s)
            codes_p = torch.where(sel[..., N_SPEC_BOOKS:], new_p, codes_p)
            rem = rem & ~sel
    return codes_s, codes_p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--filelist", default="data/genshin_plus_extras/val_stage2.txt")
    ap.add_argument("--cache-dir", default="plans_ctc_val")
    ap.add_argument("--num-items", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--block", type=int, default=20, help="frames per block")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--modes", nargs="+",
                    default=["parallel_full", "block_full", "block_refine"])
    ap.add_argument("--asr-model", default="Qwen/Qwen3-ASR-0.6B")
    ap.add_argument("--sid-map", default="speaker_map_genshin.json")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0, help="smoke test on N items")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ds = PlanDataset(args.filelist, max_frames=None, train=False,
                     cache_dir=args.cache_dir, require_cache=True)
    refs = load_references(resolve_source_filelists(None))
    refs = apply_wer_reference_audit(refs, "data/genshin_plus_extras/"
                                     "wer_references_clean.json", mode="drop")
    avail = [i for i in range(len(ds))
             if item_basename(str(ds.items[i]["phone"])) in refs]
    n = args.limit or args.num_items
    sub = Subset(ds, pick_indices(avail, n))
    loader = DataLoader(sub, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_plans)
    model, step = load_model(args.checkpoint, args.device)
    net_g, cfg = shared.build_stage1(device=args.device)
    sr = int(cfg.data.sampling_rate)
    sid_map = load_sid_map(args.sid_map)
    asr = Asr(args.asr_model, args.device, "English")

    rows: dict[str, list] = {m: [] for m in args.modes}
    for batch in loader:
        batch = {k: (v.to(args.device) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        with torch.no_grad():
            out = model(**{k: batch[k] for k in MODEL_KEYS}, pitch_targets=None,
                        temperature=0.0, top_k=0)
        sids = torch.tensor(map_sids(batch["sid"].tolist(), sid_map),
                            dtype=torch.long, device=args.device)
        lengths = batch["lengths"].tolist()
        tags = [item_basename(str(p)) for p in batch["paths"]]
        for mode in args.modes:
            sp, pc = decode(model, out, lengths, mode, steps=args.steps,
                            block=args.block)
            codes = torch.cat([sp.permute(0, 2, 1), pc.permute(0, 2, 1)], dim=1)
            wavs = codes_to_audio(net_g, codes, sids, lengths=lengths)
            hyps = asr.transcribe(to_16k(wavs, sr))
            for tag, hyp in zip(tags, hyps):
                rows[mode].append((refs[tag], hyp))
            print(f"  {mode}: {len(rows[mode])}/{len(sub)}", flush=True)

    out = {}
    for mode, pairs in rows.items():
        s = wer_summary(pairs)
        out[mode] = s
        print(f"{mode:16s} WER {100 * s['wer']:5.2f}%  S{s['sub']} D{s['del']} "
              f"I{s['ins']}  (n={s['n']})")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
