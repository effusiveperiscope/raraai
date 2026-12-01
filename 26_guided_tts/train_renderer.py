"""Train the non-autoregressive plan renderer.

    python scratch/build_plan_cache.py \
        --filelists data/genshin_plus_extras/train_stage2.txt \
                    data/genshin_plus_extras/val_stage2.txt
    python train_renderer.py --epochs 40 --batch-size 16

The first command matters: without the cache the dataset has to read the
stage-1 ``.spec`` (0.5 MB/clip) for every plan.  ``--require-cache`` keeps a
run from silently falling back to that and crashing on a degenerate alignment.

What this optimises: masked code CE for the 8 spec and 2 pitch books, plus an
optional f0 L1 in semitones.  CE is a *training* signal only -- guidance is
judged later on plan adherence and WER, which this script does not compute (the
decode/eval path is deliberately separate so it can use the frozen stage-1
Generator and the ASR).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import shared
from dataset_plan import PlanDataset, collate_plans
from renderer import (GuidedRenderer, N_PITCH_BOOKS, N_SPEC_BOOKS, PITCH_SIZE,
                      SPEC_SIZE, renderer_loss, sample_codes,
                      valid_frame_neighbors)
from audio_utils import (codes_to_audio, original_wave, spec_figure,
                         zq_to_audio)
from stage2_wer import code_frame_samples, item_basename, load_sid_map, map_sids

ROOT = Path(__file__).resolve().parent
MODEL_KEYS = ("phone_ids", "phone_mask", "phone_index", "frame_feats", "sid",
              "frame_mask", "phone_word", "word_start", "word_dur",
              "phone_dur")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-filelist",
                    default="data/genshin_plus_extras/train_stage2.txt")
    ap.add_argument("--val-filelist",
                    default="data/genshin_plus_extras/val_stage2.txt")
    ap.add_argument("--cache-dir", default=str(ROOT / "plans"))
    ap.add_argument("--require-cache", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "renderer_v0"))
    ap.add_argument("--resume", default=None)

    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                    help="bf16 autocast on CUDA")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--max-frames", type=int, default=400,
                    help="word-aligned training window (code frames)")
    ap.add_argument("--val-max-frames", type=int, default=None,
                    help="0/None = full clip for validation")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--corpora", nargs="*", default=None,
                    help="restrict train/val to phone paths containing any of "
                         "these corpus directory names")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="stop after this many optimiser steps (smoke test)")

    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--phone-layers", type=int, default=4)
    ap.add_argument("--frame-layers", type=int, default=6)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--depth-ar-pitch", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--f0-aux", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--phone-aux", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="predict the plan's phone id per code frame")
    ap.add_argument("--phone-aux-weight", type=float, default=0.5)
    ap.add_argument("--zq-aux", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="continuous zq regression head (primary spec loss)")
    ap.add_argument("--zq-weight", type=float, default=1.0)
    ap.add_argument("--zq-dim", type=int, default=1024)
    ap.add_argument("--zq-codebook-sum", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="decode zq as the argmax codebook sum (always on the "
                         "RVQ lattice); L1 gradients go through the softmax")
    ap.add_argument("--zq-temp", type=float, default=1.0,
                    help="softmax temperature used only for the straight-"
                         "through gradient of --zq-codebook-sum")
    ap.add_argument("--zq-quant-cond", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="add a zero-initialised hint from the continuous zq "
                         "estimate to the spec logits (learned mean-conditioned "
                         "quantiser; CE trains the codes)")
    ap.add_argument("--spec-coarse-head", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="dedicated mean-conditioned residual head for spec "
                         "books 0/1 (vowel identity); books 2-7 unchanged")
    ap.add_argument("--mask-aux", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="masked generative head over the 10 code tokens per "
                         "frame (random masking + CE; refine at inference)")
    ap.add_argument("--mask-weight", type=float, default=0.5)
    ap.add_argument("--mask-p", type=float, default=0.5,
                    help="unused with mask_aux: training samples an exact count "
                         "k~U{1..10} per frame (kept for compatibility)")
    ap.add_argument("--mask-p-min", type=float, default=-1.0,
                    help="deprecated; see --mask-p")
    ap.add_argument("--mask-width", type=int, default=384)
    ap.add_argument("--mask-layers", type=int, default=2)
    ap.add_argument("--mask-nhead", type=int, default=8)
    ap.add_argument("--mask-residual", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="feed the mask head the RVQ partial-sum residual "
                         "zq - sum(E_b[c_b] for unmasked b) (v15); disable "
                         "for the pre-v15 d+zq_dim conditioning")
    ap.add_argument("--duration-mix", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="v16: replace the uniform token gather with a learned "
                         "monotone duration allocation inside each word "
                         "(zero-init -> uniform; word spans stay exact)")
    ap.add_argument("--dur-tau", type=float, default=1.0,
                    help="softness of the duration boundary step, 100 Hz "
                         "frames (1.0 = 10 ms)")
    ap.add_argument("--pq-aux", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="v25: continuous pitch latent, the analogue of "
                         "--zq-aux for the 2 pitch books (L1 to the sum of the "
                         "stage-1 pitch codebook embeddings)")
    ap.add_argument("--pq-weight", type=float, default=2.0)
    ap.add_argument("--pq-quant-cond", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="v28: zero-init hint from pq_pred into the pitch logits "
                         "(the v10 zq_quant_cond recipe; without it the pq L1 is "
                         "solved in a subspace the pitch heads ignore)")
    ap.add_argument("--pq-dim", type=int, default=128,
                    help="stage-1 pitch codebook dimension (128 for base_v0.7)")
    ap.add_argument("--subframe-progress", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="v25: inject [relative progress, log token dur] of the "
                         "occupant token at 100 Hz before the 4:1 pool, so a "
                         "long token is not constant conditioning across its "
                         "frames (zero-init = identical to the v21 path)")
    ap.add_argument("--mask-correlated", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="v25: draw one mask count k per *utterance* for half "
                         "the items instead of k~U{1..10} per frame, so "
                         "temporal mask heads cannot copy ground-truth tokens "
                         "from neighbouring frames (the v17/v24 CE-WER gap)")
    ap.add_argument("--mask-consistent", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="v27: train the mask head in the regime refine_codes() "
                         "actually decodes in -- 50%% full mask, 50%% the "
                         "least-confident 8/10 masked, and (--mask-self-prob) "
                         "the unmasked context is the deterministic argmax "
                         "code, not the ground truth.  Validation uses a full "
                         "mask instead of the fixed k=5 pattern")
    ap.add_argument("--mask-self-prob", type=float, default=0.5,
                    help="probability that an item's unmasked mask-head context "
                         "is the model's own deterministic codes (exposure-bias "
                         "fix); 0 = ground truth, i.e. the v21 behaviour")
    ap.add_argument("--mask-temporal", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="v17: depthwise k=3 conv across frames between the "
                         "mask-head transformer layers (zero-init = identity)")
    ap.add_argument("--mask-temporal-attn", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="v24: global frame-axis transformer over per-frame token "
                         "summaries before the within-frame mask transformer "
                         "(zero-init = identity; gives the head temporal context)")
    ap.add_argument("--speaker-film", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="v22: zero-init FiLM (scale+shift) speaker path after "
                         "the input and output frame norms, in addition to the "
                         "additive speaker vector")
    ap.add_argument("--speaker-aux", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="v22: auxiliary speaker-classification head on the "
                         "pooled hidden (forces the hidden to retain identity)")
    ap.add_argument("--speaker-aux-weight", type=float, default=0.1)
    ap.add_argument("--mask-steps", type=int, default=4,
                    help="refinement rounds in audio logging/eval; 0 disables")
    ap.add_argument("--mask-frac", type=float, default=0.8,
                    help="fraction of least-confident tokens masked before "
                         "refinement (>=1 = full-mask sampling)")
    ap.add_argument("--mask-schedule", choices=("linear", "cosine"),
                    default="linear")
    ap.add_argument("--flow-aux", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="conditional flow-matching head on the zq residual "
                         "(generative second pass; requires --zq-aux)")
    ap.add_argument("--flow-weight", type=float, default=1.0)
    ap.add_argument("--flow-width", type=int, default=384)
    ap.add_argument("--flow-layers", type=int, default=3)
    ap.add_argument("--flow-t-dim", type=int, default=128)
    ap.add_argument("--flow-steps", type=int, default=8,
                    help="Euler steps for flow sampling in val/audio/eval")
    ap.add_argument("--flow-target", choices=("residual", "zq"),
                    default="residual",
                    help="residual: L1 mean + flow on the residual; zq: flow "
                         "generates the whole latent from noise (full CFM)")
    ap.add_argument("--phone-attn-layers", type=int, default=1)
    ap.add_argument("--frame-attn-layers", type=int, default=2)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--spec-weight", type=float, default=1.0)
    ap.add_argument("--pitch-weight", type=float, default=1.0)
    ap.add_argument("--f0-weight", type=float, default=0.05)

    ap.add_argument("--audio-every", type=int, default=5,
                    help="log generated/oracle/original audio to TensorBoard every N epochs (0 = off)")
    ap.add_argument("--audio-items", type=int, default=2)
    ap.add_argument("--audio-temperature", type=float, default=0.9)
    ap.add_argument("--audio-top-k", type=int, default=20)
    ap.add_argument("--sid-map", default="speaker_map_genshin.json")

    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=1,
                    help="validate every N epochs")
    return ap


def make_loader(args, train: bool) -> DataLoader:
    ds = PlanDataset(
        args.train_filelist if train else args.val_filelist,
        max_frames=args.max_frames if train else args.val_max_frames,
        train=train,
        cache_dir=args.cache_dir,
        require_cache=args.require_cache,
        limit=args.limit_train if train else args.limit_val,
        seed=args.seed,
        corpora=args.corpora,
    )
    return DataLoader(
        ds, batch_size=args.batch_size if train else max(1, args.batch_size),
        shuffle=train, drop_last=train and len(ds) > 0,
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
        collate_fn=collate_plans,
        persistent_workers=args.num_workers > 0)


def to_device(batch: dict, device: str) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def zq_target(codes: torch.Tensor, codebooks) -> torch.Tensor:
    """``(B,8,T)`` spec codes -> ``(B,T,1024)`` sum of codebook embeddings."""
    z = None
    for q, emb in enumerate(codebooks):
        e = torch.nn.functional.embedding(codes[:, q, :], emb)
        z = e if z is None else z + e
    return z


def pq_target(model, codes: torch.Tensor) -> torch.Tensor:
    """``(B,2,T)`` pitch codes -> ``(B,T,128)`` sum of stage-1 pitch embeddings."""
    p = None
    for q in range(N_PITCH_BOOKS):
        e = torch.nn.functional.embedding(codes[:, q, :],
                                          model.pitch_codebooks[q])
        p = e if p is None else p + e
    return p


def forward_loss(model, batch: dict, args, codebooks=None) -> tuple[dict, dict]:
    out = model(**{k: batch[k] for k in MODEL_KEYS},
                pitch_targets=batch["pitch_codes"])
    zqt = zq_target(batch["spec_codes"], codebooks) if (
        (args.zq_aux or args.flow_aux) and codebooks is not None) else None
    pqt = pq_target(model, batch["pitch_codes"]) if args.pq_aux else None
    losses = renderer_loss(out, batch, spec_weight=args.spec_weight,
                           pitch_weight=args.pitch_weight,
                           f0_weight=args.f0_weight,
                           phone_weight=args.phone_aux_weight if args.phone_aux else 0.0,
                           zq_target=zqt,
                           zq_weight=args.zq_weight if args.zq_aux else 0.0,
                           pq_target=pqt,
                           pq_weight=args.pq_weight if args.pq_aux else 0.0,
                           speaker_weight=args.speaker_aux_weight if args.speaker_aux else 0.0)
    if "token_dur" in out:
        pw = batch["phone_word"].clamp_min(0)
        W = int(batch["word_start"].shape[1])
        B = pw.shape[0]
        span = (batch["word_dur"].float() * 4.0).gather(1, pw)
        cnt = torch.zeros(B, W, device=pw.device).scatter_add_(
            1, pw, batch["phone_mask"].float())
        uniform = 1.0 / cnt.gather(1, pw).clamp_min(1.0)
        share = out["token_dur"] / span.clamp_min(1.0)
        m = batch["phone_mask"]
        dur_mae = ((share - uniform).abs() * m).sum() / m.sum().clamp_min(1)
        losses["dur_mae"] = dur_mae.detach()
    if args.flow_aux and model.flow is not None and zqt is not None:
        # Flow matching.  residual: noise -> (zq - mean), conditioned on the
        # deterministic mean (detached: the L1 head keeps the mean, the flow
        # owns the detail).  zq: noise -> zq, conditioned on the backbone only.
        mean = out["zq_pred"].detach() if "zq_pred" in out else None
        target = zqt if args.flow_target == "zq" else zqt - mean
        eps = torch.randn_like(target)
        t = torch.rand(target.shape[0], target.shape[1], device=target.device)
        x_t = (1.0 - t).unsqueeze(-1) * eps + t.unsqueeze(-1) * target
        v = model.flow_velocity(x_t, t, out["hidden"], mean,
                                batch["frame_mask"]).float()
        mask = batch["frame_mask"]
        se = ((v - (target - eps)) ** 2).mean(-1)
        flow_mse = (se * mask).sum() / mask.sum().clamp_min(1)
        losses["flow_mse"] = flow_mse
        losses["loss"] = losses["loss"] + args.flow_weight * flow_mse
    if (args.mask_aux and model.mask_head is not None
            and "zq_pred" in out):
        valid = batch["frame_mask"].reshape(-1)
        h = out["hidden"].reshape(-1, out["hidden"].shape[-1])[valid]
        zq = out["zq_pred"].reshape(-1, out["zq_pred"].shape[-1])[valid]
        spec_t = batch["spec_codes"].permute(0, 2, 1).reshape(-1, 8)[valid]
        pitch_t = batch["pitch_codes"].permute(0, 2, 1).reshape(-1, 2)[valid]
        n = h.shape[0]
        spec_in, pitch_in = spec_t, pitch_t
        if model.training:
            # Exact per-frame mask count k ~ U{1..10}: 10% of frames are fully
            # masked, matching full-mask sampling, and every k is covered.
            if args.mask_consistent:
                # Mirror refine_codes() instead of approximating it.  Its two
                # concrete differences from i.i.d. random masking are:
                #   (1) the *unmasked* context is the deterministic argmax
                #       code (and later the head's own fills), never the
                #       ground truth -- classic exposure bias;
                #   (2) the masked books are the least-confident ones, not a
                #       uniformly random subset.
                # The count k already matches (frac 0.8 -> 8 of 10) and is
                # per-frame, so correlating k across frames (--mask-correlated)
                # is NOT the fix; the context is.
                B, T = batch["frame_mask"].shape
                sl_d = out["spec_logits"].reshape(B, T, N_SPEC_BOOKS, SPEC_SIZE)
                pl_d = [lg.reshape(B, T, PITCH_SIZE) for lg in out["pitch_logits"]]
                conf = torch.cat(
                    [sl_d.softmax(-1).max(-1).values]
                    + [lg.softmax(-1).max(-1).values.unsqueeze(-1)
                       for lg in pl_d], dim=-1)                   # (B,T,10)
                order_d = conf.argsort(-1)                        # lowest first
                rank_d = torch.arange(10, device=h.device).view(1, 1, 10)
                # 50% full mask (step 0 of --mask-frac 1.0), 50% a mid-stream
                # snapshot of refine (the confident tokens already filled).
                full = (torch.rand(B, T, 1, device=h.device) < 0.5)
                k_r = torch.randint(8, 10, (B, T, 1), device=h.device)
                k_d = torch.where(full, torch.full_like(k_r, 10), k_r)
                m_d = torch.zeros(B, T, 10, dtype=torch.bool, device=h.device)
                m_d.scatter_(-1, order_d, rank_d < k_d)
                m = m_d.reshape(-1, 10)[valid]
                # Self-conditioning: feed the codes the decode will actually
                # start from, so the head learns to correct its own base.
                if args.mask_self_prob > 0:
                    det_s = sl_d.argmax(-1).reshape(-1, N_SPEC_BOOKS)[valid]
                    det_p = torch.stack([lg.argmax(-1) for lg in pl_d], -1) \
                        .reshape(-1, N_PITCH_BOOKS)[valid]
                    use_det = (torch.rand(n, 1, device=h.device)
                               < args.mask_self_prob)
                    spec_in = torch.where(use_det & ~m[:, :N_SPEC_BOOKS],
                                          det_s, spec_t)
                    pitch_in = torch.where(use_det & ~m[:, N_SPEC_BOOKS:],
                                           det_p, pitch_t)
            elif args.mask_correlated:
                # Half the items draw ONE k for the whole utterance, so every
                # frame of that item is equally masked.  A temporal mask head
                # then cannot read ground-truth tokens from t+-1, which is
                # what v17/v24 learned to do and why their val_mask_ce fell
                # while full-mask/refine WER rose.
                B, T = batch["frame_mask"].shape
                per_item = torch.randint(1, 11, (B, 1), device=h.device)
                per_frame = torch.randint(1, 11, (B, T), device=h.device)
                use_item = (torch.rand(B, 1, device=h.device) < 0.5)
                k_bt = torch.where(use_item, per_item, per_frame)
                k = k_bt.reshape(-1, 1)[batch["frame_mask"].reshape(-1)]
            else:
                k = torch.randint(1, 11, (n, 1), device=h.device)
            if not args.mask_consistent:
                order = torch.rand(n, 10, device=h.device).argsort(-1)
                rank = torch.arange(10, device=h.device).view(1, 10)
                m = torch.zeros(n, 10, dtype=torch.bool, device=h.device)
                m.scatter_(1, order, rank < k)
        elif args.mask_consistent:
            # Validate in the regime best.ckpt is chosen for: a full mask,
            # which is what --mask-frac 1.0 decodes (the fixed k=5 pattern is
            # a partial mask no decode uses, and it is what made v17/v24's
            # val_mask_ce rise while their full-mask WER fell).
            m = torch.ones(n, 10, dtype=torch.bool, device=h.device)
        else:
            # Deterministic validation mask (k=5, fixed pattern) so
            # best.ckpt selection is not driven by mask-ratio noise.
            m = torch.zeros(n, 10, dtype=torch.bool, device=h.device)
            m[:, [0, 2, 4, 6, 8]] = True
        nb = (valid_frame_neighbors(batch["frame_mask"])
              if model.mask_head.temporal else None)
        sl, pl = model.mask_logits(h, zq, spec_in, pitch_in, m, neighbors=nb,
                                    frame_mask=batch["frame_mask"])
        cels = []
        for b in range(N_SPEC_BOOKS):
            idx = m[:, b]
            if bool(idx.any()):
                cels.append(F.cross_entropy(sl[b][idx], spec_t[idx, b]))
        for b in range(N_PITCH_BOOKS):
            idx = m[:, N_SPEC_BOOKS + b]
            if bool(idx.any()):
                cels.append(F.cross_entropy(pl[b][idx], pitch_t[idx, b]))
        if cels:
            mask_ce = torch.stack(cels).mean()
            losses["mask_ce"] = mask_ce
            losses["loss"] = losses["loss"] + args.mask_weight * mask_ce
    return out, losses


@torch.no_grad()
def evaluate(model, loader, args, device: str, codebooks=None) -> dict:
    model.eval()
    totals = {"val_loss": 0.0, "val_spec_ce": 0.0, "val_pitch_ce": 0.0,
              "val_f0_l1": 0.0, "val_spec_acc": 0.0, "val_pitch_acc": 0.0,
              "val_zq_l1": 0.0, "val_pq_l1": 0.0, "val_flow_mse": 0.0,
              "val_mask_ce": 0.0, "val_speaker_ce": 0.0,
              "val_speaker_acc": 0.0}
    n = 0
    for batch in loader:
        batch = to_device(batch, device)
        out, losses = forward_loss(model, batch, args, codebooks)
        mask = batch["frame_mask"]
        b = batch["batch_size"] if "batch_size" in batch else int(mask.shape[0])
        spec_ok = (out["spec_logits"].argmax(-1)
                   == batch["spec_codes"].permute(0, 2, 1)).float()
        spec_acc = float((spec_ok * mask.unsqueeze(-1)).sum()
                         / (mask.sum() * 8).clamp_min(1))
        p0 = out["pitch_logits"][0].argmax(-1)
        p_acc = float(((p0 == batch["pitch_codes"][:, 0]).float()
                       * mask).sum() / mask.sum().clamp_min(1))
        if "phone_logits" in out and "frame_phone" in batch:
            pm = batch["frame_phone"] >= 0
            if bool(pm.any()):
                phone_acc = float((out["phone_logits"].argmax(-1) ==
                                   batch["frame_phone"])[pm].float().mean())
                totals["val_phone_acc"] = totals.get("val_phone_acc", 0.0) + phone_acc * b
        totals["val_loss"] += float(losses["loss"]) * b
        totals["val_spec_ce"] += float(losses["spec_ce"]) * b
        totals["val_pitch_ce"] += float(losses["pitch_ce"]) * b
        totals["val_f0_l1"] += float(losses.get("f0_l1", 0.0)) * b
        totals["val_zq_l1"] += float(losses.get("zq_l1", 0.0)) * b
        totals["val_pq_l1"] += float(losses.get("pq_l1", 0.0)) * b
        totals["val_flow_mse"] += float(losses.get("flow_mse", 0.0)) * b
        totals["val_mask_ce"] += float(losses.get("mask_ce", 0.0)) * b
        totals["val_speaker_ce"] += float(losses.get("speaker_ce", 0.0)) * b
        totals["val_speaker_acc"] += float(losses.get("speaker_acc", 0.0)) * b
        if "dur_mae" in losses:
            totals["val_dur_mae"] = totals.get("val_dur_mae", 0.0) \
                + float(losses["dur_mae"]) * b
        totals["val_spec_acc"] += spec_acc * b
        totals["val_pitch_acc"] += p_acc * b
        n += b
    model.train()
    return {k: v / max(n, 1) for k, v in totals.items()} | {"val_items": n}


@torch.no_grad()
def log_audio(model, batch: dict, net_g, sr: int, sid_map, writer,
              step: int, args) -> None:
    """Log a few val clips to TensorBoard: generated, oracle, original."""
    model.eval()
    use_mask = model.mask_head is not None and getattr(args, "mask_steps", 0)
    out = model(**{k: batch[k] for k in MODEL_KEYS},
                pitch_targets=None,
                temperature=0.0 if use_mask else args.audio_temperature,
                top_k=0 if use_mask else args.audio_top_k)
    gt = torch.cat([batch["spec_codes"], batch["pitch_codes"]], dim=1)
    sids = torch.tensor(map_sids(batch["sid"].tolist(), sid_map),
                        dtype=torch.long, device=batch["sid"].device)
    lengths = batch["lengths"].tolist()
    if use_mask:
        spec_c, pitch_c = model.refine_codes(
            out["hidden"], out["zq_pred"], out["spec_logits"],
            out["pitch_logits"], steps=args.mask_steps,
            frac=args.mask_frac, schedule=args.mask_schedule,
            lengths=lengths)
        codes = torch.cat([spec_c.permute(0, 2, 1), pitch_c], dim=1)
        wavs = codes_to_audio(net_g, codes, sids, lengths=lengths)
    elif "zq_pred" in out or (model.flow is not None
                              and model.flow_target == "zq"):
        if model.flow is not None and args.flow_steps:
            sample = model.sample_zq_flow(
                out["hidden"], out.get("zq_pred"), steps=args.flow_steps,
                frame_mask=batch["frame_mask"])
            zq = sample if model.flow_target == "zq" else \
                out["zq_pred"] + sample
        else:
            zq = out["zq_pred"]
        wavs = zq_to_audio(net_g, zq, out["pitch_codes"], sids,
                           lengths=lengths)
    else:
        spec = sample_codes(out["spec_logits"], args.audio_temperature,
                            args.audio_top_k)
        codes = torch.cat([spec.permute(0, 2, 1), out["pitch_codes"]], dim=1)
        wavs = codes_to_audio(net_g, codes, sids, lengths=lengths)
    owavs = codes_to_audio(net_g, gt, sids, lengths=lengths)
    import matplotlib.pyplot as plt
    for i in range(min(args.audio_items, len(wavs))):
        name = Path(item_basename(batch["paths"][i])).stem
        tag = f"{int(batch['index'][i]):05d}_{name}"
        for kind, wav in (("gen", wavs[i]), ("oracle", owavs[i])):
            w = torch.from_numpy(wav.astype("float32")).unsqueeze(0)
            writer.add_audio(f"audio/{kind}/{tag}", w, global_step=step,
                             sample_rate=sr)
            fig = spec_figure(wav, sr, f"{tag} {kind}")
            writer.add_figure(f"spec/{kind}/{tag}", fig, global_step=step)
            plt.close(fig)
        orig = original_wave(batch["paths"][i])
        if orig is not None:
            writer.add_audio(f"audio/orig/{tag}",
                             torch.from_numpy(orig.astype("float32")).unsqueeze(0),
                             global_step=step, sample_rate=sr)
            fig = spec_figure(orig, sr, f"{tag} orig")
            writer.add_figure(f"spec/orig/{tag}", fig, global_step=step)
            plt.close(fig)
            fig = spec_figure(wavs[i], sr, f"{tag} gen-orig", ref=orig)
            writer.add_figure(f"spec/diff/{tag}", fig, global_step=step)
            plt.close(fig)
    model.train()


def save_ckpt(path: Path, model, opt, sched, epoch, step, best, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": opt.state_dict() if opt else None,
        "scheduler": sched.state_dict() if sched else None,
        "epoch": epoch, "step": step, "best": best,
        "args": vars(args),
    }, tmp)
    tmp.replace(path)


def main() -> int:
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    device = args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    train_loader = make_loader(args, True)
    val_loader = make_loader(args, False)
    audio_batch, net_g, audio_sr, sid_map = None, None, 48000, {}
    codebooks = None
    pitch_codebooks = None
    if (args.zq_aux or args.flow_aux or args.pq_aux
            or (args.audio_every and len(val_loader) > 0)):
        net_g, gen_cfg = shared.build_stage1(device=device)
        audio_sr = int(gen_cfg.data.sampling_rate)
        if args.zq_aux or args.flow_aux:
            codebooks = [l.codebook.detach()
                         for l in net_g.codec.quantizer.codebook.layers]
        if args.pq_aux:
            pitch_codebooks = [l.codebook.detach()
                               for l in net_g.pitch_codec.quantizer.codebook.layers]
    if args.audio_every and len(val_loader) > 0:
        audio_batch = to_device(next(iter(val_loader)), device)
        sid_map = load_sid_map(args.sid_map)
        print(f"audio logging: {args.audio_items} clips every "
              f"{args.audio_every} epoch(s) at {audio_sr} Hz")
    if len(train_loader) == 0:
        print("no training items -- build the plan cache or drop --require-cache")
        return 2
    print(f"train {len(train_loader.dataset)} items "
          f"({len(train_loader)} batches), val {len(val_loader.dataset)} items")

    model = GuidedRenderer(
        num_speakers=8192, width=args.width,
        phone_layers=args.phone_layers, frame_layers=args.frame_layers,
        dropout=args.dropout, depth_ar_pitch=args.depth_ar_pitch,
        f0_aux=args.f0_aux, phone_attn_layers=args.phone_attn_layers,
        frame_attn_layers=args.frame_attn_layers, nhead=args.nhead,
        phone_aux=args.phone_aux, zq_aux=args.zq_aux,
        zq_dim=args.zq_dim, flow_aux=args.flow_aux,
        flow_width=args.flow_width, flow_layers=args.flow_layers,
        flow_t_dim=args.flow_t_dim, flow_target=args.flow_target,
        zq_codebook_sum=args.zq_codebook_sum,
        zq_temp=args.zq_temp,
        zq_quant_cond=args.zq_quant_cond,
        spec_coarse_head=args.spec_coarse_head,
        mask_aux=args.mask_aux, mask_width=args.mask_width,
        mask_layers=args.mask_layers, mask_nhead=args.mask_nhead,
        mask_residual=args.mask_residual,
        duration_mix=args.duration_mix, dur_tau=args.dur_tau,
        subframe_progress=args.subframe_progress,
        pq_aux=args.pq_aux, pq_dim=args.pq_dim,
        pq_quant_cond=args.pq_quant_cond,
        mask_temporal=args.mask_temporal,
        mask_temporal_attn=args.mask_temporal_attn,
        speaker_film=args.speaker_film,
        speaker_aux=args.speaker_aux).to(device)
    if (args.zq_codebook_sum or args.mask_aux) and codebooks is not None:
        model.set_spec_codebooks(codebooks)
        if args.zq_codebook_sum:
            print("zq output: on-lattice codebook sum (straight-through argmax)")
        if args.mask_aux:
            print("mask head: RVQ partial-sum residual conditioning"
                  if args.mask_residual else "mask head: [hidden, zq] cond")
    if args.pq_aux and pitch_codebooks is not None:
        model.set_pitch_codebooks(pitch_codebooks)
        print(f"pq head: continuous pitch latent ({args.pq_dim}-d, "
              f"weight {args.pq_weight})")
    print(f"model {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M params")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay, betas=(0.9, 0.98))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total = max(1, args.epochs * steps_per_epoch)
    warm = min(args.warmup, total)

    def sched_fn(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        p = min(1.0, (step - warm) / max(1, total - warm))
        return 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, sched_fn)
    use_amp = bool(args.amp and device.startswith("cuda"))

    start_epoch, step, best = 0, 0, float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("optimizer"):
            opt.load_state_dict(ck["optimizer"])
        if ck.get("scheduler"):
            sched.load_state_dict(ck["scheduler"])
        start_epoch = int(ck.get("epoch", 0))
        step = int(ck.get("step", 0))
        best = float(ck.get("best", best))
        print(f"resumed {args.resume} at epoch {start_epoch}, step {step}")

    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(ROOT / "logs" / out.name))
    except Exception:  # noqa: BLE001
        writer = None

    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    stop = False
    for epoch in range(start_epoch, args.epochs):
        for it, batch in enumerate(train_loader):
            batch = to_device(batch, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=use_amp):
                _, losses = forward_loss(model, batch, args, codebooks)
            loss = losses["loss"] / args.grad_accum
            loss.backward()
            if (it + 1) % args.grad_accum == 0:
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   args.grad_clip)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0:
                    dt = time.time() - t0
                    f0v = float(losses["f0_l1"].detach()) if "f0_l1" in losses else 0.0
                    print(f"ep {epoch:02d} step {step:5d} "
                          f"loss {losses['loss'].detach().item():.4f} "
                          f"spec {losses['spec_ce'].detach().item():.4f} "
                          f"pitch {losses['pitch_ce'].detach().item():.4f} "
                          f"f0 {f0v:.2f} "
                          + (f"zq {losses['zq_l1'].detach().item():.3f} "
                             if "zq_l1" in losses else "")
                          + (f"pq {losses['pq_l1'].detach().item():.3f} "
                             if "pq_l1" in losses else "")
                          + (f"phone {losses['phone_ce'].detach().item():.3f} "
                             if "phone_ce" in losses else "")
                          + (f"flow {losses['flow_mse'].detach().item():.3f} "
                             if "flow_mse" in losses else "")
                          + (f"mask {losses['mask_ce'].detach().item():.3f} "
                             if "mask_ce" in losses else "")
                          + (f"dur {losses['dur_mae'].detach().item():.3f} "
                             if "dur_mae" in losses else "")
                          + (f"spk {losses['speaker_ce'].detach().item():.2f} "
                             if "speaker_ce" in losses else "") +
                          f"lr {sched.get_last_lr()[0]:.2e} "
                          f"{step / max(dt, 1e-6):.2f} it/s")
                    if writer is not None:
                        for k, v in losses.items():
                            writer.add_scalar(
                                f"train/{k}",
                                float(v.detach()) if torch.is_tensor(v) else float(v),
                                step)
                        writer.add_scalar("train/lr", sched.get_last_lr()[0], step)
                if args.max_steps and step >= args.max_steps:
                    stop = True
                    break
        if (epoch + 1 - start_epoch) % max(1, args.val_every) == 0:
            metrics = evaluate(model, val_loader, args, device, codebooks)
            print(f"  val ep {epoch:02d} " + "  ".join(
                f"{k} {v:.4f}" for k, v in metrics.items()))
            if writer is not None:
                for k, v in metrics.items():
                    writer.add_scalar(k.replace("val_", "val/"), v, step)
                if (args.audio_every and audio_batch is not None and net_g is not None
                        and (epoch + 1) % args.audio_every == 0):
                    log_audio(model, audio_batch, net_g, audio_sr, sid_map,
                              writer, step, args)
            score = metrics["val_loss"]
            if score < best:
                best = score
                save_ckpt(out / "best.ckpt", model, opt, sched, epoch + 1,
                          step, best, args)
                print(f"  saved best.ckpt (val {best:.4f})")
        save_ckpt(out / "last.ckpt", model, opt, sched, epoch + 1, step,
                  best, args)
        if stop:
            break

    if writer is not None:
        writer.close()
    print(f"done: {step} steps in {time.time() - t0:.1f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
