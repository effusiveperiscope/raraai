"""Zero-training gate: low-rank, temporally correlated residual sampling.

The v3 continuous head predicts a conditional median, so its ``zq`` has ~0.35x
the true variance and the vocoder gets a smoothed latent ("correct-ish speech,
low detail").  This script asks whether the missing half of the variance is
low-rank and temporally correlated enough that a simple generative add-on can
supply it.

Fit on train clips: ``r = zq_true - zq_pred`` (frozen v3), covariance eigen-
decomposition, and a global AR(1) coefficient from lag-1 residual correlation.
On val clips decode ``zq_pred + scale * V diag(sigma) c`` with ``c`` sampled as
AR(1).  No model training, no plan conditioning: this is the *unconditional*
detail distribution, an upper bound on how much a simple sampler can buy.

Usage::

    python scratch/zq_pca_probe.py --fit-clips 200 --num-items 48
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import shared  # noqa: E402
from dataset_plan import PlanDataset, collate_plans  # noqa: E402
from eval_renderer import load_model  # noqa: E402
from train_renderer import zq_target  # noqa: E402
from audio_utils import zq_to_audio  # noqa: E402
from stage2_wer import load_sid_map, map_sids  # noqa: E402


def make_loader(filelist: str, cache: str, n: int | None, batch: int):
    ds = PlanDataset(filelist, max_frames=None, train=False,
                     cache_dir=cache, require_cache=True)
    idx = list(range(len(ds) if n is None else min(n, len(ds))))
    return DataLoader(Subset(ds, idx), batch_size=batch, shuffle=False,
                      num_workers=0, collate_fn=collate_plans)


def forward(model, batch, device):
    b = {k: (v.to(device) if torch.is_tensor(v) else v)
         for k, v in batch.items()}
    keys = ("phone_ids", "phone_mask", "phone_index", "frame_feats", "sid",
            "frame_mask")
    with torch.no_grad():
        out = model(**{k: b[k] for k in keys})
    return b, out


def fit_residual(model, loader, codebooks, device):
    """Return residual mean and covariance (both 1024) plus global AR(1) rho."""
    mean = torch.zeros(1024, device=device)
    cov = torch.zeros(1024, 1024, device=device)
    lag_num = torch.zeros((), device=device)
    lag_den = torch.zeros((), device=device)
    n = 0
    for batch in loader:
        b, out = forward(model, batch, device)
        tgt = zq_target(b["spec_codes"], codebooks).float()
        pred = out["zq_pred"].float()
        for i in range(tgt.shape[0]):
            m = int(b["lengths"][i])
            r = tgt[i, :m] - pred[i, :m]
            n += m
            mean += r.sum(0)
            cov += r.T @ r
            if m > 1:
                lag_num += (r[:-1] * r[1:]).sum()
                lag_den += (r * r).sum()
    mean /= max(n, 1)
    cov = cov / max(n, 1) - torch.outer(mean, mean)
    rho = float((lag_num / lag_den.clamp_min(1e-9)).clamp(-0.99, 0.99))
    print(f"residual: {n} frames, rho={rho:.3f}, "
          f"mean rms per dim={float(mean.pow(2).mean().sqrt()):.4f}")
    return mean.cpu(), cov.cpu(), rho


def eig(cov: torch.Tensor, kmax: int, total_var: float):
    vals, vecs = torch.linalg.eigh(cov.double())
    vals, vecs = vals.flip(0), vecs.flip(1)          # descending
    vals = vals[:kmax].clamp_min(0)
    print(f"top-{kmax} explain {100 * float(vals.sum()) / total_var:.1f}% "
          f"of residual var {total_var:.4f} "
          f"(top8 {float(vals[:8].sum()):.4f}, "
          f"top64 {float(vals[:64].sum()):.4f})")
    return vals.float(), vecs[:, :kmax].float()


def ar1(n: int, k: int, rho: float, sigma: torch.Tensor, gen) -> torch.Tensor:
    """(n, k) AR(1) coefficients, stationary std ``sigma`` per column."""
    eps = torch.randn(n, k, generator=gen) * sigma
    out = torch.empty_like(eps)
    prev = torch.randn(k, generator=gen) * sigma
    a = (1.0 - rho * rho) ** 0.5
    for t in range(n):
        prev = rho * prev + a * eps[t]
        out[t] = prev
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/renderer_v3_zq/best.ckpt")
    ap.add_argument("--train-filelist",
                    default="data/genshin_plus_extras/train_stage2.txt")
    ap.add_argument("--val-filelist",
                    default="data/genshin_plus_extras/val_stage2.txt")
    ap.add_argument("--cache-dir", default="plans")
    ap.add_argument("--fit-clips", type=int, default=200)
    ap.add_argument("--num-items", type=int, default=48)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--k", default="32,128,256,512")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="samples/zq_pca")
    ap.add_argument("--sid-map", default="speaker_map_genshin.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    model, step = load_model(args.checkpoint, args.device)
    net_g, cfg = shared.build_stage1(device=args.device)
    sr = int(cfg.data.sampling_rate)
    codebooks = [l.codebook.detach()
                 for l in net_g.codec.quantizer.codebook.layers]
    sid_map = load_sid_map(args.sid_map)

    fit = make_loader(args.train_filelist, args.cache_dir, args.fit_clips,
                      args.batch_size)
    mean, cov, rho = fit_residual(model, fit, codebooks, args.device)
    kmax = max(int(k) for k in args.k.split(","))
    vals, vecs = eig(cov, kmax, float(torch.diagonal(cov).sum()))
    vecs = vecs.to(args.device)
    sig_all = vals.sqrt().to(args.device)

    val = make_loader(args.val_filelist, args.cache_dir, args.num_items,
                      args.batch_size)
    out_root = Path(args.out)
    for kk in [int(k) for k in args.k.split(",")]:
        d = out_root / f"k{kk}"
        d.mkdir(parents=True, exist_ok=True)
        sigma = sig_all[:kk]
        V = vecs[:, :kk]
        manifest = []
        for batch in val:
            b, out = forward(model, batch, args.device)
            zq = out["zq_pred"].float().clone()
            lengths = b["lengths"].tolist()
            for i in range(zq.shape[0]):
                n = int(lengths[i])
                coef = ar1(n, kk, rho, sigma.cpu(), gen).to(args.device)
                detail = coef @ V.T
                zq[i, :n] += args.scale * detail
            sids = torch.tensor(map_sids(b["sid"].tolist(), sid_map),
                                dtype=torch.long, device=args.device)
            wavs = zq_to_audio(net_g, zq, out["pitch_codes"], sids,
                               lengths=lengths)
            import soundfile as sf
            for path, w in zip(b["paths"], wavs):
                name = Path(str(path)).name.split(".phone_ids")[0]
                p = d / f"{name}_gen.wav"
                sf.write(p, w, sr)
                manifest.append({"gen": str(p), "src": str(path)})
        (d / "manifest.json").write_text(json.dumps(manifest, indent=1))
        print(f"k={kk} -> {len(manifest)} wavs in {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
