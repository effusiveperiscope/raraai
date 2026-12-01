#!/usr/bin/env python
"""Is the mask head capacity-limited, or information-limited?

Every masked-head arm so far used d_model 384, 2 transformer layers and a 2x
FFN -- 3.6 M of 32.8 M params in v21, 6.4 M in v24 -- while its condition is a
1536-dim vector down-projected to 384.  So "just make it bigger" is a genuinely
untested knob.  But capacity only matters if the *input* still has signal the
current head is leaving on the table.

This probe measures that directly and without training a model: take a trained
checkpoint, dump per-frame ``[h, zq_pred]`` and the true codes, then fit a
**wider** function of exactly the same input and compare per-book exact accuracy
with the checkpoint's own deterministic head (a single linear layer on the same
``h``).

    linear  --- the shipped head's architecture (sanity: should reproduce it)
    mlp     --- 1536 -> 1024 -> 64, the "more capacity on the same input" bound

If the MLP beats the linear head substantially, per-book identity is available
in the head's input and the 384/2 head is under-fitting it -- a bigger masked
head is worth a training run.  If it does not, capacity is not the binding
constraint and the masked path's deficit is the decode regime, not the width.

    python scratch/hidden_code_probe.py --checkpoint checkpoints/renderer_v29_voice/last.ckpt \
        --cache-dir plans_ctc_voice_val --train-items 150 --eval-items 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import shared  # noqa: E402,F401
from dataset_plan import PlanDataset, collate_plans  # noqa: E402
from eval_renderer import MODEL_KEYS, load_model  # noqa: E402
from renderer import N_PITCH_BOOKS, N_SPEC_BOOKS, PITCH_SIZE, SPEC_SIZE  # noqa: E402


def collect(model, loader, device, limit: int):
    """Per-frame ``[h, zq]``, the true codes, and the shipped head's picks."""
    feats, spec_t, pitch_t, base_s, base_p = [], [], [], [], []
    n = 0
    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        with torch.no_grad():
            out = model(**{k: batch[k] for k in MODEL_KEYS}, pitch_targets=None,
                        temperature=0.0, top_k=0)
        T = out["hidden"].shape[1]
        vm = batch["frame_mask"][:, :T].bool()
        f = torch.cat([out["hidden"], out["zq_pred"]], -1)[vm]
        feats.append(f.float().cpu())
        spec_t.append(batch["spec_codes"][:, :T].permute(0, 2, 1)[vm].cpu())
        pitch_t.append(batch["pitch_codes"][:, :T].permute(0, 2, 1)[vm].cpu())
        bs = out["spec_logits"].reshape(-1, T, N_SPEC_BOOKS, SPEC_SIZE)
        bs = bs.argmax(-1)[vm].cpu()
        bp = torch.stack([lg.argmax(-1) for lg in out["pitch_logits"]], -1)[vm]
        base_s.append(bs)
        base_p.append(bp.cpu())
        n += int(vm.sum())
        print(f"  collected {n} frames", flush=True)
        if n >= limit:
            break
    cat = lambda xs: torch.cat(xs, 0)  # noqa: E731
    return cat(feats), cat(spec_t), cat(pitch_t), cat(base_s), cat(base_p)


def fit(x_tr, y_tr, x_ev, y_ev, n_cls, kind, steps=600, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    d = x_tr.shape[1]
    if kind == "linear":
        net = torch.nn.Linear(d, n_cls)
    else:
        net = torch.nn.Sequential(
            torch.nn.Linear(d, 1024), torch.nn.GELU(),
            torch.nn.Dropout(0.1), torch.nn.Linear(1024, n_cls))
    net = net.cuda() if torch.cuda.is_available() else net
    x_tr, y_tr = x_tr.to(net[0].weight.device if isinstance(net, torch.nn.Sequential)
                         else net.weight.device), y_tr.to(
        net[0].weight.device if isinstance(net, torch.nn.Sequential)
        else net.weight.device)
    x_ev, y_ev = x_ev.to(x_tr.device), y_ev.to(x_tr.device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    n = x_tr.shape[0]
    bs = 4096
    for step in range(steps):
        idx = torch.randint(0, n, (bs,), device=x_tr.device)
        loss = torch.nn.functional.cross_entropy(net(x_tr[idx]), y_tr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        logits = net(x_ev)
        acc = (logits.argmax(-1) == y_ev).float().mean().item()
        top3 = (logits.topk(3, -1).indices == y_ev[:, None]).any(-1).float().mean().item()
        ce = torch.nn.functional.cross_entropy(logits, y_ev).item()
    return acc, top3, ce


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--filelist", default="data/genshin_plus_extras/val_stage2.txt")
    ap.add_argument("--cache-dir", default="plans_ctc_voice_val")
    ap.add_argument("--train-items", type=int, default=150)
    ap.add_argument("--eval-items", type=int, default=50)
    ap.add_argument("--max-frames", type=int, default=120000)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    n_items = args.train_items + args.eval_items
    ds = PlanDataset(args.filelist, max_frames=None, train=False,
                     cache_dir=args.cache_dir, require_cache=True)
    model, step = load_model(args.checkpoint, args.device)
    model.eval()

    out = {}
    for part, lo, hi in (("train", 0, args.train_items),
                         ("eval", args.train_items, n_items)):
        sub = Subset(ds, list(range(0, len(ds)))[lo:min(hi, len(ds))])
        loader = DataLoader(sub, batch_size=8, shuffle=False, num_workers=0,
                            collate_fn=collate_plans)
        feats, sp, pt, bs, bp = collect(model, loader, args.device, args.max_frames)
        out[part] = (feats, sp, pt, bs, bp)
        print(f"{part}: {feats.shape[0]} frames x {feats.shape[1]}", flush=True)

    ftr, str_, ptr_, bsr_, bpr_ = out["train"]
    fev, sev, pev, bse, bpe = out["eval"]
    rows = []
    for b in range(N_SPEC_BOOKS):
        lin = fit(ftr, str_[:, b], fev, sev[:, b], SPEC_SIZE, "linear", args.steps)
        mlp = fit(ftr, str_[:, b], fev, sev[:, b], SPEC_SIZE, "mlp", args.steps)
        ship = (bse[:, b] == sev[:, b]).float().mean().item()
        rows.append((f"spec{b}", ship, lin, mlp))
    for b in range(N_PITCH_BOOKS):
        lin = fit(ftr, ptr_[:, b], fev, pev[:, b], PITCH_SIZE, "linear", args.steps)
        mlp = fit(ftr, ptr_[:, b], fev, pev[:, b], PITCH_SIZE, "mlp", args.steps)
        ship = (bpe[:, b] == pev[:, b]).float().mean().item()
        rows.append((f"pitch{b}", ship, lin, mlp))

    print(f"\n{'book':8s} {'shipped':>9s} {'linear':>9s} {'mlp':>9s} {'gain':>7s}")
    for name, ship, lin, mlp in rows:
        print(f"{name:8s} {ship:9.4f} {lin[0]:9.4f} {mlp[0]:9.4f} "
              f"{mlp[0] - ship:+7.4f}")
    ms = sum(r[3][0] for r in rows) / len(rows)
    ss = sum(r[1] for r in rows) / len(rows)
    print(f"{'mean':8s} {ss:9.4f} {'':9s} {ms:9.4f} {ms - ss:+7.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
