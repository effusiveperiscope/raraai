#!/usr/bin/env python
"""Is the renderer's attention learning anything, and can it learn timing?

Two different attentions live in ``renderer.py``:

* ``phone_attn`` -- self-attention **among phone tokens** (contextualises the
  text side),
* ``frame_attn`` -- self-attention **among code frames** (temporal smoothing).

There is no frame->phone attention: each frame's phone is a hard
``gather`` from ``phone_index`` (``expanded_phones``).  This script measures the
normalised attention entropy (1.0 = uniform over valid keys) of both, so we can
say whether they are learning structure.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shared  # noqa: E402,F401
import eval_renderer as ev  # noqa: E402
from dataset_plan import PlanDataset, collate_plans  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402
from stage2_wer import item_basename, load_references, resolve_source_filelists  # noqa: E402


class Capture(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.w = None
        self.batch_first = getattr(m, "batch_first", True)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            m = self._modules.get("m") if "_modules" in self.__dict__ else None
            if m is not None:
                return getattr(m, name)
            raise

    def forward(self, q, k, v, **kw):
        kw.pop("need_weights", None)
        out, w = self.m(q, k, v, need_weights=True,
                        average_attn_weights=True, **kw)
        self.w = w.detach()
        return out


def entropy_rows(w, key_mask):
    """Mean normalised entropy per valid query row.

    ``w`` (B, Lq, Lk), ``key_mask`` (B, Lk) bool; returns (mean, per-row list).
    """
    vals = []
    B, Lq, Lk = w.shape
    for i in range(B):
        m = key_mask[i]
        n = int(m.sum())
        if n < 2:
            continue
        p = w[i][:, m].clamp_min(1e-12)
        p = p / p.sum(-1, keepdim=True)
        H = -(p * p.log()).sum(-1) / np.log(n)
        # only rows with a valid query (frame_mask applied to h, but attention
        # rows for padded queries are still computed; drop all-zero rows)
        keep = w[i].sum(-1) > 0
        vals.append(H[keep].cpu().numpy())
    return np.concatenate(vals) if vals else np.array([])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-items", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.backends.mha.set_fastpath_enabled(False)

    ds = PlanDataset("data/genshin_plus_extras/val_stage2.txt", max_frames=None,
                     train=False, cache_dir="plans", require_cache=True)
    refs = load_references(resolve_source_filelists(None))
    avail = [i for i in range(len(ds))
             if item_basename(str(ds.items[i]["phone"])) in refs]
    sub = Subset(ds, ev.pick_indices(avail, args.num_items))
    loader = DataLoader(sub, batch_size=2, shuffle=False, num_workers=0,
                        collate_fn=collate_plans)

    model, _ = ev.load_model(args.checkpoint, args.device)
    caps = {}
    for name in ("phone_attn", "frame_attn"):
        enc = getattr(model, name, None)
        if enc is None:
            continue
        for li, layer in enumerate(enc.layers):
            c = Capture(layer.self_attn)
            layer.self_attn = c
            caps[f"{name}.{li}"] = c

    frame_H, phone_H = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: (v.to(args.device) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
            model(**{k: batch[k] for k in ev.MODEL_KEYS},
                  pitch_targets=None, temperature=0.0, top_k=0)
            for name, c in caps.items():
                if c.w is None:
                    continue
                if name.startswith("frame"):
                    frame_H.append(entropy_rows(c.w, batch["frame_mask"]))
                else:
                    phone_H.append(entropy_rows(c.w, batch["phone_mask"]))

    def rep(tag, chunks, L):
        a = np.concatenate(chunks) if chunks else np.array([])
        if a.size == 0:
            print(f"{tag:22s} n=0 (no weights captured)")
            return
        print(f"{tag:22s} n={a.size:6d}  H/log(N) mean {a.mean():.3f}  "
              f"median {np.median(a):.3f}  p10 {np.percentile(a, 10):.3f}")

    print(f"checkpoint {args.checkpoint}")
    print("normalised attention entropy (1.0 = uniform over valid keys)")
    rep("phone self-attn", phone_H, "N")
    rep("frame self-attn", frame_H, "T")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
