"""Which spec books cause the code-path vowel errors?

For 24 val items: per-book exact accuracy of the argmax codes, then WER when a
single book is replaced by its ground-truth codes (the rest argmax), plus the
all-argmax and all-true baselines on the same items.  A book whose substitution
recovers most of the gap to the oracle is the one to fix first.
"""

from __future__ import annotations

import argparse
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
from audio_utils import zq_to_audio  # noqa: E402
from stage2_wer import (Asr, item_basename, load_references, load_sid_map,  # noqa: E402
                        map_sids, pick_indices, resolve_source_filelists,
                        to_16k, wer_summary)


def codes_to_zq(codes: torch.Tensor, cbs) -> torch.Tensor:
    z = None
    for b, emb in enumerate(cbs):
        e = torch.nn.functional.embedding(codes[:, b], emb)
        z = e if z is None else z + e
    return z


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint",
                    default="checkpoints/renderer_v10_quantcond/best.ckpt")
    ap.add_argument("--filelist",
                    default="data/genshin_plus_extras/val_stage2.txt")
    ap.add_argument("--cache-dir", default="plans")
    ap.add_argument("--num-items", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--asr-model", default="Qwen/Qwen3-ASR-0.6B")
    ap.add_argument("--sid-map", default="speaker_map_genshin.json")
    args = ap.parse_args()

    model, _ = load_model(args.checkpoint, args.device)
    net_g, cfg = shared.build_stage1(device=args.device)
    sr = int(cfg.data.sampling_rate)
    cbs = [l.codebook.detach().float()
           for l in net_g.codec.quantizer.codebook.layers]
    sid_map = load_sid_map(args.sid_map)
    refs = load_references(resolve_source_filelists(None))

    ds = PlanDataset(args.filelist, max_frames=None, train=False,
                     cache_dir=args.cache_dir, require_cache=True)
    avail = [i for i in range(len(ds))
             if item_basename(str(ds.items[i]["phone"])) in refs]
    pick = pick_indices(avail, args.num_items)
    loader = DataLoader(Subset(ds, pick), batch_size=args.batch_size,
                        shuffle=False, collate_fn=collate_plans)

    keys = ("phone_ids", "phone_mask", "phone_index", "frame_feats", "sid",
            "frame_mask")
    keep = []
    hits = torch.zeros(8)
    total = 0
    for batch in loader:
        b = {k: (v.to(args.device) if torch.is_tensor(v) else v)
             for k, v in batch.items()}
        with torch.no_grad():
            out = model(**{k: b[k] for k in keys}, pitch_targets=None,
                        temperature=0.0)
        arg = out["spec_logits"].argmax(-1)          # (B,T,8)
        true = b["spec_codes"].permute(0, 2, 1)      # (B,T,8)
        m = b["frame_mask"]
        hits += ((arg == true).float() * m.unsqueeze(-1)).sum((0, 1)).cpu()
        total += int(m.sum())
        keep.append((b, arg, true, out["pitch_codes"]))

    print("per-book exact accuracy:")
    print("  " + "  ".join(f"b{b}={float(hits[b]) / total:.3f}" for b in range(8)))

    asr = Asr(args.asr_model, args.device, "English")
    variants = [("all_arg", None), ("all_true", "true")]
    variants += [(f"book{b}", b) for b in range(8)]
    for name, book in variants:
        wavs, rr = [], []
        for b, arg, true, pitch in keep:
            codes = arg.permute(0, 2, 1).clone()     # (B,8,T)
            if book == "true":
                codes = true.permute(0, 2, 1).clone()
            elif isinstance(book, int):
                codes[:, book] = true[..., book]
            sids = torch.tensor(map_sids(b["sid"].tolist(), sid_map),
                                dtype=torch.long, device=args.device)
            zq = codes_to_zq(codes, cbs)
            w = zq_to_audio(net_g, zq, pitch, sids,
                            lengths=b["lengths"].tolist())
            wavs.extend(w)
            rr.extend(refs[item_basename(str(p))] for p in b["paths"])
        hyp = asr.transcribe(to_16k(wavs, sr))
        s = wer_summary(list(zip(rr, hyp)))
        print(f"{name:10s} WER {100 * s['wer']:5.1f}%  "
              f"S{s['sub']} D{s['del']} I{s['ins']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
