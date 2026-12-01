#!/usr/bin/env python
"""Is a word's CTC alignment confidence a usable "transcript says X, audio doesn't"?

The corpus has words that are in the transcript but not in the recording
("Traveler" as a stand-in for the player name, speaker labels like "Paimon:").
They are mislabels for the renderer: the plan asks for phones where the target
codes are silence or different speech.  This measures the per-word confidence of
the wav2vec2 CTC forced alignment on a sample already classified by ASR
(``logs/traveler_probe.jsonl``): if "ASR did not hear it" separates from "heard
it" by confidence, a cheap detector exists that needs no ASR pass.

Usage (from ``26_guided_tts``)::

    python scratch/align_confidence_probe.py --device cpu
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scratch"))
import shared  # noqa: E402,F401
from dataset_plan import PlanDataset  # noqa: E402
from realign_words import (_load, _targets, load_audio, resample16)  # noqa: E402

TW = re.compile(r"travel+er", re.I)


@torch.no_grad()
def word_confidences(wav16: np.ndarray, text: str):
    """``[(start_s, end_s, mean_prob, word)]`` from the forced-alignment path."""
    model, labels, ch2id = _load()
    dev = next(model.parameters()).device
    x = torch.from_numpy(np.asarray(wav16, dtype=np.float32)).unsqueeze(0).to(dev)
    logits, _ = model(x)
    log_probs = torch.log_softmax(logits, dim=-1)
    tt = _targets(text, ch2id)
    if not tt:
        return []
    tgt = torch.tensor([tt], dtype=torch.long, device=dev)
    try:
        aligned, scores = torchaudio_forced_align(log_probs, tgt)
    except RuntimeError:
        return []
    prob = scores[0].exp()
    spans = torchaudio_merge(aligned[0], prob)
    out, cur, chars, ps = [], None, [], []
    for tok, sp in zip(tt, spans):
        if labels[tok] == "|":
            if cur is not None:
                out.append((cur[0], cur[1], float(np.mean(ps)), "".join(chars)))
                cur, chars, ps = None, [], []
        else:
            if cur is None:
                cur = [sp.start, sp.end]
            else:
                cur[1] = sp.end
            chars.append(labels[tok])
            ps.append(float(prob[sp.start:sp.end + 1].mean()))
    if cur is not None:
        out.append((cur[0], cur[1], float(np.mean(ps)), "".join(chars)))
    return [(s * 0.02, (e + 1) * 0.02, p, w) for s, e, p, w in out]


def torchaudio_forced_align(log_probs, tgt):
    return torchaudio.functional.forced_align(log_probs, tgt, blank=0)


def torchaudio_merge(tokens, prob):
    return torchaudio.functional.merge_tokens(tokens, prob)


import torchaudio  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="logs/traveler_probe.jsonl")
    ap.add_argument("--filelist", default="data/genshin_plus_extras/"
                                         "val_stage2.txt")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model, _, _ = _load()
    if args.device.startswith("cuda"):
        model.cuda()
    else:
        model.cpu()

    rows = [json.loads(l) for l in open(args.probe)]
    ds = PlanDataset(args.filelist, max_frames=None, train=False,
                     cache_dir="plans_ctc_val", require_cache=False,
                     verbose=False)
    bybase = {Path(str(it["phone"])).name.replace(".phone_ids", ""): it
              for it in ds.items}
    heard, noth = [], []
    for r in rows:
        it = bybase.get(r["base"])
        if it is None:
            continue
        w = load_audio(it)
        if w is None:
            continue
        words = word_confidences(resample16(w), r["ref"])
        # map ref whitespace words onto aligned words by normalized text
        refw = [x for x in re.sub(r"[^A-Za-z' ]+", " ", r["ref"]).split() if x]
        al = [x[3] for x in words]
        import difflib
        sm = difflib.SequenceMatcher(a=[x.upper() for x in refw], b=al,
                                     autojunk=False)
        hyplow = r["hyp"].lower()
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op != "equal":
                continue
            for k in range(i2 - i1):
                if not TW.fullmatch(refw[i1 + k]):
                    continue
                conf = words[j1 + k][2]
                (heard if "travel" in hyplow else noth).append(conf)
    for lab, v in (("ASR heard", heard), ("ASR did not", noth)):
        if v:
            a = np.array(v)
            print(f"{lab:12s} n={len(a):3d}  CTC word prob: "
                  f"median {np.median(a):.3f}  p10 {np.percentile(a, 10):.3f}  "
                  f"p90 {np.percentile(a, 90):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
