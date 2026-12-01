"""Speaker-conditioning metrics for saved eval runs.

For each ``samples/<run>/manifest.jsonl`` it reports:

* corpus WER (same ``stage2_wer`` alignment as the eval logs);
* mean cosine between the generated clip and its original recording (WavLM
  x-vector);
* closed-set speaker top-1: nearest *original-audio* speaker centroid, where
  centroids are built from the ``_orig.wav`` files in the same run;
* median rank of the true speaker among those centroids;
* median spectral flatness (4-16 kHz).

Usage::

    python scratch/eval_speaker_metrics.py samples/v22_spk_aux_mean \
        samples/v22_spk_film_mean samples/v22_spk_both_mean

It is deliberately independent of the renderer checkpoint, so it can score any
run directory produced by ``eval_renderer.py --save-audio``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import AutoFeatureExtractor, WavLMForXVector

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "25_transformer"))
from stage2_wer import wer_summary  # noqa: E402


def speaker_name(tag: str) -> str:
    m = re.match(r"\d+_([^_]+)_English__", tag)
    return m.group(1) if m else tag


class Embedder:
    def __init__(self, device: str):
        self.device = device
        self.fe = AutoFeatureExtractor.from_pretrained(
            "microsoft/wavlm-base-plus-sv")
        self.model = WavLMForXVector.from_pretrained(
            "microsoft/wavlm-base-plus-sv").eval().to(device)
        self.cache: dict[str, np.ndarray] = {}

    @torch.no_grad()
    def __call__(self, path: Path | str) -> np.ndarray:
        key = str(path)
        if key in self.cache:
            return self.cache[key]
        y, _ = librosa.load(key, sr=16000, mono=True)
        x = self.fe(y, sampling_rate=16000,
                    return_tensors="pt").input_values.to(self.device)
        e = self.model(x).embeddings
        e = torch.nn.functional.normalize(e, dim=-1)[0].cpu().numpy()
        self.cache[key] = e
        return e


def flatness(path: Path | str) -> float:
    y, sr = librosa.load(path, sr=48000, mono=True)
    y, _ = librosa.effects.trim(y, top_db=40)
    if len(y) < 2048:
        return float("nan")
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    e = S.sum(0)
    S = S[:, e >= np.quantile(e, 0.30)]
    m = (f >= 4000) & (f < 16000)
    psd = S[m] + 1e-12
    return float(np.exp(np.mean(np.log(psd), 0)).mean()
                 / np.mean(psd, 0).mean())


def score_run(run: Path, emb: Embedder) -> dict:
    rows = [json.loads(line) for line in
            (run / "manifest.jsonl").read_text().splitlines() if line.strip()]
    cents: dict[str, list[np.ndarray]] = defaultdict(list)
    for r in rows:
        p = run / f"{r['tag']}_orig.wav"
        if p.exists():
            cents[speaker_name(r["tag"])].append(emb(p))
    cent = {k: np.mean(v, 0) for k, v in cents.items()}
    cent = {k: v / np.linalg.norm(v) for k, v in cent.items()}

    sims, flat, top1, ranks, margins = [], [], 0, [], []
    for r in rows:
        tag = r["tag"]
        gen = run / f"{tag}_gen.wav"
        orig = run / f"{tag}_orig.wav"
        if not gen.exists() or not orig.exists():
            continue
        eg, eo = emb(gen), emb(orig)
        sims.append(float(np.dot(eg, eo)))
        flat.append(flatness(gen))
        ranked = sorted(((float(np.dot(eg, v)), k) for k, v in cent.items()),
                        reverse=True)
        true = speaker_name(tag)
        pred = ranked[0][1]
        top1 += pred == true
        ranks.append([k for _, k in ranked].index(true) + 1)
        d = {k: s for s, k in ranked}
        margins.append(d[true] - ranked[0][0])
    pairs = [(r["ref"], r["hyp"]) for r in rows]
    wer = 100.0 * wer_summary(pairs)["wer"]
    return {
        "run": run.name,
        "n": len(sims),
        "wer": wer,
        "xvec": float(np.mean(sims)),
        "xvec_median": float(np.median(sims)),
        "top1": int(top1),
        "top1_pct": 100.0 * top1 / max(len(sims), 1),
        "rank_median": float(np.median(ranks)),
        "margin_median": float(np.median(margins)),
        "flat_median": float(np.median(flat)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="sample run directories")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    emb = Embedder(args.device)
    out = []
    for r in args.runs:
        row = score_run(Path(r), emb)
        out.append(row)
        print(f"{row['run']:24s} n={row['n']:3d} "
              f"WER {row['wer']:6.2f}%  xvec {row['xvec']:.3f}  "
              f"top1 {row['top1_pct']:5.1f}%  rank {row['rank_median']:.0f}  "
              f"flat {row['flat_median']:.3f}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
