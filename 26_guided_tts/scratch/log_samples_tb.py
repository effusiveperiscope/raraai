"""Backfill saved eval audio + spectrograms into TensorBoard event dirs.

Training runs after v21 used ``--audio-every 0`` to save time, so their
TensorBoard event files contain scalars only.  This script reads a saved
``samples/<run>/`` directory (manifest + gen/orig/oracle wavs) and writes
``logs/samples_backfill/<run>`` with the same tags the training logger uses.

    python scratch/log_samples_tb.py \
        samples/v24_temporal_refine samples/v21_refine_fix --limit 12
    tensorboard --logdir logs        # already running here
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from torch.utils.tensorboard import SummaryWriter

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from audio_utils import spec_figure  # noqa: E402


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def log_run(samples: Path, out_root: Path, limit: int, step: int) -> int:
    rows = [json.loads(line) for line in
            (samples / "manifest.jsonl").read_text().splitlines() if line.strip()]
    if limit > 0 and len(rows) > limit:
        # evenly spaced, so the sample is not all short/easy items
        idx = np.linspace(0, len(rows) - 1, limit).round().astype(int)
        rows = [rows[i] for i in idx]
    writer = SummaryWriter(log_dir=str(out_root / safe(samples.name)))
    n = 0
    for r in rows:
        tag = r["tag"]
        gen = samples / f"{tag}_gen.wav"
        if not gen.exists():
            continue
        wav, sr = sf.read(gen, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(1)
        import torch
        writer.add_audio(f"audio/gen/{tag}", torch.from_numpy(wav).unsqueeze(0),
                         global_step=step, sample_rate=sr)
        fig = spec_figure(wav, sr, f"{tag} gen")
        writer.add_figure(f"spec/gen/{tag}", fig, global_step=step)
        import matplotlib.pyplot as plt
        plt.close(fig)
        orig = samples / f"{tag}_orig.wav"
        if orig.exists():
            ow, osr = sf.read(orig, dtype="float32")
            if ow.ndim > 1:
                ow = ow.mean(1)
            writer.add_audio(f"audio/orig/{tag}",
                             torch.from_numpy(ow).unsqueeze(0),
                             global_step=step, sample_rate=osr)
            fig = spec_figure(ow, osr, f"{tag} orig")
            writer.add_figure(f"spec/orig/{tag}", fig, global_step=step)
            plt.close(fig)
            fig = spec_figure(wav, sr, f"{tag} gen-orig", ref=ow)
            writer.add_figure(f"spec/diff/{tag}", fig, global_step=step)
            plt.close(fig)
        n += 1
    writer.close()
    print(f"{samples.name}: {n} item(s) -> {out_root / safe(samples.name)}")
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="samples/<run> directories")
    ap.add_argument("--out", default=str(ROOT / "logs" / "samples_backfill"))
    ap.add_argument("--limit", type=int, default=12,
                    help="max items per run (0 = all)")
    ap.add_argument("--step", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for run in args.runs:
        total += log_run(Path(run), out, args.limit, args.step)
    print(f"done: {total} item(s) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
