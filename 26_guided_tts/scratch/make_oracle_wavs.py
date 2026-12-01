#!/usr/bin/env python
"""Write ``<tag>_oracle.wav`` (the clip's own codes through stage-1) for a run dir.

``eval_renderer.py`` only decodes the oracle when ``--oracle`` is passed, so
sample dirs made without it have the original recording but no codec-floor
audio.  The oracle is model-independent, so it can be synthesised afterwards
from the stored codes at no cost to the run's generated audio:

    python scratch/make_oracle_wavs.py samples/v21_repair_s_mean
    python scratch/asr_saved_wavs.py samples/v21_repair_s_mean --kind oracle

Speaker ids come from the val filelist (``phone|spec|pitch|sid``); the stage-1
id is the mapped one, exactly as ``eval_renderer`` does it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import shared  # noqa: E402,F401
from audio_utils import codes_to_audio  # noqa: E402
from stage2_wer import (  # noqa: E402
    code_frame_samples, item_basename, load_sid_map, map_sids)


def read_sids(filelist: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in Path(filelist).read_text().splitlines():
        p = line.strip().split("|")
        if len(p) < 4:
            continue
        out[item_basename(p[0])] = int(p[3])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--filelist", default="data/genshin_plus_extras/val_stage2.txt")
    ap.add_argument("--sid-map", default="speaker_map_genshin.json")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    d = Path(args.dir)
    rows = [json.loads(l) for l in (d / "manifest.jsonl").read_text().splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    sids = read_sids(args.filelist)
    sid_map = load_sid_map(args.sid_map)
    net_g, cfg = shared.build_stage1(device=args.device)
    sr = int(cfg.data.sampling_rate)
    written = skipped = 0
    for r in rows:
        tag = r["tag"]
        out = d / f"{tag}_oracle.wav"
        base = str(r["path"])
        stem = base[: -len(".phone_ids")] if base.endswith(".phone_ids") else base
        spec = torch.as_tensor(torch.load(stem + ".spec_codes", map_location="cpu"))
        pitch = torch.as_tensor(torch.load(stem + ".pitch_codes", map_location="cpu"))
        if spec.shape[0] != 8:
            spec = spec.transpose(0, 1)
        if pitch.shape[0] != 2:
            pitch = pitch.transpose(0, 1)
        T = int(spec.shape[1])
        sid = sids.get(item_basename(base))
        if sid is None:
            skipped += 1
            continue
        s = torch.tensor(map_sids([sid], sid_map), dtype=torch.long,
                         device=args.device)
        wavs = codes_to_audio(net_g, torch.cat([spec, pitch], 0).unsqueeze(0),
                              s, lengths=[T])
        sf.write(out, wavs[0], sr)
        written += 1
        if written % 20 == 0:
            print(f"{written}/{len(rows)}", flush=True)
    print(f"wrote {written} oracle wavs to {d}" + (f", {skipped} skipped" if skipped else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
