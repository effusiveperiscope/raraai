#!/usr/bin/env python
"""ASR the saved orig / oracle wavs of an eval dir -> control manifests.

``eval_renderer.py --save-audio`` writes ``<tag>_orig.wav`` (the real
recording) and ``<tag>_oracle.wav`` (the clip's own stage-1 codes).  The
manifest only stores the generated hypothesis, so this script re-runs the ASR
on those two controls and writes ``orig_manifest.jsonl`` / ``oracle_manifest.jsonl``
next to the manifest, ready for ``word_error_by_syllable.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shared  # noqa: E402,F401
from stage2_wer import Asr, to_16k  # noqa: E402
import soundfile as sf  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", help="samples/<run> with manifest.jsonl")
    ap.add_argument("--kind", nargs="+", default=["orig", "oracle"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--asr-model", default="Qwen/Qwen3-ASR-0.6B")
    args = ap.parse_args()

    d = Path(args.dir)
    items = []
    with (d / "manifest.jsonl").open() as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    asr = Asr(args.asr_model, args.device, "English")
    for kind in args.kind:
        rows = []
        for i in range(0, len(items), args.batch_size):
            chunk = items[i:i + args.batch_size]
            wavs, keep = [], []
            for it in chunk:
                p = d / f"{it['tag']}_{kind}.wav"
                if not p.exists():
                    continue
                w, sr = sf.read(p)
                wavs.append(w)
                keep.append(it)
            if not wavs:
                continue
            hyps = asr.transcribe(to_16k(wavs, sr))
            for it, hyp in zip(keep, hyps):
                rows.append({"tag": it["tag"], "ref": it["ref"], "hyp": hyp})
            print(f"{kind}: {i + len(chunk)}/{len(items)}", flush=True)
        out = d / f"{kind}_manifest.jsonl"
        with out.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {out} ({len(rows)} items)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
