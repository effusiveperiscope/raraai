#!/usr/bin/env python
"""What is actually said where the transcript says "Traveler"?

In Genshin the transcript uses "Traveler" as a stand-in for the player's name.
The recorded line may say the literal word, a different one, or nothing at all,
which matters twice: the plan still contains a word (phones) there, and the WER
reference expects it.  This samples clips whose reference contains "Traveler",
re-runs the ASR on the *original* recording, and reports what appears in the
hypothesis.

Usage (from ``26_guided_tts``)::

    python scratch/traveler_probe.py --n 80
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shared  # noqa: E402,F401
from dataset_plan import PlanDataset  # noqa: E402
from stage2_wer import (Asr, item_basename, load_references,  # noqa: E402
                        resolve_source_filelists, to_16k)
from realign_words import load_audio  # noqa: E402

PAT = re.compile(r"\btravel+er\b", re.I)


def norm(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return [w for w in text.split() if w]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--filelist", default="data/genshin_plus_extras/"
                                         "val_stage2.txt")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--asr-model", default="Qwen/Qwen3-ASR-0.6B")
    args = ap.parse_args()

    refs = load_references(resolve_source_filelists(None))
    ds = PlanDataset(args.filelist, max_frames=None, train=False,
                     cache_dir="plans_ctc_val", require_cache=False,
                     verbose=False)
    picks = []
    for it in ds.items:
        base = item_basename(str(it["phone"]))
        text = refs.get(base)
        if text and PAT.search(text):
            picks.append((it, base, text))
    picks = picks[: args.n]
    print(f"{len(picks)} Traveler clips")

    asr = Asr(args.asr_model, args.device, "English")
    rows = []
    for i in range(0, len(picks), args.batch_size):
        chunk = picks[i:i + args.batch_size]
        wavs, keep = [], []
        for it, base, text in chunk:
            w = load_audio(it)
            if w is None:
                continue
            wavs.append(w)
            keep.append((base, text))
        if not wavs:
            continue
        hyps = asr.transcribe(to_16k(wavs, 48000))
        for (base, text), hyp in zip(keep, hyps):
            rows.append({"base": base, "ref": text, "hyp": hyp})
        print(f"  {i + len(chunk)}/{len(picks)}", flush=True)

    n = len(rows)
    said = sum(1 for r in rows if PAT.search(r["hyp"]))
    print(f"\n{n} clips; ASR of the original contains 'traveler' in {said} "
          f"({100.0 * said / max(n, 1):.0f} %)")

    # Where it is not the word itself, what is in that slot?
    cnt: dict[str, int] = {}
    for r in rows:
        rw, hw = norm(r["ref"]), norm(r["hyp"])
        sm = difflib.SequenceMatcher(a=rw, b=hw, autojunk=False)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "equal" or not PAT.search(" ".join(rw[i1:i2])):
                continue
            key = " ".join(hw[j1:j2]) if j2 > j1 else "<deleted>"
            cnt[key] = cnt.get(key, 0) + 1
    top = sorted(cnt.items(), key=lambda kv: -kv[1])[:20]
    print("substituted with:", top)

    out = Path("logs/traveler_probe.jsonl")
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
