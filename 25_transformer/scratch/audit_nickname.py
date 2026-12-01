"""Audit "{NICKNAME}" lines against the recording, to repair the text listing.

Genshin uses ``{NICKNAME}`` for the player name in the *text*; the English VO
either says "Traveler" or leaves the slot unvoiced.  The listing generator
(`MasterDataset/gather2_text.py`) maps it to "Traveler" unconditionally, so for
the unvoiced half the transcript claims a word the audio does not contain --
which taxes stage-2 conditioning, word alignment, and any WER reference.

This ASRs the original recording of each ``{NICKNAME}`` line, aligns the
hypothesis words to the transcript, and decides per occurrence whether the slot
was voiced (a word starting with "trav") or not.  It writes a resumable JSONL
record with the evidence and a proposed ``new_text`` (the token dropped where it
was not voiced), plus a decision table the listing generator can apply.

A control group of lines that say "Traveler" *literally* (not via
``{NICKNAME}``) is audited with the same rule; those should nearly all be heard,
which calibrates the classifier.

Usage::

    # calibrate: 40 {NICKNAME} lines + 40 literal-Traveler lines
    python scratch/audit_nickname.py --limit 40

    # all {NICKNAME} lines (2,347), resumable
    python scratch/audit_nickname.py --all
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/mnt/data/Code/MasterDataset")

from stage2_wer import Asr, to_16k  # noqa: E402

MASTER = Path("/mnt/data/Code/MasterDataset")
RAW = MASTER / "genshin_list.txt"
SENTINEL = "\x00"
PUNCT_ONLY = re.compile(r"^[^A-Za-z0-9]+$")


def _split_record(line: str, max_fields: int = 3) -> List[str]:
    from genshin_text import split_record
    return split_record(line, max_fields)


def _normalize(text: str) -> Optional[str]:
    from genshin_text import normalize_genshin_text
    return normalize_genshin_text(
        text, gender="male", player_name=SENTINEL, realname=None,
        strip_speaker_labels=True, drop_unresolved=True)


def tokens_with_slots(text: str):
    """Whitespace tokens of ``text`` with their positional punctuation kept."""
    return text.split()


def ref_for_asr(text: str) -> str:
    return text.replace(SENTINEL, "traveler")


def align_slots(ref: str, hyp: str):
    """``{slot_index: (heard, replacement)}`` for each sentinel occurrence.

    ``ref`` is the normalized text with SENTINEL where the name goes; the
    hypothesis is words only.  A slot counts as *heard* when the aligned
    hypothesis text there starts with "trav" (Traveler/traveller/Trevor...).
    """
    rw = ref.split()
    hw = re.sub(r"[^A-Za-z0-9' ]+", " ", hyp.lower()).split()
    norm = [re.sub(r"[^a-z0-9']+", "", w.replace(SENTINEL, "traveler").lower())
            for w in rw]
    sm = difflib.SequenceMatcher(a=norm, b=hw, autojunk=False)
    slots: Dict[int, tuple] = {}
    want = [i for i, w in enumerate(rw) if SENTINEL in w]
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        hit = [i for i in want if i1 <= i < i2]
        if not hit:
            continue
        block = hw[j1:j2]
        for i in hit:
            if op == "equal":
                # equal blocks align word-for-word
                word = block[i - i1] if i - i1 < len(block) else ""
                slots[i] = (word.startswith("trav"), word)
            else:
                # a replacement: the slot is heard only if some replacement
                # word is the name ("trevor"/"traveller"/...)
                heard = any(w.startswith("trav") for w in block)
                slots[i] = (heard, " ".join(block))
    for i in want:
        slots.setdefault(i, (False, ""))
    return slots


TERMINAL = ".!?…"
TRAIL_PUNCT = re.compile(r"[.,;:!?…]+$")
SOFT = ",;:"


def drop_slots(text: str, drop: set[int]) -> str:
    """Remove unvoiced name tokens, keeping punctuation that belongs to the line.

    A dropped token can carry the sentence-final punctuation
    ("...in full, traveler." -> "...in full."), so its trailing punctuation is
    moved onto the previous token (replacing a trailing comma) when it is
    terminal.  Soft punctuation (a lone comma) is dropped with the token.
    """
    toks = text.split()
    out: List[str] = []
    pending = ""            # leading punctuation of a dropped first token
    for i, tok in enumerate(toks):
        if i not in drop:
            if pending:
                out.append(pending)
                pending = ""
            out.append(tok)
            continue
        if not out:
            # Keep leading punctuation ("...", an opening quote) but never the
            # sentinel itself: it is not punctuation.
            lead = re.match(r"^[^A-Za-z0-9\x00]+", tok)
            if lead:
                pending += lead.group(0)
        m = TRAIL_PUNCT.search(tok)
        tail = m.group(0) if m else ""
        terminal = any(ch in "!?…" for ch in tail) or "." in tail
        if terminal:
            # terminal punctuation: move it, dropping a soft trailing mark
            if out:
                out[-1] = TRAIL_PUNCT.sub("", out[-1]) + tail
        # a lone comma/semicolon is simply dropped with the token
    s = " ".join(out)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"([,;:])\s*([.!?])", r"\2", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    s = re.sub(r"^[,;:]+\s*", "", s)
    return s


def load_lines(limit: int, want_all: bool, seed: int):
    nick, literal = [], []
    for line in RAW.open(encoding="utf-8"):
        parts = _split_record(line)
        if len(parts) < 3:
            continue
        path, char, text = parts[0], parts[1], parts[2]
        if "English" not in char:
            continue
        norm = _normalize(text)
        if not norm:
            continue
        if SENTINEL in norm:
            nick.append((path, char, norm))
        elif re.search(r"\btravell?er\b", norm, re.I):
            literal.append((path, char, norm))
    rng = random.Random(seed)
    rng.shuffle(nick)
    rng.shuffle(literal)
    if not want_all:
        nick, literal = nick[:limit], literal[:limit]
    return nick, literal


def recompute(args) -> int:
    """Re-derive the decisions from the cached hypotheses (no ASR)."""
    rows = [json.loads(l) for l in open(args.cache) if l.strip()]
    for r in rows:
        # Both groups are aligned the same way: the *control* group's names are
        # literal words, so they are promoted to sentinels for the slot test.
        pat = (r"\bTraveler\b" if r["kind"] == "nick"
               else r"\btravell?er\b")
        text = re.sub(pat, SENTINEL, r["ref"], flags=re.I)
        slots = align_slots(text, r["hyp"])
        drop = {k for k, (heard, _) in slots.items() if not heard}
        r["n_slots"] = len(slots)
        r["heard"] = [bool(slots[k][0]) for k in sorted(slots)]
        r["slots"] = {str(k): v[1] for k, v in slots.items()}
        r["new_text"] = drop_slots(text, drop).replace(SENTINEL, "Traveler")
    with open(args.cache, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for kind in ("nick", "literal"):
        sub = [r for r in rows if r["kind"] == kind]
        occ = [h for r in sub for h in r["heard"]]
        if occ:
            print(f"{kind:8s} {len(sub):5d} lines, {len(occ):5d} slots, "
                  f"heard {100.0 * sum(occ) / len(occ):5.1f}%  "
                  f"lines with >=1 unvoiced: "
                  f"{100.0 * sum(1 for r in sub if not all(r['heard'])) / len(sub):5.1f}%")
    # Only {NICKNAME} decisions are applied to the listing; the literal
    # "Traveler" group is a control, not an edit.
    with open(args.out_decisions, "w") as f:
        json.dump({r["path"]: {"kind": r["kind"], "heard": r["heard"],
                               "ref": r["ref"], "new_text": r["new_text"]}
                   for r in rows if r["kind"] == "nick"}, f, indent=1)
    print(f"wrote {args.out_decisions}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40,
                    help="lines per group when not --all")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--cache", default=str(ROOT / "scratch/nickname_audit.jsonl"))
    ap.add_argument("--out-decisions",
                    default=str(ROOT / "scratch/nickname_decisions.json"))
    ap.add_argument("--asr-model", default="Qwen/Qwen3-ASR-0.6B")
    ap.add_argument("--language", default="English")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recompute", action="store_true",
                    help="rebuild slots/new_text from the cache (no ASR)")
    args = ap.parse_args()

    nick, literal = load_lines(args.limit, args.all, args.seed)
    print(f"{len(nick)} NICKNAME lines, {len(literal)} literal-Traveler lines")

    if args.recompute:
        return recompute(args)

    cache_path = Path(args.cache)
    done = {}
    if cache_path.exists():
        for line in cache_path.open():
            line = line.strip()
            if line:
                it = json.loads(line)
                done[it["path"]] = it

    todo = [(p, c, t, "nick") for p, c, t in nick
            if p not in done] + [(p, c, t, "literal") for p, c, t in literal
                                 if p not in done]
    print(f"{len(todo)} to audit ({len(done)} cached)")

    device = args.device or ("cuda:0" if __import__("torch").cuda.is_available()
                             else "cpu")
    asr = Asr(args.asr_model, device, args.language)
    with cache_path.open("a") as fout:
        for i in range(0, len(todo), args.batch_size):
            chunk = todo[i:i + args.batch_size]
            wavs, keep = [], []
            for path, char, text, kind in chunk:
                wav_path = MASTER / path
                if not wav_path.exists():
                    continue
                w, sr = sf.read(wav_path)
                if w.ndim > 1:
                    w = w.mean(axis=1)
                wavs.append(w)
                keep.append((path, char, text, kind, sr))
            if not wavs:
                continue
            hyps = asr.transcribe([to_16k([w], sr)[0]
                                   for (_, _, _, _, sr), w in zip(keep, wavs)])
            for (path, char, text, kind, sr), hyp in zip(keep, hyps):
                slots = align_slots(text, hyp)
                drop = {k for k, (heard, _) in slots.items() if not heard}
                rec = {
                    "path": path, "char": char, "kind": kind,
                    "ref": text.replace(SENTINEL, "Traveler"), "hyp": hyp,
                    "n_slots": len(slots),
                    "heard": [bool(slots[k][0]) for k in sorted(slots)],
                    "slots": {str(k): v[1] for k, v in slots.items()},
                    "new_text": (drop_slots(text, drop).replace(SENTINEL,
                                                                "Traveler")
                                 if kind == "nick" else None),
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                done[path] = rec
            print(f"  {i + len(chunk)}/{len(todo)}", flush=True)

    rows = list(done.values())
    for kind in ("nick", "literal"):
        sub = [r for r in rows if r["kind"] == kind]
        occ = [h for r in sub for h in r["heard"]]
        if occ:
            print(f"{kind:8s} {len(sub):5d} lines, {len(occ):5d} slots, "
                  f"heard {100.0 * sum(occ) / len(occ):5.1f}%  "
                  f"lines with >=1 unvoiced: "
                  f"{100.0 * sum(1 for r in sub if not all(r['heard'])) / len(sub):5.1f}%")

    with Path(args.out_decisions).open("w") as f:
        json.dump({r["path"]: {"kind": r["kind"], "heard": r["heard"],
                               "ref": r["ref"], "new_text": r["new_text"]}
                   for r in rows}, f, indent=1)
    print(f"wrote {args.out_decisions}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
