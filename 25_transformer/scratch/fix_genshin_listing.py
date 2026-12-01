"""Repair the canonical Genshin text listing in place, order-preserving.

`MasterDataset/genshin_full_eng_text.txt` (`path|sid|text`) is the listing every
downstream corpus is built from.  Two kinds of transcript poison live in it:

* colour-wrapped speaker labels ("<color=...>Paimon: </color>") that the VO never
  reads, which also make multi-speaker lines fail word alignment;
* ``{NICKNAME}`` mapped to "Traveler" on lines where the VO leaves the slot
  unvoiced (measured: ~40-45 % of them).

Re-running `gather2_text.py` would fix both, but it rebuilds the file in a
different order (the character order came from set iteration), which would move
every clip between train and val downstream.  So this rewrites the *existing*
lines in place:

* a line whose raw source has a speaker label gets the freshly normalised text;
* a line covered by a `{NICKNAME}` decision table gets its `new_text`;
* everything else is left byte-identical (and any unexpected difference is
  reported, not applied).

It is idempotent, writes ``genshin_text_changes.jsonl`` next to the listing, and
can mirror the result to a `_linux` filelist (absolute paths, same order).

Usage (from ``25_transformer``)::

    python scratch/fix_genshin_listing.py --dry-run
    python scratch/fix_genshin_listing.py --write \
        --decisions scratch/nickname_decisions.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
MASTER = Path("/mnt/data/Code/MasterDataset")
sys.path.insert(0, str(MASTER))

from genshin_text import (  # noqa: E402
    SPEAKER_LABEL_RE, normalize_genshin_text, split_record)

NAME_TOK = re.compile(r"^travell?er'?s?$", re.I)


def _content(text: str) -> List[str]:
    """Alphanumeric word sequence, for "nothing but the name changed" checks."""
    return [w for w in re.sub(r"[^A-Za-z0-9' ]+", " ", text).split()]


def raw_texts(master: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in (master / "genshin_list.txt").open(encoding="utf-8"):
        parts = split_record(line)
        if len(parts) < 3:
            continue
        path, char, text = parts[0], parts[1], parts[2]
        if "English" not in char:
            continue
        out[path] = text
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default=str(MASTER))
    ap.add_argument("--listing", default="genshin_full_eng_text.txt")
    ap.add_argument("--decisions", default=None,
                    help="JSON from scratch/audit_nickname.py")
    ap.add_argument("--out-linux", default=str(
        ROOT / "filelists_2/genshin_full_eng_text_linux.txt"),
        help='mirror with absolute paths ("" to skip)')
    ap.add_argument("--changes-log", default="genshin_text_changes.jsonl")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--exceptions",
                    default=str(Path("/mnt/data/Code/MasterDataset")
                                / "genshin_text_exceptions.json"),
                    help="JSON list/dict of paths to leave untouched")
    ap.add_argument("--allow-unchecked", action="store_true",
                    help="apply nickname edits even if words other than the "
                         "name differ (default: skip and report)")
    ap.add_argument("--gender", default="male")
    ap.add_argument("--player-name", default="Traveler")
    args = ap.parse_args()

    master = Path(args.master)
    listing = master / args.listing
    raw = raw_texts(master)
    decisions = {}
    if args.decisions:
        decisions = json.loads(Path(args.decisions).read_text())
        print(f"{len(decisions)} nickname decisions")

    skip = set()
    if args.exceptions and Path(args.exceptions).exists():
        skip = set(json.loads(Path(args.exceptions).read_text()))
        print(f"{len(skip)} exception path(s) left untouched")

    lines = listing.read_text(encoding="utf-8").splitlines()
    out: List[str] = []
    changes: List[dict] = []
    unexpected = 0
    for line in lines:
        parts = split_record(line)
        if len(parts) < 3:
            out.append(line)
            continue
        path, sid, old = parts[0], parts[1], parts[2]
        if path in skip:
            out.append(line)
            continue
        src = raw.get(path)
        if src is None:
            out.append(line)
            continue
        norm = normalize_genshin_text(
            src, gender=args.gender, player_name=args.player_name,
            strip_speaker_labels=True)
        if norm is None:
            out.append(line)  # previously kept, now unresolvable: leave alone
            continue
        dec = decisions.get(path)
        has_label = bool(SPEAKER_LABEL_RE.search(src))
        new: Optional[str] = None
        reason = ""
        if has_label:
            new, reason = norm, "speaker_label"
        if dec and dec.get("ref") == norm and dec.get("new_text"):
            # The edit may only *delete* name tokens: every word of the new
            # text must already appear, in order, in the old one (literal
            # "Traveler" mentions elsewhere are allowed to stay).
            base = _content(old)
            got = _content(dec["new_text"])
            it = iter(base)
            is_sub = all(any(w == x for x in it) for w in got)
            if (not is_sub or len(got) > len(base)) and not args.allow_unchecked:
                # Never rewrite content; only the name may disappear.
                unexpected += 1
                out.append(line)
                continue
            new, reason = dec["new_text"], "nickname_unvoiced"
        if new is None:
            if norm != old:
                unexpected += 1
            out.append(line)
            continue
        if new == old:
            out.append(line)
            continue
        out.append(f"{path}|{sid}|{new}")
        changes.append({"path": path, "reason": reason,
                        "old": old, "new": new})

    print(f"{len(lines)} lines; {len(changes)} changed "
          f"({sum(1 for c in changes if c['reason']=='speaker_label')} labels, "
          f"{sum(1 for c in changes if c['reason']=='nickname_unvoiced')} "
          f"nickname drops); {unexpected} unexplained differences left alone")
    if changes[:1]:
        for c in changes[:3]:
            print(f"  [{c['reason']}] {c['path']}")
            print(f"    - {c['old'][:100]}")
            print(f"    + {c['new'][:100]}")

    if not args.write:
        print("dry run; pass --write")
        return 0

    listing.write_text("\n".join(out) + "\n", encoding="utf-8")
    (master / args.changes_log).write_text(
        "\n".join(json.dumps(c) for c in changes) + "\n", encoding="utf-8")
    print(f"wrote {listing} and {args.changes_log}")
    if args.out_linux:
        linux = Path(args.out_linux)
        linux.parent.mkdir(parents=True, exist_ok=True)
        prefix = str(master)
        rel: List[str] = []
        for line in out:
            p = split_record(line)
            if len(p) >= 2 and not p[0].startswith("/"):
                rel.append("|".join([os.path.join(prefix, p[0])] + p[1:]))
            else:
                rel.append(line)
        linux.write_text("\n".join(rel) + "\n", encoding="utf-8")
        print(f"wrote {linux}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
