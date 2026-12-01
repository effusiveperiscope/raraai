"""Word-error breakdown for character names vs ordinary words.

Character names are the Genshin character names that occur in the eval refs,
taken from the speaker names in ``filelists_1/genshin_full_eng_linux.txt`` plus
a few manual names/epithets (``Traveler``, ``Rex Lapis``).  Generic role words
that happen to be speaker names (``Sage``, ``Mountain King``, ``"Mother"``) are
excluded, otherwise common nouns get tagged as names.

The point is not a definitive name WER -- the 120-item set has only a couple of
dozen name tokens.  It is to report name and non-name errors separately, with
Wilson intervals, so an aggregate WER change is not mistaken for name quality.

    python scratch/name_error_breakdown.py \
        --base samples/v21_refine_fix --cand samples/v24_temporal_refine
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import math
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES_FILE = ROOT.parent / "25_transformer" / "filelists_1" / \
    "genshin_full_eng_linux.txt"
EXCLUDE = {"Sage", "Mountain King", '"Mother"'}
EXTRA = {"Traveler", "Rex Lapis"}


def norm(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()


def load_names(ref_text: str) -> set[str]:
    names = set()
    if NAMES_FILE.exists():
        for line in NAMES_FILE.read_text().splitlines():
            b = os.path.basename(line.split("|")[0])
            m = re.match(r"(.+?)_English__", b)
            if m:
                names.add(m.group(1))
    names |= EXTRA
    names -= EXCLUDE
    # Keep only names that actually occur in the evaluated references.
    return {n for n in names
            if re.search(r"(?<![A-Za-z])" + re.escape(n) + r"(?![A-Za-z])",
                         ref_text)}


def tag_names(ref: str, names: set[str]) -> tuple[list[str], list[bool]]:
    words = norm(ref)
    tags = [False] * len(words)
    low = [w.lower() for w in words]
    for name in sorted(names, key=lambda x: -len(x)):
        toks = norm(name)
        for i in range(len(low) - len(toks) + 1):
            if low[i:i + len(toks)] == toks:
                tags[i:i + len(toks)] = [True] * len(toks)
    return words, tags


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    z = 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def rows(path: Path) -> dict[str, dict]:
    return {json.loads(line)["tag"]: json.loads(line)
            for line in path.read_text().splitlines() if line.strip()}


def analyze(base_dir: Path, cand_dir: Path) -> dict:
    base = rows(base_dir / "manifest.jsonl")
    cand = rows(cand_dir / "manifest.jsonl")
    names = load_names(" ".join(r["ref"] for r in base.values()))
    stats = {run: collections.Counter() for run in ("base", "cand")}
    subs: collections.Counter = collections.Counter()
    items = []
    for tag in sorted(set(base) & set(cand)):
        words, is_name = tag_names(base[tag]["ref"], names)
        err = {}
        for run, src in (("base", base), ("cand", cand)):
            hyp = norm(src[tag]["hyp"])
            sm = difflib.SequenceMatcher(None, words, hyp)
            e = [False] * len(words)
            for op, i1, i2, j1, j2 in sm.get_opcodes():
                if op == "equal":
                    continue
                for i in range(i1, i2):
                    e[i] = True
                if run == "cand" and any(is_name[i1:i2]):
                    subs[(" ".join(words[i1:i2]), " ".join(hyp[j1:j2]))] += 1
            err[run] = e
        for run, e in err.items():
            for i, wrong in enumerate(e):
                key = "name" if is_name[i] else "other"
                stats[run][key + "_n"] += 1
                stats[run][key + "_e"] += int(wrong)
        items.append({
            "tag": tag,
            "words": len(words),
            "base_errors": sum(err["base"]),
            "cand_errors": sum(err["cand"]),
            "delta_wer": (sum(err["cand"]) - sum(err["base"]))
            / max(len(words), 1),
        })
    report = {"base": str(base_dir), "cand": str(cand_dir),
              "names": sorted(names), "items": items, "substitutions": []}
    for run in ("base", "cand"):
        for kind in ("name", "other"):
            e = stats[run][kind + "_e"]
            n = stats[run][kind + "_n"]
            lo, hi = wilson(e, n)
            report[f"{run}_{kind}"] = {
                "errors": e, "words": n,
                "rate_pct": 100 * e / max(n, 1),
                "ci": [lo, hi],
            }
    report["substitutions"] = [{"ref": a, "hyp": b, "n": n}
                               for (a, b), n in subs.most_common(20)]
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    r = analyze(Path(args.base), Path(args.cand))
    print(f"names: {len(r['names'])}")
    for run in ("base", "cand"):
        for kind in ("name", "other"):
            x = r[f"{run}_{kind}"]
            lo, hi = x["ci"]
            print(f"{run:4s} {kind:5s} {x['errors']:3d}/{x['words']:4d} = "
                  f"{x['rate_pct']:5.1f}%  [{lo:.1f}, {hi:.1f}]")
    print("top name substitutions (cand):")
    for s in r["substitutions"][:10]:
        print(f"  {s['n']}  {s['ref']!r} -> {s['hyp']!r}")
    if args.json:
        Path(args.json).write_text(json.dumps(r, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
