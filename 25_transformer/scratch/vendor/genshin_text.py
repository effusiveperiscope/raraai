"""Plain-text normalisation for the Genshin voice listing.

Extracted from ``gather2_text.py`` so that it can be imported without running
that module's gathering recipes, and so there is one place to fix transcript
quirks.  The listing is ``path|speaker|text``; the audio is what it is, so every
transcript repair here is about making the *text* match the recording.

Handled quirks:

* a leading ``#`` (the dump's markup escape)
* ``{NICKNAME}`` (player name): replaced by ``player_name`` -- and, when a
  per-line decision table says the slot was not voiced, dropped instead.  The
  English VO says "Traveler" in only ~55 % of these lines; the rest leave the
  slot silent because the game inserts the player's chosen name at runtime.
  ``apply_nickname_repairs`` rewrites a generated listing from such a table.
* ``{F#..}{M#..}`` -> one gender branch
* ``{REALNAME[...]}`` -> ``realname`` (unset = the line is dropped)
* ``{RUBY#...}`` (alternate reading) and ``{SPRITE_PRESET#...}`` -> removed
* rich-text tags -> removed
* ``<color=...>Paimon: </color>`` speaker labels -> removed by default.  They
  are scene metadata; the VO never reads them, and they are the main reason
  multi-speaker lines fail word alignment.  Only colour-wrapped labels are
  treated as labels -- a bare ``Name:`` inside prose is normal punctuation.
* literal ``\\n`` (multi-speaker separator) -> space

Usage::

    from genshin_text import normalize_genshin_text, split_record
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional

# {F#...}{M#...} (or the reverse order) - "branch" is the character after '{'.
GENDER_TAG_RE = re.compile(r"\{([FM])#", re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"\{[^{}]*\}")
# {RUBY#[D]Turnfire} / {RUBY#[S]Iudex} - a ruby annotation printed *above* the
# surrounding word, which is the text actually spoken ("Mal{RUBY#[D]Turnfire}ipo"
# is said "Malipo").  Remove the block, keep the word around it.
RUBY_RE = re.compile(r"\{RUBY#(?:\[[A-Za-z]+\])?[^{}]*\}")
# {REALNAME[ID(1)|HOSTONLY(true)]} - a player-chosen name, not spoken.
REALNAME_RE = re.compile(r"\{REALNAME\[[^{}]*\]\}")
# {SPRITE_PRESET#1108} - inline icon, nothing to say.
SPRITE_RE = re.compile(r"\{SPRITE_PRESET#[^{}]*\}")
# <color=#37FFFF>...</color> and friends.
TAG_RE = re.compile(r"</?(?:color|i|b|u|s|br|size|center)(?:=[^>]*)?>")
# <color=#37FFFF>Paimon: </color> at the start of multi-speaker lines.  The
# label may hold {NICKNAME} ("<color=...>{NICKNAME}: </color>").
SPEAKER_LABEL_RE = re.compile(r"<color=[^>]*>[^<>]{1,40}?:\s*</color>")


def split_record(line: str, max_fields: int = 3) -> List[str]:
    """Split a ``path|label|text`` record on pipes that are outside ``{...}``.

    Genshin speaker/path names can contain placeholders that include a pipe,
    e.g. ``GENSHIN_DATA/#{REALNAME[ID(1)|HOSTONLY(true)]}_English__418.wav``.
    A plain ``str.split('|')`` shreds those records (broken audio path *and*
    broken transcription), so brace-aware splitting is required for Genshin.
    """
    fields: List[str] = []
    current: List[str] = []
    depth = 0
    for ch in line.strip():
        if ch == "{":
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
        if ch == "|" and depth == 0 and len(fields) < max_fields - 1:
            fields.append("".join(current))
            current = []
        else:
            current.append(ch)
    fields.append("".join(current))
    return fields


def _take_brace_block(text: str, start: int) -> "tuple[Optional[str], int]":
    """Return ``(body, end)`` for the ``{...}`` block starting at ``start``."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    return None, len(text)


def _resolve_gender_tags(text: str, gender: str, missing: str) -> str:
    """Keep one branch of each ``{F#...}{M#...}`` pair."""
    home = "F" if gender.lower().startswith("f") else "M"
    out: List[str] = []
    i = 0
    while i < len(text):
        match = GENDER_TAG_RE.match(text, i)
        if not match:
            out.append(text[i])
            i += 1
            continue

        body, end = _take_brace_block(text, i)
        if body is None:  # unterminated - leave the rest untouched
            out.append(text[i:])
            break

        branch = match.group(1).upper()
        chosen = body[2:] if branch == home else None
        i = end

        nxt = GENDER_TAG_RE.match(text, end)
        if nxt and nxt.group(1).upper() != branch:
            paired_body, paired_end = _take_brace_block(text, end)
            if paired_body is not None:
                if chosen is None:
                    chosen = paired_body[2:]
                i = paired_end

        if chosen is None:
            chosen = body[2:] if missing == "keep" else ""
        out.append(chosen)
    return "".join(out)


def normalize_genshin_text(
    text: str,
    *,
    gender: str = "male",
    player_name: str = "Traveler",
    realname: Optional[str] = None,
    missing_gender: str = "keep",
    strip_speaker_labels: bool = True,
    drop_unresolved: bool = True,
) -> Optional[str]:
    """Convert one Genshin transcription into plain spoken text.

    Returns ``None`` when ``drop_unresolved`` is set and unknown ``{...}``
    markup remains (the line cannot be voiced verbatim); otherwise the leftover
    markup is stripped.

    ``strip_speaker_labels`` defaults to **True**: colour-wrapped
    ``Paimon:``-style labels are scene metadata and are never read out, and
    leaving them in makes the transcript claim words the audio does not have
    (measured: multi-speaker lines align 83-92 % of the time with labels and
    29 % when a label and a ``{NICKNAME}`` name both occur).
    """
    if not text:
        return ""

    text = text.strip()
    # A single leading '#' is a markup escape, not spoken text.
    if text.startswith("#"):
        text = text[1:]

    if strip_speaker_labels:
        text = SPEAKER_LABEL_RE.sub(" ", text)

    text = _resolve_gender_tags(text, gender, missing_gender)
    text = text.replace("{NICKNAME}", player_name)
    if realname is not None:
        text = REALNAME_RE.sub(realname, text)
    text = RUBY_RE.sub("", text)
    text = SPRITE_RE.sub("", text)

    if PLACEHOLDER_RE.search(text):
        if drop_unresolved:
            return None
        text = PLACEHOLDER_RE.sub("", text)

    text = TAG_RE.sub("", text)
    text = text.replace("\\n", " ")  # literal backslash-n, not a newline
    text = re.sub(r"\s+", " ", text).strip()
    return text


def genshin_text_normalizer(**kwargs) -> Callable[[str], Optional[str]]:
    """Return a drop-in ``text_transform`` for :func:`normalize_genshin_text`."""
    def normalize(text: str) -> Optional[str]:
        return normalize_genshin_text(text, **kwargs)

    return normalize


def apply_nickname_repairs(filelist: str | Path,
                           decisions: Dict[str, dict],
                           player_name: str = "Traveler") -> dict:
    """Rewrite a generated ``path|sid|text`` listing from a decision table.

    ``decisions`` maps the source path (as it appears in the listing) to
    ``{"ref": <text the audit aligned>, "new_text": <text with unvoiced names
    dropped>}``.  The line is only rewritten when its current text equals
    ``ref`` -- if the normaliser settings changed, the decision no longer
    applies and the line is left alone (and counted as ``stale``).

    Returns ``{"applied": n, "stale": n, "missing": n}``.
    """
    path = Path(filelist)
    lines = path.read_text(encoding="utf-8").splitlines()
    stats = {"applied": 0, "stale": 0, "missing": 0}
    out = []
    seen = set()
    for line in lines:
        parts = split_record(line)
        if len(parts) < 3:
            out.append(line)
            continue
        src, sid, text = parts[0], parts[1], parts[2]
        dec = decisions.get(src)
        if dec is None:
            out.append(line)
            continue
        seen.add(src)
        if text != dec.get("ref"):
            stats["stale"] += 1
            out.append(line)
            continue
        new = dec.get("new_text")
        # An empty result means the line *was* only the name; keep the line
        # rather than emitting an empty transcript (the recording has a call).
        if not new or new == text:
            out.append(line)
            continue
        out.append(f"{src}|{sid}|{new}")
        stats["applied"] += 1
    stats["missing"] = len(set(decisions) - seen)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return stats


def load_nickname_decisions(path: str | Path) -> Dict[str, dict]:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)
