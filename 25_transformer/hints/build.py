#!/usr/bin/env python3
"""Build per-clip conditioning tensors (``.cond``) for the stage-2 transformer.

Reads the stage-2 filelists written by ``2_preprocess.py`` and writes a sibling
``<base>.cond`` next to each ``<base>.phone_ids``.  The default (clip-level) run
needs only artefacts that already exist in the repo:

    <wave_dir>/<base>.wave    48 kHz float32 waveform (1_preprocess.py)
    <wave_dir>/<base>.f0      100 Hz f0 in Hz, 0 = unvoiced (1_preprocess.py)
    filelists_2/*.txt         ``audio_path|sid|transcript``

When a corpus has no stage-1 tensors on this box, ``--source-filelist`` supplies
its own audio as an equivalent input for intensity (``--audio-fallback``, on by
default), plus the transcripts the optional word passes need.

Four modes, all merging into the same ``<base>.cond``:

    (default)         clip-level hints: intensity and register (``semantic`` is
                      still writable via ``--hints`` but no longer consumed)
    --words           per-word timing/pitch + Hints V2 pitch anchors, from the
                      Qwen forced aligner.  Sequential on ``--device``; needs
                      ``--source-filelist`` (the aligner is given the transcript,
                      so no ASR runs) and audio (the .wave or its fallback).
    --word-bert       per-word ``bert-base-uncased`` states, text only.  Needs
                      the ``--words`` fields, ``--source-filelist`` and
                      transformers; no audio and no aligner.
    --fit-edges-only  compute nothing: read every existing .cond and fit the
                      equal-frequency level edges into ``hints.json`` (the step
                      a sharded build needs afterwards).

Produced fields (all optional; the dataset treats a missing key as "hint not
provided").  Continuous values are bucketed by the dataset at load time, so the
level counts stay a config change, never a re-run:

    version           int               2 (current layout; word fields/anchors if written)
    n_phone           int               phone_ids.numel(), the staleness anchor
    intensity         float32(1)        calibrated + whisper-gated DSP score, 1..9
    register_st       float32(1)        utterance voiced-median f0, semitones re: 100 Hz
    semantic          float16(384)      legacy bge-small-en-v1.5 sentence CLS
                                        (still writable, no longer consumed)
    phone_word_idx    int16(n_phone)    word index of each phone               [--words]
    word_start_f      int32(n_word)     word start, code frames                [--words]
    word_slot_f       int32(n_word)     start-to-start slot, code frames       [--words]
    pitch_word_st     float16(n_word)   word voiced-mean st re the utterance   [--words]
    pitch_word_voiced bool(n_word)                                             [--words]
    pitch_anchors_st  float16(n_word, A) anchor values, st                     [--words]
    pitch_anchors_pos float16(n_word, A) anchor positions, word fraction       [--words]
    pitch_anchor_n    int8(n_word)       valid anchors; 0 = unvoiced           [--words]
    word_bert         float16(n_word, 768) per-word BERT last-hidden mean      [--word-bert]

``hints.json`` (next to the first ``--filelist``, or ``--hints-json``) records
the DSP provenance, coverage, the per-hint level ``edges`` and the ``--words``
layout (aligner id, code frame rate, pitch edges/slot buckets, anchor count and
detector settings) plus the ``--word-bert`` model/dim.  With
``--relative-register`` the register edges are fitted on the deviation from each
speaker's median and one offset per speaker is stored in
``levels.register.speaker_means``; the ``.cond`` values themselves stay absolute.

``--skip-existing`` reuses a ``.cond`` that already holds every requested key
(for ``--words`` that includes the anchor keys, so a v1 file is rebuilt), and
``--force`` redoes the word fields on top of that.  Every stage writes
incrementally (audio in waves of ``FLUSH_EVERY`` clips, then each clip's words
as soon as they align), so an interrupted multi-hour run loses minutes and
resumes from disk.  A partial run (``--limit`` or reused clips) keeps the
existing level edges instead of refitting corpus-wide quantiles from a subset.

Usage::

    # spot check on 5 clips (writes <base>.cond next to the tensors)
    python hints/build.py --filelist data/genshin_plus_extras/val_stage2.txt \
        --wave-dir data/genshin_full_stage1 \
        --source-filelist filelists_2/genshin_full_eng_text_linux.txt \
        --limit 5

    # full corpus, 8 workers, edges fitted over the union of both splits
    python hints/build.py \
        --filelist data/genshin_plus_extras/train_stage2.txt \
                   data/genshin_plus_extras/val_stage2.txt \
        --wave-dir data/genshin_full_stage1 data/mlp_stage1 \
        --source-filelist filelists_2/genshin_full_eng_text_linux.txt \
                   filelists_2/mlp_linux.txt \
        --workers 8

    # word fields / anchors (hours; --skip-existing resumes), then BERT states
    python hints/build.py ... --words --pitch-anchors 3 --device cuda:0
    python hints/build.py ... --word-bert --device cuda:0

    # after a sharded build: fit the corpus-wide edges from every .cond
    python hints/build.py ... --fit-edges-only --relative-register
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Sequence

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from hints.levels import (DEFAULT_PITCH_ANCHORS, DEFAULT_PITCH_EDGES,
                          DEFAULT_SLOT_BUCKETS, PITCH_ANCHOR_SMOOTH_FRAMES,
                          PITCH_ANCHOR_TOLERANCE_ST)

COND_SUFFIX = ".cond"
PHONE_SUFFIX = ".phone_ids"
WAVE_SUFFIX = ".wave"
F0_SUFFIX = ".f0"

# ``dsp_features.py`` hard-codes a 16 kHz analysis grid (STFT hop and the Praat
# pitch pass), while the stage-1 ``.wave`` tensors are 48 kHz
# (``data.sampling_rate`` in configs/base.yaml).
WAVE_SR = 48000
INTENSITY_SR = 16000

#: Register reference: 100 Hz = 0 st, so an octave is 12 st.  Chosen because
#: corpus median voiced f0 sits well above it (~200-280 Hz), so stored values
#: straddle zero instead of being all-positive.
F0_REF_HZ = 100.0

DEFAULT_SEMANTIC_MODEL = "BAAI/bge-small-en-v1.5"
#: Lives *inside* the package on purpose: `pretrain/` is dockerignored (and
#: holds multi-GB checkpoints), so a model kept there would neither ship in the
#: image nor be safely `git add`-able next to the code that needs it.
DEFAULT_MODEL = os.path.join(_HERE, "models", "dsp_intensity",
                             "tier1_augmented.pkl")

HINT_KEYS = ("intensity", "register", "semantic")
#: What a plain run computes.  ``semantic`` stays *valid* (``--hints
#: semantic`` still works and old corpora carry the key) but is no longer
#: consumed by the model -- the sentence CLS was removed in V2.2 -- so it is
#: not worth the bge pass by default.
DEFAULT_HINT_KEYS = ("intensity", "register")
#: hint name -> key in the ``.cond`` dict
COND_KEYS = {"intensity": "intensity", "register": "register_st",
             "semantic": "semantic"}

#: ``.cond`` keys written by the word pass (``--words``).  ``n_phone`` (written
#: alongside) is the staleness anchor: ``dataset_codes.py`` refuses the word
#: fields when it does not equal ``phone_ids.numel()``.
WORD_KEYS = ("phone_word_idx", "word_start_f", "word_slot_f",
             "pitch_word_st", "pitch_word_voiced",
             # Hints V2 per-word pitch anchors (see hints/levels.py).  A v1
             # file has none of these and is read by the dataset as one anchor
             # at pos=0.5, so `--skip-existing --words` must *not* consider
             # such a file complete.
             "pitch_anchors_st", "pitch_anchors_pos", "pitch_anchor_n")



# --------------------------------------------------------------------------- #
# filelists
# --------------------------------------------------------------------------- #
def read_stage2_filelist(paths: Sequence[str]) -> List[dict]:
    """Read ``phone_ids|spec_codes|pitch_codes|sid`` lines (deduped by path)."""
    items: List[dict] = []
    seen = set()
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or "longform" in line:
                    continue
                parts = line.split("|")
                if len(parts) < 4 or parts[0] in seen:
                    continue
                seen.add(parts[0])
                items.append({"phone_ids": parts[0], "sid": parts[3]})
    return items


def read_transcripts(paths: Optional[Sequence[str]]) -> Dict[str, str]:
    """Map ``basename(audio_path) -> transcript`` from ``path|sid|text`` lists."""
    out: Dict[str, str] = {}
    for path in paths or ():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("|")
                if len(parts) < 3:
                    continue
                text = parts[2].strip()
                if text:
                    out[os.path.basename(parts[0])] = text
    return out


def read_source_audio(paths: Optional[Sequence[str]]) -> Dict[str, str]:
    """Map ``basename(audio_path) -> audio_path`` from the source filelists.

    Used as an optional fallback for clips whose stage-1 ``.wave`` is not on
    this box (e.g. corpora that were only ever code-encoded here).  The
    intensity hint is defined on the waveform, so the source file is an
    equivalent input -- ``load_audio_48k`` resamples it.
    """
    out: Dict[str, str] = {}
    for path in paths or ():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("|")
                if not parts or not parts[0].strip():
                    continue
                out[os.path.basename(parts[0])] = parts[0]
    return out


def clip_base(phone_path: str) -> str:
    """``.../X.wav.phone_ids`` -> ``X.wav`` (the shared tensor stem)."""
    name = os.path.basename(phone_path)
    if name.endswith(PHONE_SUFFIX):
        return name[: -len(PHONE_SUFFIX)]
    return os.path.splitext(name)[0]


def cond_path(phone_path: str, out_dir: Optional[str] = None) -> str:
    """Sibling ``<base>.cond`` (or ``out_dir/<base>.cond``)."""
    if out_dir is None:
        stem = (phone_path[: -len(PHONE_SUFFIX)]
                if phone_path.endswith(PHONE_SUFFIX)
                else os.path.splitext(phone_path)[0])
        return stem + COND_SUFFIX
    return os.path.join(out_dir, clip_base(phone_path) + COND_SUFFIX)


def find_sidecar(dirs: Sequence[str], base: str, suffix: str) -> Optional[str]:
    """First existing ``<dir>/<base><suffix>``.

    A linear probe over a handful of directories rather than an index over
    ~1e5 files per directory: ``os.path.exists`` is cheap and the corpus spans
    one tensor directory per source corpus.
    """
    for d in dirs:
        p = os.path.join(d, base + suffix)
        if os.path.exists(p):
            return p
    return None


# --------------------------------------------------------------------------- #
# per-clip audio hints (the expensive, parallelisable part)
# --------------------------------------------------------------------------- #
_MODEL = None  # DSPIntensityModel, one per worker process


def init_worker(model_path: str) -> None:
    """Worker initialiser: make the ported modules importable, load the model."""
    for p in (_HERE, _ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)
    get_dsp_model(model_path)


def _load_tensor(path: str):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_audio_48k(path: str) -> np.ndarray:
    """Load a waveform: a stage-1 ``<base>.wave`` tensor or any source audio.

    Source audio is resampled to 48 kHz by librosa. The DSP features peak-
    normalise and then analyse at 16 kHz, so the fallback path yields the same
    hint as the tensor path (verified in ``hints/verify_dsp.py``).
    """
    if path.endswith(WAVE_SUFFIX):
        return np.asarray(_load_tensor(path), dtype=np.float32).reshape(-1)
    import librosa
    wave, _ = librosa.load(path, sr=WAVE_SR, mono=True)
    return np.asarray(wave, dtype=np.float32).reshape(-1)


def get_dsp_model(model_path: Optional[str] = None):
    """The process-wide DSP model, loaded on first use.

    Cached in ``_MODEL`` so the worker pool (initialised once) and an inference
    caller asking for several hints per clip load it only once.
    """
    global _MODEL
    if _MODEL is None:
        from hints.model_io import load_dsp_model
        _MODEL = load_dsp_model(model_path or DEFAULT_MODEL)
    return _MODEL


def intensity_from_wave_array(wave, sr: int = WAVE_SR) -> float:
    """Calibrated, whisper-gated DSP intensity score (1-9) for a waveform.

    ``dsp_features`` assumes a 16 kHz analysis grid, so the resample is
    mandatory.  Measured on a real stage-1 clip: the predicted score moves by
    <0.05 across ``soxr_hq`` / ``kaiser_best`` / ``polyphase`` relative to the
    score computed from the upstream 16 kHz features, against a model MAE of
    0.59 -- i.e. the resampler choice is immaterial to the hint.
    """
    import librosa
    import pandas as pd
    from dsp_features import extract

    model = get_dsp_model()
    w = np.asarray(wave, dtype=np.float32).reshape(-1)
    if w.size == 0:
        raise ValueError("empty waveform")
    if sr != INTENSITY_SR:
        w = librosa.resample(w, orig_sr=sr, target_sr=INTENSITY_SR,
                             res_type="soxr_hq")
    feats = extract(w, tier=model.tier, all_features=True)
    return float(model.predict(pd.DataFrame([feats]))[0])


def intensity_from_wave(wave_path: str) -> float:
    """Intensity for a file: ``<base>.wave`` (48 kHz) or source audio."""
    return intensity_from_wave_array(load_audio_48k(wave_path))


def register_from_f0_array(f0) -> float:
    """Utterance register: voiced-median f0 in semitones re: :data:`F0_REF_HZ`.

    Median rather than mean, matching ``pitch_correlation.py`` upstream: the
    voiced *mean* in Hz is dominated by the highest frames, so one vibrato
    excursion or an RMVPE octave error moves it much more than it moves the
    perceptual register.  On 40 val clips the two agree closely (std 9.79 vs
    9.91 st, no clip with mean/median > 1.3), so this is a robustness choice,
    not a change of meaning.
    """
    f = np.asarray(f0, dtype=np.float64).reshape(-1)
    voiced = f[f > 0]
    if voiced.size == 0:
        return float("nan")
    return float(12.0 * math.log2(float(np.median(voiced)) / F0_REF_HZ))


def register_from_f0(f0_path: str) -> float:
    """Register for a file: a stage-1 ``<base>.f0`` (100 Hz, 0 = unvoiced)."""
    return register_from_f0_array(_load_tensor(f0_path))


def audio_hints(job):
    """Worker entry: ``(base, wave_path, f0_path) -> (base, values, errors)``."""
    base, wave_path, f0_path = job
    values: Dict[str, float] = {}
    errors: Dict[str, str] = {}
    if wave_path is not None:
        try:
            values["intensity"] = intensity_from_wave(wave_path)
        except Exception as exc:  # keep the batch going; report per field
            errors["intensity"] = f"{type(exc).__name__}: {exc}"
    if f0_path is not None:
        try:
            values["register"] = register_from_f0(f0_path)
        except Exception as exc:
            errors["register"] = f"{type(exc).__name__}: {exc}"
    return base, values, errors


# --------------------------------------------------------------------------- #
# semantic embedding (optional; needs transformers + the bge weights)
# --------------------------------------------------------------------------- #
def encode_semantics(texts: Sequence[str],
                     model_name: str = DEFAULT_SEMANTIC_MODEL,
                     device: Optional[str] = None,
                     batch_size: int = 32):
    """L2-normalised CLS embeddings, float16 -- same recipe as
    ``scratch/bge_embeddings.py`` (``model_output[0][:, 0]`` then normalise), so
    a vector computed here and one computed at inference are interchangeable."""
    if not texts:
        return None
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    outs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(list(texts[i:i + batch_size]), padding=True, truncation=True,
                  max_length=512, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
        emb = F.normalize(out[0][:, 0], p=2, dim=1)
        outs.append(emb.to(torch.float16).cpu())
    del model
    return torch.cat(outs, dim=0)


# --------------------------------------------------------------------------- #
# bin edges / writing
# --------------------------------------------------------------------------- #
def quantile_edges(values: Sequence[float], n_levels: int):
    """Equal-frequency edges for ``n_levels`` buckets. Returns ``(edges, stats)``.

    Equal-frequency rather than equal-width on the 1-9 scale on purpose: the DSP
    regression output is compressed (measured on the upstream val slice:
    ``dsp ~ 2.07 + 0.51 * label``, std 0.71 vs label 0.93), so fixed-width bins
    would leave most of the level table unused.  The dataset buckets with
    ``searchsorted``, so the edges only have to be monotone.
    """
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)],
                   dtype=np.float64)
    if n_levels < 2 or v.size < n_levels:
        return None, {"n": int(v.size)}
    qs = np.linspace(0.0, 1.0, n_levels + 1)[1:-1]
    edges = [float(x) for x in np.quantile(v, qs)]
    stats = {
        "n": int(v.size),
        "min": float(v.min()),
        "p1": float(np.quantile(v, 0.01)),
        "median": float(np.quantile(v, 0.5)),
        "p99": float(np.quantile(v, 0.99)),
        "max": float(v.max()),
        "mean": float(v.mean()),
        "std": float(v.std()),
    }
    return edges, stats


def speaker_mean_register(pairs) -> dict:
    """``{str(sid): mean register_st}`` from ``(sid, value)`` pairs.

    Only finite values contribute; a speaker with no voiced clip at all is
    simply absent (and then maps to a 0.0 offset everywhere).
    """
    acc = {}
    for sid, value in pairs:
        if value is None or not np.isfinite(value):
            continue
        acc.setdefault(str(int(sid)), []).append(float(value))
    return {k: float(np.mean(v)) for k, v in acc.items() if v}


def relative_register_values(pairs, speaker_means) -> list:
    """Residual ``value - mean[sid]`` for every finite ``(sid, value)`` pair."""
    out = []
    for sid, value in pairs:
        if value is None or not np.isfinite(value):
            continue
        out.append(float(value) - float(speaker_means.get(str(int(sid)), 0.0)))
    return out


def fit_level_spec(name, collected, n_levels, relative_register):
    """``(levels.<name> dict or None, stats)`` for one hint.

    ``collected`` is a list of floats for ``intensity`` and a list of
    ``(sid, value)`` pairs for ``register``.  With ``relative_register`` the
    register edges are fitted on ``value - mean[sid]`` and the per-speaker
    means are stored next to them, which is what makes a level id
    speaker-relative at load time (``hints.levels.register_rel_st``).

    Why relative at all: measured on the Genshin train split the absolute
    register is **79 % between-speaker variance** (ICC(1) = 0.794), i.e.
    mostly a second, coarser speaker id -- redundant with ``spk_emb`` and, as
    an oracle, confounded with it.  The residual is the per-utterance part a
    single per-speaker vector cannot express.  See ``HINTS_PLAN.md`` §8.5.
    """
    means = None
    if name == "register":
        if relative_register:
            means = speaker_mean_register(collected)
            values = relative_register_values(collected, means)
            unit = "semitones re the speaker's median f0"
        else:
            values = [v for _, v in collected]
            unit = "semitones re 100 Hz"
    else:
        values = list(collected)
        unit = "calibrated 1-9 score"
    edges, stats = quantile_edges(values, n_levels)
    if edges is None:
        return None, stats
    spec = {"n_levels": n_levels, "edges": edges, "stats": stats, "unit": unit}
    if means:
        spec["speaker_means"] = means
    return spec, stats


def phone_count(phone_path: str) -> Optional[int]:
    """``phone_ids`` length by header read -- used as the staleness anchor."""
    try:
        t = torch.load(phone_path, map_location="cpu", weights_only=True,
                       mmap=True)
        return int(t.numel())
    except Exception:
        return None


def cond_has(path: str, keys: Sequence[str]) -> bool:
    """True if ``path`` exists, loads, and holds every one of ``keys``."""
    if not os.path.exists(path):
        return False
    try:
        rec = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        return False
    return all(k in rec for k in keys)


#: Sanity ceiling for one ``.cond``.  A real file is a few hundred bytes of
#: tensors plus ``torch.save``'s container overhead (~10 KB measured); the
#: largest legitimate clip (455 phones) is ~8 KB.  Anything bigger means a
#: tensor is still a view of a large storage -- see `write_cond`.
MAX_COND_BYTES = 4 << 20

#: Clips to accumulate before writing during the audio stage. Small enough that
#: an interruption costs minutes, large enough that the per-file `torch.save`
#: does not dominate (151k clips / 2000 = 76 flush waves).
FLUSH_EVERY = 2000


def write_cond(path: str, record: dict) -> None:
    """Atomic ``torch.save`` (a killed run never leaves a truncated ``.cond``).

    Every tensor is cloned first, because ``torch.save`` serialises a tensor's
    **whole underlying storage**, not just the view: storing one clip's
    384-d ``semantic`` embedding as a row of the batched ``(n_clips, 384)``
    matrix wrote the *entire corpus* matrix into every file -- 116.5 MB per
    ``.cond`` on the 151 653-clip corpus (``440 GB`` for the first 3.8 k clips,
    which filled the disk) instead of 8 KB.  ``clone`` gives each tensor its
    own minimal storage; the check below turns any recurrence into a loud
    failure instead of a full volume.
    """
    record = {k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
              for k, v in record.items()}
    tmp = path + ".tmp"
    torch.save(record, tmp)
    size = os.path.getsize(tmp)
    if size > MAX_COND_BYTES:
        os.remove(tmp)
        raise RuntimeError(
            f"{os.path.basename(path)}: refusing to write a "
            f"{size / 1e6:.1f} MB .cond (limit {MAX_COND_BYTES / 1e6:.0f} MB); "
            "a hint tensor is sharing a large storage, not owning its own "
            f"({path}).")
    os.replace(tmp, path)


def validate_device(device):
    """Normalise and validate ``--device`` *before* anything heavy loads.

    A mistyped id (``cuda0``, ``cuda:1`` on a one-GPU box) otherwise only
    surfaces when the first model is moved onto it -- i.e. after a few GB of
    weights are loaded -- and in a multi-hour run that is easy to mistake for
    "the pass is slow". Fails in a millisecond instead, listing what is valid.
    """
    raw = device
    if device is None or str(device).strip().lower() in ("", "auto"):
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    d = str(device).strip()
    if d == "cpu":
        return "cpu"
    if not (d == "cuda" or d.startswith("cuda:")):
        raise SystemExit(
            f"--device {raw!r} is not a device (expected 'cpu' or 'cuda[:N]')")
    if not torch.cuda.is_available():
        raise SystemExit(
            f"--device {raw!r}: CUDA is not available on this host "
            "(use '--device cpu', or fix the driver)")
    try:
        idx = (torch.cuda.current_device() if d == "cuda"
               else int(d.split(":", 1)[1]))
    except ValueError:
        raise SystemExit(
            f"--device {raw!r}: the index must be an integer, e.g. cuda:0")
    n = torch.cuda.device_count()
    if not 0 <= idx < n:
        raise SystemExit(
            f"--device {raw!r}: this host has {n} CUDA device(s) "
            f"(valid: cuda:0..cuda:{n - 1})")
    return f"cuda:{idx}"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def load_extractor(args):
    """Build the aligner-backed ``FeatureExtractor`` for ``--words`` (lazy).

    Loads Qwen3-ASR (for the tokenizer/processor) + the forced aligner, i.e.
    several GB, so it is built only when the first clip actually needs it.
    ``basicConfig`` runs first because importing ``features`` drags in vendored
    code that turns the root logger to DEBUG (AGENTS.md footgun #18).
    """
    import logging

    logging.basicConfig(level=logging.WARNING)
    from omegaconf import OmegaConf

    from features import FeatureExtractor

    hp = OmegaConf.load(args.config)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    return FeatureExtractor(hp=hp, device=device, load_qwen=True)


def fit_edges_from_conds(items, args, hints) -> int:
    """Fit the level edges from the ``.cond`` files already on disk.

    A sharded/multi-GPU run writes the tensors with ``--no-edges`` (a shard only
    sees its slice, so its quantiles would not be the corpus's), and this pass
    then fits them from the whole corpus without touching audio or the models.
    It also doubles as a coverage report: it prints how many clips have each
    hint.
    """
    hints_json = args.hints_json or os.path.join(
        os.path.dirname(args.filelist[0]) or ".", "hints.json")
    previous = {}
    if os.path.exists(hints_json):
        try:
            with open(hints_json, "r", encoding="utf-8") as f:
                previous = json.load(f) or {}
        except Exception:
            previous = {}
    doc = {"version": 2, "created_by": "hints/build.py",
           "levels": dict(previous.get("levels") or {}),
           "dsp": previous.get("dsp"), "semantic": previous.get("semantic"),
           "words": previous.get("words")}

    collected = {"intensity": [], "register": []}
    have_words = 0
    for it in items:
        path = cond_path(it["phone_ids"], args.out_dir)
        if not os.path.exists(path):
            continue
        try:
            rec = torch.load(path, map_location="cpu", weights_only=True,
                             mmap=True)
        except Exception:
            continue
        if "phone_word_idx" in rec:
            have_words += 1
        for key in ("intensity", "register"):
            value = rec.get(COND_KEYS[key])
            if value is None:
                continue
            value = float(np.asarray(value).reshape(-1)[0])
            if np.isfinite(value):
                # register keeps the speaker id: ``--relative-register`` needs
                # it to subtract the speaker's own mean before fitting edges.
                collected[key].append((it["sid"], value) if key == "register"
                                      else value)

    for name, n_levels in (("intensity", args.n_intensity_levels),
                           ("register", args.n_register_levels)):
        if name not in hints:
            continue
        spec, stats = fit_level_spec(name, collected[name], n_levels,
                                     args.relative_register)
        if spec is None:
            print(f"WARNING: only {stats.get('n', 0)} {name} value(s); cannot "
                  f"fit {n_levels} edges")
            continue
        doc["levels"][name] = spec
    if args.relative_register:
        means = (doc["levels"].get("register") or {}).get("speaker_means") or {}
        print(f"register is relative to the speaker median: {len(means)} "
              f"speaker offset(s) recorded in {hints_json}")
    doc["coverage"] = {"clips_read": len(items),
                       "with_intensity": len(collected["intensity"]),
                       "with_register": len(collected["register"]),
                       "with_words": have_words}
    if os.path.dirname(hints_json):
        os.makedirs(os.path.dirname(hints_json), exist_ok=True)
    with open(hints_json, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    print(f"fit edges from {len(items)} clip(s): intensity "
          f"{len(collected['intensity'])}, register "
          f"{len(collected['register'])}, words {have_words}")
    print(f"  wrote {hints_json}")
    return 0


def run_word_bert(items: Sequence[dict], args) -> int:
    """Per-word BERT states -> ``<base>.cond["word_bert"]`` (Hints V2.1).

    The sentence CLS is dead weight (HINTS_PLAN.md §11), but *word*-level
    states are not: on 30 k words, ``bert-base-uncased`` last-hidden-state means
    add +0.018 out-of-fold R2 to word duration/pitch/range **beyond** the phone
    sequence (POS +0.010, bge token states +0.007, and both the sentence CLS and
    a hashed-spelling lexical control sit at ~0.001).  The gain keeps growing to
    ~256 dims, so the full 768 are stored and the model learns the projection
    (``transformer.hint_word_sem``).

    Alignment is free: the words come from the transcript reduced exactly like
    the forced aligner's tokens (``features.transcript_words``), and the
    ``.cond`` already stores ``phone_word_idx`` for those words.  A clip whose
    counts disagree is skipped (its word fields are stale), never guessed.

    Writes each clip as soon as it is computed, so an interrupted run loses
    minutes, and ``--skip-existing`` resumes.
    """
    import collections

    import numpy as np
    from features import transcript_words

    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError:                       # pragma: no cover
        print("transformers is required for --word-bert")
        return 2

    device = validate_device(args.device)
    transcripts = read_transcripts(args.source_filelist)
    hints_json = args.hints_json or os.path.join(
        os.path.dirname(args.filelist[0]) or ".", "hints.json")

    tok = AutoTokenizer.from_pretrained(args.word_bert_model)
    model = AutoModel.from_pretrained(args.word_bert_model).to(device).eval()
    if device != "cpu":
        model.to(device)

    jobs, reasons = [], collections.Counter()
    for it in items:
        base = clip_base(it["phone_ids"])
        cond = cond_path(it["phone_ids"], args.out_dir)
        text = transcripts.get(base)
        if not text:
            reasons["no transcript"] += 1
            continue
        if not os.path.exists(cond):
            reasons["no .cond"] += 1
            continue
        try:
            rec = torch.load(cond, map_location="cpu", weights_only=True,
                             mmap=True)
        except Exception:
            reasons["unreadable .cond"] += 1
            continue
        if "phone_word_idx" not in rec or "word_start_f" not in rec:
            reasons["no word fields"] += 1
            continue
        if args.skip_existing and "word_bert" in rec:
            reasons["reused"] += 1
            continue
        words = [w for w, _ in transcript_words(text)]
        n_word = int(rec["word_start_f"].numel())
        n_phone = int(rec["n_phone"]) if "n_phone" in rec else -1
        if not words or n_word != len(words):
            reasons["word count != transcript"] += 1
            continue
        stored = torch.load(it["phone_ids"], map_location="cpu",
                            weights_only=True).reshape(-1).numel()
        if n_phone != stored:
            reasons["n_phone != phone_ids"] += 1
            continue
        jobs.append({"base": base, "cond": cond, "rec": rec, "words": words})
    if reasons:
        print("word bert: " + "  ".join(f"{k} {v}" for k, v in
                                        reasons.most_common()))
    print(f"word bert: {len(jobs)} clip(s) to compute "
          f"({args.word_bert_model})")
    if not jobs:
        return 0

    dim = None
    written = 0
    batch = max(int(args.word_bert_batch), 1)
    for start in range(0, len(jobs), batch):
        chunk = jobs[start:start + batch]
        enc = tok([j["words"] for j in chunk], is_split_into_words=True,
                  return_tensors="pt", padding=True, truncation=True,
                  max_length=256).to(device)
        with torch.no_grad():
            hidden = model(**enc).last_hidden_state.float().cpu().numpy()
        for b, job in enumerate(chunk):
            word_ids = enc.word_ids(batch_index=b)
            vec = np.zeros((len(job["words"]), hidden.shape[-1]),
                           dtype=np.float32)
            buckets = collections.defaultdict(list)
            for j, wid in enumerate(word_ids):
                if wid is not None:
                    buckets[wid].append(j)
            for w, js in buckets.items():
                if w < vec.shape[0]:
                    vec[w] = hidden[b, js].mean(0)
            if not buckets:
                continue
            dim = int(vec.shape[1])
            rec = dict(job["rec"])            # mmap view -> real tensors on save
            rec["word_bert"] = torch.from_numpy(vec).to(torch.float16)
            write_cond(job["cond"], rec)
            written += 1
        if (start // batch) % 10 == 0:
            print(f"  {written}/{len(jobs)} clip(s) written", flush=True)

    # provenance (merge: never drop the edges/speaker means another pass fitted)
    doc = {}
    if os.path.exists(hints_json):
        try:
            with open(hints_json, "r", encoding="utf-8") as f:
                doc = json.load(f) or {}
        except Exception:
            doc = {}
    words_doc = dict(doc.get("words") or {})
    words_doc["word_bert"] = {
        "model": str(args.word_bert_model),
        "dim": int(dim or 0),
        "pooling": "mean over wordpiece last_hidden_state",
        "dtype": "float16",
        "unit": "one vector per word, repeated over the word's phones",
    }
    doc["words"] = words_doc
    if os.path.dirname(hints_json):
        os.makedirs(os.path.dirname(hints_json), exist_ok=True)
    with open(hints_json, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    print(f"word bert: wrote {written} .cond file(s), dim {dim}; "
          f"provenance -> {hints_json}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--filelist", nargs="+", required=True,
                   help="stage-2 filelists (phone_ids|spec_codes|pitch_codes|sid)")
    p.add_argument("--wave-dir", nargs="*", default=[],
                   help="directories holding <base>.wave / <base>.f0 (stage-1 "
                        "tensor dirs). Required for intensity/register.")
    p.add_argument("--source-filelist", nargs="*", default=[],
                   help="path|sid|transcript filelists. Required for semantic; "
                        "also the source of the audio fallback below.")
    p.add_argument("--audio-fallback", dest="audio_fallback",
                   action="store_true", default=True,
                   help="when <base>.wave/.f0 is not in --wave-dir, read the "
                        "clip's own audio from --source-filelist instead of "
                        "skipping the intensity hint (default: on)")
    p.add_argument("--no-audio-fallback", dest="audio_fallback",
                   action="store_false",
                   help="never read source audio; only use --wave-dir tensors")
    p.add_argument("--out-dir", default=None,
                   help="write every .cond here instead of next to phone_ids")
    p.add_argument("--hints", default=",".join(DEFAULT_HINT_KEYS),
                   help="comma list of intensity,register,semantic")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="DSP intensity .pkl (see hints/README.md)")
    p.add_argument("--semantic-model", default=DEFAULT_SEMANTIC_MODEL)
    p.add_argument("--semantic-batch", type=int, default=32)
    p.add_argument("--device", default=None,
                   help="device for the sentence encoder (default: cuda if any)")
    p.add_argument("--hints-json", default=None,
                   help="default: <dirname(filelist[0])>/hints.json")
    p.add_argument("--n-intensity-levels", type=int, default=8)
    p.add_argument("--n-register-levels", type=int, default=5)
    p.add_argument("--relative-register", action="store_true",
                   help="fit the register edges on the *deviation from the "
                        "speaker's mean* instead of the absolute level, and "
                        "record the per-speaker means in hints.json.  This is "
                        "what makes the register channel orthogonal to the "
                        "speaker id (see HINTS_PLAN.md 8.5); the dataset reads "
                        "the means back and subtracts them at load time, so the "
                        ".cond files are unchanged.")
    p.add_argument("--workers", type=int, default=1,
                   help="parallel processes for the audio-derived hints")
    p.add_argument("--limit", type=int, default=0, help="max clips (0 = all)")
    p.add_argument("--skip-existing", action="store_true",
                   help="reuse a .cond that already holds every requested key")
    p.add_argument("--no-edges", action="store_true",
                   help="do not fit level edges (still writes coverage/provenance)")
    p.add_argument("--words", action="store_true",
                   help="also write the per-word fields (phone_word_idx, "
                        "word_start_f/slot_f, pitch_word_st/voiced, and the "
                        "Hints V2 pitch anchors). Needs --source-filelist "
                        "transcripts and the Qwen forced aligner; runs "
                        "sequentially on --device.")
    p.add_argument("--word-bert", action="store_true",
                   help="compute the per-word BERT states (Hints V2.1) and "
                        "merge them into the existing .cond files as "
                        "'word_bert' (n_word, D) float16.  Text only: needs "
                        "--source-filelist and the .cond word fields from the "
                        "--words pass, no audio and no aligner.  Resumable "
                        "with --skip-existing.")
    p.add_argument("--word-bert-model", default="bert-base-uncased",
                   help="the encoder for --word-bert (dim is read back from "
                        "the model and recorded in hints.json)")
    p.add_argument("--word-bert-batch", type=int, default=32,
                   help="clips per forward in --word-bert (default %(default)s)")
    p.add_argument("--pitch-anchors", type=int, default=DEFAULT_PITCH_ANCHORS,
                   help="pitch anchors per word written by --words (default "
                        "%(default)s); must match transformer.hint_pitch_anchors")
    p.add_argument("--config", default="configs/base.yaml",
                   help="stage-1 config, used by --words (frame rate, hp)")
    p.add_argument("--allow-dropped-words", action="store_true",
                   help="accept a word alignment whose aligned item count is "
                        "one short of the transcript's, as long as the phone "
                        "sequence matches exactly (repair passes only)")
    p.add_argument("--force", action="store_true",
                   help="with --skip-existing --words: recompute the word "
                        "fields even if the .cond already has them")
    p.add_argument("--fit-edges-only", action="store_true",
                   help="do not compute anything: read the existing .cond "
                        "files, fit the level edges and write hints.json "
                        "(what a sharded run needs afterwards)")
    args = p.parse_args(argv)
    args.device = validate_device(args.device)

    hints = [h.strip() for h in str(args.hints).split(",") if h.strip()]
    unknown = [h for h in hints if h not in HINT_KEYS]
    if unknown:
        p.error(f"unknown hint(s) {unknown}; choose from {list(HINT_KEYS)}")
    if ({"intensity", "register"} & set(hints)) and not args.wave_dir \
            and not args.fit_edges_only:
        if not (args.source_filelist and args.audio_fallback):
            p.error("--wave-dir is required for intensity/register "
                    "(they read <base>.wave / <base>.f0), unless the source "
                    "audio can be read via --source-filelist")
        print("NOTE: no --wave-dir -- intensity is read from the source audio "
              "instead; register needs a <base>.f0 and will be absent for "
              "clips whose stage-1 tensors do not exist")
    if "semantic" in hints and not args.source_filelist:
        p.error("--source-filelist is required for semantic "
                "(it needs the transcript)")
    if args.word_bert and not args.source_filelist:
        p.error("--word-bert needs --source-filelist: the per-word states come "
                "from the transcript, one vector per word of the aligner's "
                "word list (the .cond already has phone_word_idx).")
    if args.words and not args.source_filelist:
        p.error("--words needs --source-filelist: the forced aligner is given "
                "the transcript (no ASR is run), so every clip needs a "
                "path|sid|text line.")
    if args.words and args.workers > 1:
        print(f"NOTE: --words runs sequentially (one aligner model on "
              f"{args.device or 'cuda'}), so --workers is ignored")
        args.workers = 1
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)

    items = read_stage2_filelist(args.filelist)
    if args.limit:
        items = items[: args.limit]
    transcripts = (read_transcripts(args.source_filelist)
                   if ("semantic" in hints or args.words) else {})
    if args.words and not transcripts:
        # ``--words`` is a silent no-op without transcripts: ``rec["text"]`` is
        # None for every clip, so no word keys are added to ``want`` and
        # ``word_jobs`` stays empty -- the run then "succeeds" having done the
        # clip-level pass only.  That is never what the caller meant (the usual
        # cause is pointing --source-filelist at a stage-1 list, which is
        # ``audio|sid`` with no text column), so refuse up front.
        p.error(
            "--words needs transcripts, but no line of --source-filelist has "
            "a text column (expected `audio_path|sid|text`). The word pass "
            "would silently do nothing. filelists_1/*.txt are `audio|sid` "
            "only -- use the matching stage-2 list, e.g. "
            "filelists_2/genshin_full_eng_text_linux.txt.")
    source_audio = (read_source_audio(args.source_filelist)
                    if (args.audio_fallback and "intensity" in hints) else {})
    print(f"{len(items)} clip(s) from {len(args.filelist)} filelist(s)")
    if args.fit_edges_only:
        return fit_edges_from_conds(items, args, hints)
    if args.word_bert:
        # A standalone, text-only mode: it reads the word fields the `--words`
        # pass wrote and merges one vector per word, so it must not go through
        # the audio stage (which would recompute intensity/register for every
        # clip and is 100x slower).
        return run_word_bert(items, args)
    if source_audio:
        print(f"Audio fallback: {len(source_audio)} source file(s) available "
              f"for clips without a stage-1 .wave")

    todo, n_skipped, n_nodata, n_fallback = [], 0, 0, 0
    for it in items:
        base = clip_base(it["phone_ids"])
        wave = (find_sidecar(args.wave_dir, base, WAVE_SUFFIX)
                if "intensity" in hints else None)
        if wave is None and source_audio:
            cand = source_audio.get(base)
            if cand and os.path.exists(cand):
                wave = cand
                n_fallback += 1
        rec = {
            "base": base,
            "phone_ids": it["phone_ids"],
            # Raw filelist speaker id.  ``--relative-register`` keys its
            # per-speaker means on it, and ``dataset_codes`` looks the offset
            # up with the *same* (pre-``sid_map``) id, so the two sides cannot
            # disagree when a speaker map is in play.
            "sid": it["sid"],
            "cond": cond_path(it["phone_ids"], args.out_dir),
            "wave": wave,
            "f0": (find_sidecar(args.wave_dir, base, F0_SUFFIX)
                   if "register" in hints else None),
            "text": transcripts.get(base) if ("semantic" in hints or args.words) else None,
        }
        want = []
        if rec["wave"] and "intensity" in hints:
            want.append(COND_KEYS["intensity"])
        if rec["f0"] and "register" in hints:
            want.append(COND_KEYS["register"])
        if rec["text"] and "semantic" in hints:
            want.append(COND_KEYS["semantic"])
        if args.words and rec["text"] and rec["wave"]:
            want.append("phone_word_idx")
            # A v1 .cond has the v1 word fields but no anchors; require one of
            # the anchor keys so `--skip-existing --words` rebuilds it instead
            # of leaving the clip on the one-anchor fallback forever.
            want.append("pitch_anchors_st")
        if not want:
            n_nodata += 1
            continue
        if args.skip_existing and cond_has(rec["cond"], want):
            # ``--force`` only forces the *word* pass to be redone; the
            # audio-derived hints are still reused (they are expensive too).
            if not (args.force and "phone_word_idx" in want):
                n_skipped += 1
                continue
        todo.append(rec)

    # --- write machinery ----------------------------------------------------- #
    # Declared *before* the compute stages so each stage can flush what it has
    # already produced: a crash (or a typo in `--device`) used to discard hours
    # of work because nothing was written until the very end. Every stage now
    # writes as it goes, and `--skip-existing` resumes from whatever is on disk.
    from collections import Counter
    results = {}
    semantic = {}
    words = {}
    errs: Counter = Counter()
    collected = {"intensity": [], "register": []}
    n_written = 0
    written = set()
    by_base = {r["base"]: r for r in todo}
    pending = []                    # bases whose audio hints have landed

    def flush(r) -> bool:
        """Merge one clip's currently-available hints into its ``.cond``."""
        nonlocal n_skipped, n_written
        values, errors = results.get(r["base"], ({}, {}))
        for k, msg in errors.items():
            errs[f"{k}: {str(msg).splitlines()[0][:160]}"] += 1
        # Merge with the existing .cond: a `--words`-only re-run computes no
        # clip-level hints at all, and must not drop the ones already there
        # (same reasoning as the hints.json merge below). This is also what lets
        # a stage write early and a later stage top the file up.
        rec = {}
        if os.path.exists(r["cond"]):
            try:
                loaded = torch.load(r["cond"], map_location="cpu",
                                    weights_only=True, mmap=True)
                rec = dict(loaded) if isinstance(loaded, dict) else {}
            except Exception:
                rec = {}
        rec["version"] = 2
        n_added = 0
        nph = phone_count(r["phone_ids"])
        if nph is not None:
            rec["n_phone"] = nph
        for key in ("intensity", "register"):
            v = values.get(key)
            if v is not None and np.isfinite(v):
                rec[COND_KEYS[key]] = torch.tensor([float(v)],
                                                   dtype=torch.float32)
                n_added += 1
        if r["base"] in semantic:
            rec["semantic"] = semantic[r["base"]]
            n_added += 1
        if r["base"] in words:
            rec.update(words[r["base"]])
            n_added += 1
        if not any(k in rec for k in ("intensity", "register_st", "semantic",
                                      "phone_word_idx")):
            return False
        if n_added == 0:
            n_skipped += 1          # nothing new; the file is already complete
            return False
        write_cond(r["cond"], rec)
        n_written += 1
        written.add(r["base"])
        return True

    def flush_pending() -> None:
        """Flush the clips whose audio hints have landed since the last call."""
        while pending:
            r = by_base.get(pending.pop())
            if r is not None and r["base"] not in written:
                flush(r)

    # --- audio-derived hints (parallelisable) --------------------------------
    audio_jobs = [r for r in todo if r["wave"] or r["f0"]]
    if audio_jobs:
        from tqdm import tqdm
        init_worker(args.model)  # the parent needs it for the sequential path
        jobs = [(r["base"], r["wave"], r["f0"]) for r in audio_jobs]
        if args.workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=args.workers,
                                     initializer=init_worker,
                                     initargs=(args.model,)) as ex:
                for base, values, errors in tqdm(
                        ex.map(audio_hints, jobs, chunksize=8),
                        total=len(jobs), desc="audio hints"):
                    results[base] = (values, errors)
                    pending.append(base)
                    if len(pending) >= FLUSH_EVERY:
                        flush_pending()
        else:
            for job in tqdm(jobs, desc="audio hints"):
                base, values, errors = audio_hints(job)
                results[base] = (values, errors)
                pending.append(base)
                if len(pending) >= FLUSH_EVERY:
                    flush_pending()
        flush_pending()

    # --- sentence embeddings (batched, one model load) -----------------------
    if "semantic" in hints:
        pairs = [(r["base"], r["text"]) for r in todo if r["text"]]
        if pairs:
            embs = encode_semantics([t for _, t in pairs],
                                    args.semantic_model, args.device,
                                    args.semantic_batch)
            for i, (base, _) in enumerate(pairs):
                # ``clone``: ``embs`` is the corpus-wide (n, 384) matrix, so a
                # row shares its storage and `torch.save` would write the whole
                # matrix into this clip's ``.cond`` (see `write_cond`).
                semantic[base] = embs[i].clone()

    # Every clip's clip-level hints are now known: persist them before the
    # (hours-long) word pass, and collect the values the edges are fitted from.
    # The word pass then tops each file up with its word fields.
    for r in todo:
        values, _ = results.get(r["base"], ({}, {}))
        for key in ("intensity", "register"):
            v = values.get(key)
            if v is not None and np.isfinite(v):
                collected[key].append((r["sid"], float(v)) if key == "register"
                                      else float(v))
        if r["base"] not in written:
            flush(r)

    # --- per-word pitch/timing (forced alignment, sequential) --------------- #
    # ``FeatureExtractor.extract`` aligns the clip against the *given*
    # transcript (no ASR) and returns per-word start/end + voiced f0, i.e. the
    # same code path that produced the corpus's ``phone_ids`` -- which is why
    # ``phone_word_idx`` lines up with them.
    n_word_failed = 0
    n_word_mismatch = 0
    n_word_relaxed = 0
    code_fps = None
    word_jobs = [r for r in todo if args.words and r["text"] and r["wave"]]
    # Clips that need no alignment are finished now -- write them before the
    # long word pass, so their hints survive any later failure.
    for r in todo:
        if not (args.words and r["text"] and r["wave"]):
            flush(r)
    if word_jobs:
        import librosa
        from tqdm import tqdm

        fe = load_extractor(args)
        code_fps = fe.code_frame_rate()
        print(f"Word pass: {len(word_jobs)} clip(s), {code_fps:.1f} code "
              f"frames/s (sequential)")
        for r in tqdm(word_jobs, desc="words (aligner)"):
            try:
                wave = load_audio_48k(r["wave"])
                data16 = librosa.resample(wave, orig_sr=WAVE_SR,
                                          target_sr=16000, res_type="soxr_hq")
                word_items, _ = fe.extract(data16, transcription=r["text"])
                # Map the words onto the *stored* phone sequence.  A corpus built
                # with `--phones_from transcript` phonemizes in one call, so the
                # alignment's per-word tokenization does not concatenate to it;
                # `word_index_for_phones` reconciles them (or returns None when
                # the phones themselves disagree, i.e. stale phone_ids).
                stored_ids = torch.load(r["phone_ids"], map_location="cpu",
                                        weights_only=True, mmap=True).reshape(-1)
                word_idx = fe.word_index_for_phones(stored_ids, word_items,
                                                   text=r["text"])
            except Exception as exc:
                n_word_failed += 1
                errs[f"words: {str(exc).splitlines()[0][:160]}"] += 1
                flush(r)            # keep this clip's clip-level hints
                continue
            if word_idx is None and args.allow_dropped_words:
                # The hard invariant is flat(phones) == stored phone_ids; the
                # strict call additionally requires one aligned item per text
                # word.  When a single word cannot be aligned (very short
                # interjection, or text that ends mid-phrase), retry without
                # that check: the timings stay right, only word *identity* for
                # the dropped item is lost.  Opt-in, for repair passes.
                word_idx = fe.word_index_for_phones(stored_ids, word_items,
                                                    text=None)
                if word_idx is not None:
                    n_word_relaxed += 1
            if word_idx is None:
                n_word_mismatch += 1
                flush(r)
                continue
            got = fe.hint_words(
                word_items, total_seconds=len(wave) / float(WAVE_SR),
                code_fps=code_fps, word_index=word_idx,
                max_anchors=args.pitch_anchors)
            got["n_phone"] = int(len(word_idx))
            words[r["base"]] = got
            flush(r)                # written now, not after the whole corpus

    # --- write (sweep) -------------------------------------------------------- #
    # Normally nothing is left here: every clip is written as soon as it is
    # complete (see `flush` above). This catches whatever an earlier stage could
    # not finish, and is idempotent, so re-running is always safe.
    for r in todo:
        if r["base"] not in written:
            flush(r)

    # --- provenance + bin edges ---------------------------------------------
    # Merge with any existing hints.json: a `--skip-existing` re-run computes no
    # values at all, and a semantic-only run loads no DSP model.  Overwriting
    # those fields with null would silently invalidate every level the dataset
    # buckets against, so unknown fields are inherited and only freshly computed
    # ones replace them.
    hints_json = args.hints_json or os.path.join(
        os.path.dirname(args.filelist[0]) or ".", "hints.json")
    previous = {}
    if os.path.exists(hints_json):
        try:
            with open(hints_json, "r", encoding="utf-8") as f:
                previous = json.load(f) or {}
        except Exception:
            previous = {}
    doc = {"version": 2, "created_by": "hints/build.py",
           "levels": dict(previous.get("levels") or {}),
           "dsp": previous.get("dsp"),
           "semantic": previous.get("semantic")}
    if _MODEL is not None:
        doc["dsp"] = {
            "model": os.path.relpath(args.model),
            "tier": int(_MODEL.tier),
            "cal": [float(c) for c in getattr(_MODEL, "cal", (1.0, 0.0))],
            "gate": getattr(_MODEL, "gate", None) is not None,
            "input": "48 kHz <base>.wave -> 16 kHz soxr_hq",
        }
    if "semantic" in hints:
        doc["semantic"] = {"model": args.semantic_model, "dim": 384,
                           "pooling": "cls", "normalized": True}
    if args.words:
        # Provenance for the word fields.  The pitch/timing layout is *fixed*
        # (see hints/levels.py), but recording it makes a mismatch obvious
        # instead of silent if the defaults ever move.
        doc["words"] = {
            "aligner": "Qwen/Qwen3-ForcedAligner-0.6B",
            "transcript": "--source-filelist (no ASR)",
            "code_fps": (None if code_fps is None else float(code_fps)),
            "pitch_edges": [float(e) for e in DEFAULT_PITCH_EDGES],
            "n_slot_buckets": int(DEFAULT_SLOT_BUCKETS),
            "pitch_unit": "semitones re: the utterance's voiced-median f0",
            "slot_unit": "code frames, start-to-start",
            # Hints V2: per-word pitch anchors.  The count is part of the
            # checkpoint contract (`transformer.hint_pitch_anchors`), because
            # slot index i means a different point of the contour if it moves.
            "pitch_anchors": int(args.pitch_anchors),
            "pitch_anchor_unit": ("semitones re: utterance voiced-median f0; "
                                  "position as a fraction of the word span"),
            "pitch_anchor_detector": {
                "method": "optimal knots (dynamic programming)",
                "tolerance_st": float(PITCH_ANCHOR_TOLERANCE_ST),
                "smooth_frames": int(PITCH_ANCHOR_SMOOTH_FRAMES),
            },
        }
    partial = bool(args.limit) or n_skipped > 0
    if not args.no_edges:
        for name, n_levels, values in (
                ("intensity", args.n_intensity_levels, collected["intensity"]),
                ("register", args.n_register_levels, collected["register"])):
            if name not in hints:
                continue
            spec, stats = fit_level_spec(name, values, n_levels,
                                         args.relative_register)
            existing = (doc["levels"].get(name) or {}).get("edges")
            if spec is not None and partial and existing:
                # Equal-frequency edges are corpus-wide quantiles: fitting them
                # on the handful of clips a resumed run still had to do (the
                # rest were reused via --skip-existing, and --limit caps the
                # set outright) would renumber every level for every clip.
                print(f"NOTE: kept the existing {name} edges from {hints_json} "
                      f"({len(values)} new value(s) in this run, {n_skipped} "
                      f"clip(s) reused/limited). Re-run with --fit-edges-only "
                      f"to refit them from every .cond on disk.")
                continue
            if spec is None:
                if doc["levels"].get(name, {}).get("edges"):
                    print(f"NOTE: kept the existing {name} edges from "
                          f"{hints_json} (no new values in this run)")
                    continue
                # Explicit null + the count, so a too-small run is legible in
                # hints.json instead of silently missing the section.
                doc["levels"][name] = {"n_levels": n_levels, "edges": None,
                                       "stats": stats}
                print(f"WARNING: only {stats.get('n', 0)} {name} value(s); "
                      f"cannot fit {n_levels} level edges yet")
                continue
            doc["levels"][name] = spec
    doc["coverage"] = {
        "clips_read": len(items),
        # Files, not writes: with the per-stage flushes a clip can be written
        # twice (clip-level hints first, word fields later).
        "clips_written": int(len(written)),
        "writes": int(n_written),
        "skipped_existing": int(n_skipped),
        "no_data": int(n_nodata),
        "with_intensity": len(collected["intensity"]),
        "with_register": len(collected["register"]),
        "with_semantic": len(semantic),
        "with_words": len(words),
        "word_phone_mismatch": int(n_word_mismatch),
        "word_failures": int(n_word_failed),
        "audio_fallback": int(n_fallback),
        "errors": dict(errs),
    }
    if os.path.dirname(hints_json):
        os.makedirs(os.path.dirname(hints_json), exist_ok=True)
    with open(hints_json, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)

    print(f"wrote {len(written)} .cond file(s) "
          f"({n_skipped} reused, {n_nodata} without any hint data"
          + (f", {n_written} writes since some clips were flushed per stage"
             if n_written > len(written) else "") + ")")
    print(f"  intensity: {len(collected['intensity'])}  "
          f"register: {len(collected['register'])}  "
          f"semantic: {len(semantic)}"
          + (f"  (from source audio: {n_fallback})" if n_fallback else ""))
    if args.words:
        print(f"  words: {len(words)} clip(s) aligned"
              + (f", {n_word_failed} failed" if n_word_failed else "")
              + (f", {n_word_mismatch} dropped (phone count != stored "
                 f"phone_ids)" if n_word_mismatch else ""))
        if n_word_mismatch:
            print("  ^ those clips' phones disagree with this alignment.  The "
                  "usual cause is stale `phone_ids` (re-run `2_preprocess.py "
                  "--only phones`, then this pass), but check the error list "
                  "below first: tokenizer-normalisation cases (`*emphasis*`, "
                  "quotes) fail here even on a fresh corpus.")
    print(f"  wrote {hints_json}")
    if args.limit and not args.no_edges:
        print("NOTE: --limit was used, so the bin edges above are fitted on a "
              "subset; re-run without --limit before training.")
    for k, n in errs.most_common(5):
        print(f"  error ({n}x): {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


