# Agents Guide

This file is a guide for AI coding agents (and future humans) working in this
repository. It explains what the project does, how the pipeline is wired
together, and the conventions and footguns you must respect before making
changes.

> **FIM removed (working tree):** fill-in-the-middle / span regeneration
> (``transformer.fim``, ``region_cond``, ``length_cond``, ``fim_lookahead``,
> ``infill`` and their probes/logs) has been stripped from the active model,
> dataset, training loop, configs and eval scripts.  A warm start from an old
> FIM checkpoint is supported: ``adapt_state_dict_special`` slices the retired
> SUF/MID rows and folds the AR region/length row 0 into ``decoder.input_bias``.
> Historical FIM notes below describe older releases and are kept for context.

---

## 1. What this project is

A **two-stage, neural text-to-speech (TTS) system**. Audio is compressed into
discrete RVQ (residual vector quantisation) codec codes, then a second model
learns to predict those codes from text (phonemes) plus a speaker id.

- **Stage 1** — a VITS/GAN-style **`Generator`** (`modeling/generator.py`)
  trained as a GAN (with MPD/MRD and pitch discriminators) to reconstruct
  audio. It owns the frozen speaker-embedding table and two RVQ codecs: a
  **spectrogram codec** (`codec`, 8 codebooks) and a **pitch codec**
  (`pitch_codec`, 2 codebooks) over the f0 contour. The pitch codec also owns
  a small **voicing (V/UV) head** (`pitch_uv_proj`) so its codes carry the
  voiced/unvoiced decision. This is where actual synthesis happens.
- **Stage 2** — a **`CodeTransformer`** (`modeling/transformer.py`) that
  predicts the spectrogram + pitch codes autoregressively from phoneme tokens
  and a speaker id, using a MusicGen-style **delay pattern** across codebooks.

The scripts are numbered accordingly: `1_*` = stage 1, `2_*` = stage 2.

---

## 2. Repository layout

```
1_preprocess.py      Stage-1 feature extraction -> data/base/{train,val}.txt
1_training.py        Stage-1 GAN training (Generator + Discriminators)
2_preprocess.py      Stage-2 code extraction (frozen G -> codes) -> train_stage2.txt
2_training.py        Stage-2 transformer training
commons.py           Shared helpers (timers, tensor checks, checkpoint loaders)
utils.py             Small helpers (count_parameters, win_longpath)
features.py          FeatureExtractor (Qwen3-ASR forced alignment, RMVPE pitch,
                     HorsePhonemizer, g2pen tokenizer)
dataset_ac.py        Stage-1 dataset (audio/spec/f0)
dataset_codes.py     Stage-2 dataset + collator (phone/spec/pitch codes)
speaker_map.py       Speaker-id canonicalisation (stage-2 id -> stage-1 id)
horsephonemizer.py   G2P phonemiser
ultimate_xc.py       (imported for side effects; see footguns)
merge_pitch_codec.py Splice one stage-1 run's pitch codec path into another
                     checkpoint (see §7; prefixes come from
                     modeling.generator.PITCH_PATH_PREFIXES)
stage2_wer.py        Shared end-to-end WER machinery (codes -> stage-1 audio ->
                     ASR -> WER, FIM splice); used by 2_training.py and
                     scratch/eval_stage2_wer.py (see §4)

configs/
  base.yaml          Stage-1 hyperparameters (Generator, codecs, discriminators)
  transformer.yaml   Stage-2 hyperparameters (CodeTransformer, decoding)

modeling/
  generator.py       Generator (codec + pitch codec + NSF decoder)
  transformer.py     CodeTransformer (PhonemeEncoder + DelayCodebookDecoder)
  vevo_repcodec.py   RVQ codec implementation
  pitch.py, intensity.py, pitch_discriminator.py
  rvc/               NSF decoder / f0 predictor (vendored RVC)
  vits/              Vendored VITS modules (models, attentions, discriminator)
  vits_decoder/      Generator + discriminator building blocks (mpd/mrd/msd/nsf)

vits_extend/         STFT / multi-resolution STFT losses
filelists_1/         Stage-1 source filelists
filelists_2/         Stage-2 source filelists
docker/              vast.ai image helpers (prefetch_models.py, fetch_shards.sh,
                     boot/), see DOCKER.md
data/                Preprocessed features + generated train/val filelists
checkpoints_stage1/  Stage-1 checkpoints, per experiment (gitignored)
logs_stage1/         Stage-1 TensorBoard runs (gitignored)
checkpoints_stage2/  Stage-2 checkpoints, per experiment (gitignored)
logs_stage2/         Stage-2 TensorBoard runs (gitignored)
```

`modeling/{vits,rvc,vits_decoder}` and `vits_extend/` are **vendored /
third-party** code — do not restyle or "fix" them unless a bug genuinely
requires it.

---

## 3. End-to-end pipeline

Each stage is `preprocess` → `train`.

### Stage 1

```bash
# 1. Extract features (wave/spec/f0) and split into train/val filelists
python 1_preprocess.py \
    --filelist filelists_1/base_linux.txt \
    --output_dir data/base \
    --val_fraction 0.05

# 2. Train the GAN
python 1_training.py --config configs/base.yaml
```

`1_preprocess.py` writes per-file `.wave`, `.spec`, `.f0` tensors into
`output_dir` and emits `output_dir/train.txt` / `val.txt` lines of the form:

```
<base>.wave|<base>.spec|<base>.f0|sid
```

Two extra flags make re-runs cheap and drop clips that cannot be trained on:

- `--skip_existing` — reuse tensors already in `output_dir` (no audio load, no
  feature extraction, and `FeatureExtractor` is built lazily, i.e. only if some
  file still needs extracting) and just re-validate them.
- `--min_frames N` — omit clips whose `.spec` has fewer than `N` frames from
  `train.txt`/`val.txt` (default `data.segment_size // data.hop_length` = 16,
  i.e. one training segment; `0` disables it). Too-short clips are still
  written to disk, so later `--skip_existing` runs do not re-extract them.
  The train/val split is computed over the *kept* files.

```bash
# Rebuild the genshin filelists without re-extracting anything, dropping clips
# too short for a training segment
python 1_preprocess.py --filelist filelists_1/genshin_full_eng_linux.txt \
    --output_dir data/genshin_full_stage1 --skip_existing
```

### Stage 2

Stage 2 depends on a trained stage-1 checkpoint, which is used (frozen) as an
encoder to produce discrete codes.

```bash
# 1. (Optional but recommended) build a speaker map
python speaker_map.py \
    --filelist filelists_2/25_stage2_base1.txt \
    --stage1-filelist filelists_1/base_linux.txt \
    --out speakers.json

# 2. Extract phone_ids + spec_codes + pitch_codes with the frozen Generator
python 2_preprocess.py \
    --filelist filelists_2/25_stage2_base1.txt \
    --output_dir data/base2 \
    --checkpoint checkpoints_stage1/base_v0.4/last.ckpt \
    --config configs/base.yaml \
    --speaker_map speakers.json

# 3. Train the code transformer
python 2_training.py --config configs/transformer.yaml
```

`2_preprocess.py` writes per-file `.phone_ids`, `.spec_codes`, `.pitch_codes`
and emits `train_stage2.txt` / `val_stage2.txt` lines:

```
<base>.phone_ids|<base>.spec_codes|<base>.pitch_codes|sid
```

**Silent / near-silent clips are dropped by default.** Before extracting
anything, `2_preprocess.py` runs a level check on the loaded 48 kHz audio
(`audio_level_stats` / `is_silent` in the script): a clip is skipped when the
RMS of its loudest 20 ms frame is below `--min_rms_db` (default `-50` dBFS), or
— only when `--min_speech_frac > 0` — when fewer than that fraction of its
20 ms frames reach `--min_rms_db` (drops clips that are almost all silence).
Dropped clips are not written to disk and their reason (loudest frame / peak /
active-frame fraction, all dBFS) is printed. Notes:

- `--min_rms_db none` disables the filter; raise it (e.g. `-35`) to also drop
  very quiet recordings. Nothing about the filter is stored on disk, so
  changing the thresholds only needs a re-run — with `--skip_existing` the
  level check still runs (audio is loaded, no features are re-extracted), so
  silent clips can be dropped from an already-encoded corpus, but clips that
  pass are reused as-is.
- `train_stage2.txt` / `val_stage2.txt` are split over the **kept** clips, so
  dropping clips never shifts items out of train into val. If *nothing*
  survives, the script raises instead of writing empty filelists.
- `--skip_existing` reuses tensors already in `--output_dir` instead of
  re-running the ASR/aligner + codec. Reuse is per file *and per tensor*, and
  each tensor is header-checked on its own (`key_shape_ok`: `phone_ids`
  non-empty 1-D, `spec_codes`/`pitch_codes` 2-D with a non-zero frame count;
  `code_lengths_agree` for the `T` they share), so a corrupt entry is rebuilt
  rather than entering the filelist. `FeatureExtractor` and the stage-1
  `Generator` are built lazily *and only as heavy as needed* — a codes-only run
  never loads Qwen3-ASR, and RMVPE is built on first pitch use — so a pure
  reuse run touches neither. `--checkpoint` is therefore only required when
  code tensors are (re)built.
- `--only phone_ids|spec_codes|pitch_codes` (shorthands `phones`, `codes`,
  `all`) selects which tensors are (re)built; the others are reused as-is, and
  a clip whose reused tensor is missing/unusable is skipped with a printed hint
  rather than silently re-encoded. This is what makes the two common re-runs
  cheap: `--only phones` after a phonemizer/dictionary change (no codec at
  all; add `--phones_from transcript` to also skip audio + ASR) and
  `--only codes` after a new stage-1 checkpoint (no ASR/aligner weights).
  `spec_codes` and `pitch_codes` always move together — one `encode_codes`
  call produces both and they must share `T`. `--force` rebuilds the `--only`
  keys even when `--skip_existing` would reuse them.

**Clips with no phonemes are dropped too.** When the ASR + forced alignment
return an empty phone sequence (typically a 0.4–0.9 s interjection such as
"hmm"), the codes are still valid but there is no text to condition on, so the
clip could only train the stage-2 transformer as an *unconditional* sample. The
guard sits right after the phones are built and before the codes are encoded, so
neither the filelist entry nor the tensors are written (the count is printed in
the final summary). The header checks reject an empty `phone_ids` too, so
`--skip_existing` rebuilds and then re-drops it — i.e. a corpus that still
contains them (e.g. `data/genshin_full_stage2`, 1.0 % of the clips) should be
rebuilt with this guard before a fresh stage-2 run.

Tensor shapes (see `dataset_codes.py` docstring):

- `phone_ids`   `(n_phone,)`               long
- `spec_codes`  `(Q_spec, T_codes)`        long (Q_spec = `codec.codebook_num`)
- `pitch_codes` `(Q_pitch, T_codes)`       long (Q_pitch = `pitch_codec.codebook_num`)

**Heteronyms (homographs).** g2p_en picks between a heteronym's two
pronunciations (`read` past/present, `refuse` verb/noun, `present`, `record`,
…) from the **Penn tag of the word inside its sentence** — it runs
`nltk.pos_tag` over whatever string it is given. `HorsePhonemizer.phonemize`
is called once per forced-alignment token (see `features.extract`), so a naive
per-word call tags each word in isolation and always returns the same
pronunciation (~1 % of the `25_stage2_base1` utterances are affected, mostly
`use`/`used`/`close`/`read`). The fix, already wired in, is:

- `FeatureExtractor.phonemize_items` (used by `extract`) tags the whole
  utterance once (`HorsePhonemizer.tag_words` over the aligner's items) and
  passes each tag down as `phonemize(word, tag=...)`, so the heteronym branch of
  g2p_en's homograph table (`g2p_en.homograph2features`, re-implemented in
  `_homograph_pronunciation`) sees real context. `phonemize(text)` with
  `tag=None` still reproduces the old context-free behaviour, and
  `phonemize_sentence` (what `--phones_from transcript` uses) tags the whole
  transcript at once.
- `new_horsewords.clean` accepts POS-qualified keys (`USE/VB  Y UW1 Z`,
  `LEAD/VB  L IY1 D`) for the cases g2p_en *still* gets wrong even in context
  (its tagger is a small perceptron: "use the tool" is tagged `IN`, and `lead`
  is not in its homograph table at all, so it falls back to `cmudict[0]` =
  the metal). Matching is exact tag first, then two-letter prefix, so
  `USE/VB` covers `VB/VBD/VBP/VBZ`; POS-qualified > plain word > g2p_en.
- **The dictionary is punctuation-transparent.** `_dictionary_pronunciation`
  splits punctuation off both ends of the token (`_split_punctuation`) before
  keying the lookup and re-attaches it to the result. It used to `strip()`
  whitespace only, so *every* punctuated token missed the hand dictionary and
  fell through to g2p_en — "Use, don't abuse." was phonemized from cmudict
  despite the `USE/VB` pin, and a pinned `MONDAY` was ignored in
  "Monday, Tuesday, ...", i.e. exactly the words the dictionary exists to fix.
  Two details keep it safe: only `.,?!;:"()[]{}` count as punctuation there
  (`'` and `-` are part of real keys — `'BOUT`, `SPIKE'S`, the `CEL-`
  truncations — and accented letters like `APPLIQUÉ` are left alone), and only
  `.,?!-` are put *back* (`_KEEP_PUNCT`), because that is the set the g2pen
  tokenizer has ids for (13, 8, 84, 59, 905 — the same set `keep_punctuation`
  enforces on the aligner path) and the set g2p_en itself emits; a `"` or `;`
  would otherwise become `[UNK]`.

**Non-heteronym variant choice: cmudict variant 1 always wins.** For a word
with several cmudict pronunciations and no homograph entry, g2p_en does
`pron = self.cmu[word][0]` — the *first variant*, which is not necessarily the
spelling-consistent one. The `-day` family is the visible case: cmudict lists
`MONDAY 1 M AH1 N D IY0` / `MONDAY 2 M AH1 N D EY2` (likewise TUESDAY,
WEDNESDAY, FRIDAY, SATURDAY, and THURSDAY'S/SATURDAYS), so `Monday, Tuesday, …`
came out *Mun-dee, Toos-dee* while THURSDAY/SUNDAY — whose variant 1 *is* `EY2`
— came out with `EY2`, i.e. a 5-vs-2 split inside one sentence. All 21
day / `-days` / `-day's` forms are now pinned to `D EY2` at the end of
`new_horsewords.clean`, which is the intended place for it (a dictionary entry,
not a change to g2p_en's variant policy, which would move thousands of other
words). `YESTERDAY`/`TODAY`/`BIRTHDAY`/`HOLIDAY`/`WEEKDAY` already have `EY`
variants first and are untouched. This changes `phone_ids`, so an existing
stage-2 corpus needs `--only phones` (see below) to stay consistent with
inference — and a model trained on the old ids has never seen `EY2` in that
position, so pair it with the re-phonemized corpus rather than mixing.

Because `phone_ids` are baked into the tensors, a phonemizer change only takes
effect on a run that rebuilds them — which is now cheap and touches nothing
else:

```bash
# re-phonemize only; spec/pitch codes are reused and the codec is never loaded
python 2_preprocess.py --filelist ... --output_dir data/base2 --only phones
# same, but also skip audio + ASR: phonemize the filelist transcript directly
python 2_preprocess.py --filelist ... --output_dir data/base2 \
    --only phones --phones_from transcript
```

Both write `phone_ids` per clip from scratch (the `--only` keys are rebuilt by
default; `--skip_existing` would instead reuse the old ones — combine it with
`--force` if you want to keep the reuse contract for the other keys). The
filelists are rewritten as usual, from the same seeded shuffle.

**Punctuation survives the aligner path too.** The Qwen forced aligner tokenises
its input with `Qwen3ForceAlignProcessor`, whose `clean_token` keeps only
letters, digits and `'` in each token — so `"excited, Spike?"` comes back as the
items `["excited", "Spike"]` with the `,` and `?` gone, *before* the phonemizer
sees them. That is not what we want: g2p_en emits punctuation as its own
ARPAbet token, the g2pen tokenizer has ids for `, . ? ! -` (13, 8, 84, 59, 905),
and the published corpora carry it (`data/genshin_full_stage2`: 100 % of 200
sampled clips). So `features.attach_punctuation` puts it back:

- `FeatureExtractor.align` keeps the text each item group was aligned against
  (the caller's transcript, or `ASRTranscription.text`), splits it on
  whitespace, reduces every segment with the aligner's own rule and stores the
  stripped characters in an extra **`punct`** field on the item whose word they
  followed (punctuation on a segment with no word of its own, e.g. a lone
  `--`, goes to the preceding word; CJK is matched character-group-wise). If
  the word sequences disagree the items are left untouched rather than
  punctuated wrongly.
- `FeatureExtractor.phonemize_items` appends `keep_punctuation(item['punct'])`
  to the word's phone string before tokenizing, so the ids have exactly the
  shape the transcript path (`phonemize_sentence`) produces: `SPAY1K.` →
  `[..., 8]`. `keep_punctuation` drops characters the tokenizer has no id for
  (`;`, `:`, Unicode quotes) so they never become `[UNK]`.

**The two phone paths are identical only if the aligner's tokens are mapped back
to the transcript's.** `attach_punctuation` also stores **`seg_idx`** (the
indices into `text.split()` an item covers, a punctuation-only segment being
absorbed by the preceding word), and `phonemize_items` phonemizes *those*
tokens one at a time with sentence-level tags. That matters for two reasons:

- **Internal punctuation is destroyed by `clean_token`.** `top-notch` becomes
  `topnotch`, which is absent from both the hand dictionary and cmudict, so it
  takes g2p_en's neural fallback; `--phones_from transcript` writes
  `T AA1 P - N AA1 CH`. The old code only used the transcript's own tokens when
  `len(text.split()) == len(items)`, i.e. it silently fell back to the stripped
  tokens whenever the transcript contained a standalone punctuation token — and
  then the phones disagreed with the corpus's, so `word_index_for_phones`
  dropped the clip's word hints. Measured on the V2 rebuild: **3 546 of 151 653
  clips (2.3 %)** were dropped for this reason.
- **The word-count guard must count aligner words, not whitespace tokens.**
  `word_index_for_phones` compares against `features.transcript_words(text)`
  (one entry per word-bearing segment). `len(text.split())` is one too high for
  every `—` / `--` / `...` token, which alone rejected 2.4 % of Genshin clips.

After both fixes, `phonemize_text(t)`, `align + phonemize_items(t)` and the
stored `phone_ids` are byte-identical (verified on 20 clips, including
standalone-punctuation and hyphenated ones), and word hints cover **99.92 %** of
`data/genshin_plus_extras`. The remainder cannot be aligned: no audio/transcript
on this box, or a tokenizer-normalisation edge case (`*emphasis*` and `"quoted"`
phone strings decode with `[UNK]`, so `_token_spans` refuses to guess word
boundaries). Those clips keep their clip-level hints and simply have no word
fields, which the dataset reads as the trained "absent" pitch/timing state.

`data/base2` was built **before** this fix, so its `phone_ids` have no
punctuation at all; rebuild them with `--only phones` (cheap, no codec) before a
fresh stage-2 run so the text distribution matches the base checkpoint.

---

## 4. Configuration

Configs are YAML loaded via `omegaconf.OmegaConf`. Hyperparameters are accessed
with **dotted attribute access** (`hp.data.hop_length`) *and* **dict-style**
access (`config.train.get("max_frames", None)`). Both patterns are used — keep
this in mind for new code; the `.get` style is preferred for optional keys.

Two config files exist with **non-overlapping responsibilities**:

- `configs/base.yaml` — stage-1 model + shared `data`/`codec`/`pitch_codec`
  blocks.
- `configs/transformer.yaml` — stage-2 transformer + a copy of the `codec`,
  `pitch_codec`, `data`, `vits` and `gen` blocks needed for validation-time
  audio sampling.

> **Critical invariant:** the `codec` and `pitch_codec` blocks in
> `transformer.yaml` **must exactly match** the stage-1 `Generator` checkpoint
> that produced the codes. Changing these numbers requires re-running
> `2_preprocess.py`.

`exp_name` drives checkpoint and TensorBoard paths, and **each stage owns its
own tree**:

| stage | checkpoints | TensorBoard |
|---|---|---|
| 1 (`1_training.py`) | `checkpoints_stage1/{exp_name}/` | `logs_stage1/{exp_name}/` |
| 2 (`2_training.py`) | `checkpoints_stage2/{exp_name}/` | `logs_stage2/{exp_name}/` |

The split is deliberate: a stage-1 GAN run is months long, so `rm -rf`-ing a
failed stage-2 experiment must never be able to take it with it (and vice
versa). The roots are literals in the two `train()` functions
(`checkpoints_dir` / `log_dir`) — never reintroduce a bare `'checkpoints'` or
`'logs'` path there. The only knob is `train.log_dir` in the config, which
defaults to (and in the shipped configs is set to) the stage's own root, so a
stale `log_dir: logs` in an old config would silently merge the stages again;
`train()` prints the resolved checkpoint and TensorBoard paths at startup so
this is visible on the first line of a run. `exp_name` colliding across stages
is fine (`base_v0.5` and `transformer_v0.5` would still land in different
trees).

**This does not move existing runs.** Checkpoints and logs written before the
split live in `checkpoints/` and `logs/`; `1_training.py` / `2_training.py`
only look in their own tree, so a pre-split run is *not* auto-resumed and
starts from scratch in the new location. Either move it (`mv
checkpoints/base_v0.5 checkpoints_stage1/base_v0.5`, same for `logs/`) or pass
`--resume_from checkpoints/base_v0.5/last.ckpt` (the rest of the run then
continues into `checkpoints_stage1/`).

Use conda env raraai25 for environment with dependencies including GPU pytorch.

### Audio level normalisation (preprocessing, both stages)

`features.FeatureExtractor.extract_features_ac` levels every clip **before** it
computes the stage-1 `wave`/`spec`/`f0` and, because `2_preprocess.py` uses the
same extractor, before the stage-2 codes are encoded. So one setting keeps both
stages (and the codec's training and inference inputs) at the same operating
point. It is controlled by an optional `data.audio_norm` block, present in
`configs/base.yaml` **and** `configs/transformer.yaml` (they must match — codes
encoded at a different level than the codec was trained on decode at the wrong
loudness):

```yaml
data:
  audio_norm:
    mode: peak        # none | peak | rms
    target_db: -1.0   # dBFS the reference is scaled to
    max_gain_db: 30.0 # cap on boosting (never on attenuation)
    frame_ms: 20.0    # window for mode: rms
```

Notes:

- `none` reproduces the historical behaviour, i.e. every tensor and checkpoint
  produced before this key existed was built from raw audio. `peak` scales the
  loudest sample to `target_db`; `rms` scales the loudest `frame_ms` window
  (a closer proxy for perceived loudness, and less sensitive to a single click,
  without a `pyloudnorm` dependency).
- Keep `target_db` **below 0**: the stage-1 decoder ends in `tanh`, so a target
  at full scale is unreachable and would bias the output layer. `max_gain_db`
  stops a clip whose peak is a click or a noise blip from being boosted by tens
  of dB; near-silent input is returned unchanged.
- The gain is **not** stored on disk, and it is applied inside
  `extract_features_ac`, so `--skip_existing` cannot detect a changed setting.
  Changing it requires rebuilding the stage-1 tensors (their `spec`/`wave` were
  built at the old level; `1_preprocess.py` has no `--force`, so use a fresh
  `--output_dir`) and then `2_preprocess.py --only codes --force`. The
  `phone_ids` are unaffected.
- `f0` is gain-invariant, so pitch tracking and the pitch codec are unchanged.
- `2_preprocess.py`'s silence filter still runs on the **raw** audio before
  `extract_features_ac`, so normalising does not resurrect quiet/noisy clips
  that the level check is meant to drop.
- `normalize_waveform`/`normalize_audio` are idempotent, which is why
  `scratch/test_stage1_codes.py` can normalise the input for its metrics and then still
  feed it to `extract_features_ac`; it prints the applied gain.
- Measured reference points: Genshin is already peak-normalised to ~0 dBFS
  (median peak −0.2 dBFS, 62 % of clips within 0.5 dB of full scale), so
  `peak`/`-1.0` changes it by well under 1 dB; the MLP filelists are ~10 dB
  quieter (median peak −10.7, RMS −28.3 dBFS).

### Stage-1 step cost, single-pass critics, and torch.compile

An audited step of `1_training.py` at `batch_size: 32` (`base_v0.4.7d`,
0.805 s/step on a 5060 Ti) splits roughly:

| component | ms |
|---|---|
| `enc_q` + `codec` fwd+bwd (the dataset hands over 8 s of spec, `T=800`) | 136 |
| `dec` (NSF) fwd+bwd (`segment_size/hop_length` = 16 frames = 0.16 s) | 99 |
| discriminator work **as originally written** (4 fwd + 3 graph-bwds) | 511 |
| pitch discriminator, mel + multi-res STFT, 3 × AdamW, Lightning/data | ~57 |

The discriminator dominated because `step()` called `net_d` **four** times per
iteration: `d(fake)` and `d(audio)` for the generator losses, then
`d(fake.detach())` and `d(audio)` again for the D loss, with the G-phase
backward traversing both graphs. Since then:

- **One real pass per step.** `step()` computes `disc_real = net_d(audio)` once,
  uses its feature maps (`.detach()`ed — they are only a target for the
  feature-matching loss) for the generator loss and its scores for the D loss.
  `loss_g` now back-propagates through `disc_fake` only, so the real graph is
  still intact when the D update runs and no `retain_graph` is needed. The
  weights are identical in both uses (the generator step does not touch
  `net_d`), so the losses are bit-identical and the generator's gradient is
  unchanged; the only difference is that the gradients `loss_g` used to push
  into `net_d` (thrown away by `optim_d.zero_grad()` a few lines later) are
  never computed. `net_dp` gets the same treatment. Measured: 511 → 324 ms for
  the discriminator work, 0.848 → 0.709 s/step end to end. **If you add another
  loss that reads discriminator output, take it from `disc_real` /
  `disc_real_feats` instead of calling `net_d` again.**
- **`train.compile_dec`** (default `true` in `configs/base.yaml`) wraps
  `net_g.dec.forward` in `torch.compile(..., dynamic=True)` from
  `on_train_start` (after the initial `test()`). Only the decoder: it is ~12 %
  of a step and runs 1.14x compiled, while `net_d` compiles cleanly (1 graph, 0
  breaks) to **1.0x** — it is bound by its fp32 cuFFT spectrogram STFTs (that
  is why `Discriminator.forward` casts with `x.float()`; `cuFFT doesn't support
  tensor of type: BFloat16`) and cuDNN convs — and `net_g` as a whole only
  reaches 1.1x (7 graphs, 6 breaks: 4 × "Dynamic slicing with Tensor arguments"
  from `rand_slice_segments_with_pitch`, 2 resume-point breaks in the
  quantiser's EMA buffer updates). Details that matter:
  - It patches `dec.forward`, **not** the module. `torch.compile(module)` returns
    an `OptimizedModule` whose `_orig_mod` child renames every decoder key in
    `state_dict()` (`net_g.dec._orig_mod.*`), which breaks checkpoint loading.
    Verified: 497 keys before and after, no `_orig_mod`, values untouched, and
    a fresh `Generator` loads the compiled-state `state_dict` with no mismatch.
  - The warm-up call compiles up front (~15-100 s) and a failure there falls
    back to eager with a printed message instead of dying at step 0. Its RNG
    side effects are undone, so `compile_dec: true`/`false` differ only in speed.
  - `dynamic=True` because validation batches have a different `T` (val skips
    `RandomSubsample`); `train.drop_last: true` keeps training at one shape.
- **`train.stft_range_check`** (default `false`) drops the `assert |x| <= 1`
  guards in `TacotronSTFT.mel_spectrogram`/`linear_spectrogram` — each is a full
  reduction plus a GPU→CPU sync, and training calls it twice per step. The
  generator output is tanh-bounded and the targets are level-normalised below
  full scale, so the guard is only a data sanity check; `check_range=True`
  (the `TacotronSTFT` default) restores it. Note the `except AssertionError:
  return None` in `step()` ("mel_real error, skip") can therefore no longer fire
  — set `stft_range_check: true` if you are debugging a corpus with over-range
  samples.
- **Metric gating.** `training_step` only calls `self.log` for the auxiliary
  scalars on the steps Lightning would write anyway
  (`(batch_idx + 1) % log_every_n_steps == 0`, matching `should_update_logs`);
  `self.log` in `training_step` is `on_step=True, on_epoch=False`, so nothing
  that is aggregated per epoch is lost. `loss_g`/`loss_d` (progress bar) are
  logged every step.

PyTorch updates these numbers; the way to re-measure is a short run of the same
config for the current code and for `git stash`ed code, then median
`Δt/Δstep` from the `loss_g` scalars in the TensorBoard events.

### End-of-clip decode click (stage-1 decoder; affects every stage-2 sample)

Synthesised stage-2 samples ended with a small **blip** even when the speech had
already stopped and the tail was silence. It is not the transformer: every
convolutional block in the two codec decoders and in the NSF decoder pads its
right edge with zeros, so the *last* code frame is decoded without the right-hand
context it had inside the clip, and on a quiet/unvoiced tail the missing context
becomes a ~20 ms burst at the end of the waveform. Measured on a constant
*silent* code frame (pure decoder test, averaged over noise draws): the last
frame's RMS is **14.8x** the steady state before the fix (0.0078 vs 0.0005), and
the burst is concentrated in the last ~20 ms (per-ms RMS rises to 0.017-0.025).
Ground-truth codes show the same tail burst (0.0060 vs 0.0012 on the frame
before), so it is a decoder artefact, not a code prediction.

`Generator.infer_from_codes` / `infer` now decode `DECODE_TAIL_FRAMES` (**4**)
extra code frames -- copies of the last frame -- before the codec decoders and
again at the 100 Hz level before the NSF decoder, and trim the extra audio
(`Generator._decode_from_indices` / `_decode_wave`). The extra frames only
provide right context; the returned waveform has the same length and is
unchanged outside the last ~40 ms. Measured after the fix: the constant-silence
tail drops to **0.0005** (0.86x steady, i.e. the last frame is just a normal
frame), and ground-truth decodes drop to 0.0004-0.0014. Free-running samples
whose final frame is itself noisy (a low-probability sampled frame right before
EOS -- at `temperature: 0` the same items end cleanly) keep that frame; that is
sampling variance, not the decoder.

Notes:

- `tail_frames=0` reproduces the pre-fix waveform (e.g. for a paired
  comparison); the value is a module constant, not a config key, because it
  changes no parameter and no checkpoint.
- Only inference is affected: stage-1 training still decodes random slices
  through `self.dec` directly, and `2_preprocess.py` does not decode at all. No
  re-preprocessing, no checkpoint change, no config change.
- Consumers get it for free (TensorBoard samples, `wer/*`, `stage2_repl.py`,
  `web_client`, `scratch/test_stage1_codes.py`). The WER `reference` floor is
  computed through the same call, so a run's floor can move by a few errors when
  compared across this change.
- `scratch/check_decode_tail.py` reproduces the numbers (silent-code frame +
  real GT/generated items, `tail=0` vs the default, averaged over noise draws).

### Pitch codec loss balance (stage 1, v0.6)

The pitch codec (2 RVQ books over a 64-wide latent at 1/4 the frame rate) is
**0.1 % of the Generator's parameters** (128 k encoder + 226 k decoder vs 33 M),
and until v0.6 it was effectively trained by the adversarial critic alone.

Measured on `base_v0.5` (45 k steps) by taking `torch.autograd.grad` of each
term in `step()` separately, with the *old* coefficients
(`c_pitch_adv = c_pitch_feat = 1.0`), the share of gradient energy was:

| loss term | pitch-encoder | pitch-decoder |
|---|---|---|
| `pitch_score_loss` (adv) | 74.5 % | 80.8 % |
| `pitch_feat_loss` (feat-match) | 23.2 % | 19.2 % |
| `pitch_uv_loss` (BCE) | 0.96 % | 0.01 % |
| `pitch_uv_frame_loss` | 0.78 % | 0.00 % |
| `pitch_q_recon_loss` | 0.32 % | **0.0003 %** |
| `p_vqloss` (commitment) | 0.21 % | 0.00 % |
| `pitch_dec_loss` (f0 MSE) | 0.01 % | **0.00005 %** |

The two reconstruction terms delivered 0.0003 % of the decoder's gradient, so
the output head's **gain was never constrained**. The consequence is visible in
the checkpoint, not in the loss curves: on 40 val clips `f0_hat` tracks the
contour shape (`corr(log f0, log f0_hat) = 0.73`) but the whole contour is
shrunk towards its mean —

- per-clip level regression `decoded = 0.481 x target` (R² = 0.978; between-clip
  spread 922 → 449 cents, within-clip 480 → 329 cents),
- median f0 error **508 cents**, of which **~490 is a per-clip constant offset**
  (187 cents remain after removing it).

This hid behind healthy-looking curves: `pitch_dec_loss` sat at 0.0017 and
`pitch_q_recon_loss` fell smoothly from 0.078 to 0.011 while the pitch was 2x
too flat. Stage-1 audio does not reveal it either, because `forward()` defaults
to `use_pitch_recon=False` and feeds the NSF decoder the *true* f0 — but stage 2
decodes f0 straight from the codes (`infer_from_codes`), so every speaker would
come out pulled towards ~180 Hz.

What v0.6 changes:

- **Reconstruction losses are normalised** by the target's own weighted variance
  (a "1 - R²"), in `1_training.py`. The raw masked MSE is O(1e-3) because
  log-pitch is normalised to ~[0, 1], three orders of magnitude below the
  adversarial terms; normalising lets `c_pitch_dec`/`c_pitch_q` be O(1) like
  `c_mel`/`c_stft` instead of needing ~1e3 (to reach a 50/50 split against the
  old critic weights you would have needed `c_pitch_dec ≈ 1400`).
- **`c_pitch_adv` / `c_pitch_feat` are 0.5**, and the hard-coded `* 2` on
  `pitch_feat_loss` moved into `c_pitch_feat`. Measured split with the shipped
  values: **64 % reconstruction / 36 % critic on the decoder, ~100 %
  reconstruction on the encoder**. At random init the critic's gradient is
  ~400x smaller than at 45 k steps, so the split starts at ~100 % reconstruction
  and the critic grows into its share — the codec learns to reconstruct first.
  To re-measure, replicate the loss set and take per-term `autograd.grad` norms.
- **Unvoiced frames are soft-weighted, not masked** (`train.c_pitch_qr_uv`,
  default 0.5, the pitch analogue of `c_qr_uv`). `pitch_q_recon_loss` used a
  hard mask, which left the codec's 64-d *decoder* output on ~85 % of all
  frames unsupervised: measured reconstruction error 0.0008 on voiced frames vs
  0.0132 on unvoiced (17x). The same weight is threaded into the quantiser's
  commitment loss (an optional `weight` argument on
  `VevoRepCodec`/`Quantizer`/`ResidualVQ`/`VectorQuantize`; `None` reproduces
  the old unweighted `F.mse_loss`, which is what the spectrogram path still
  uses) so both terms refer to the same frames. Note the *commitment* is not
  unvoiced-dominated (0.0032 there vs 0.0040 voiced), so this weighting is
  mainly about consistency — the 17x gap is in the reconstruction.
- **`codec.ema_decay` / `pitch_codec.ema_decay` default to 0.99** (was a
  hard-coded 0.8, i.e. a ~5-batch memory). Measured with 0.8, a codebook lost
  50 % (pitch book0) to 90 % (pitch book1) of its content every 20 steps — the
  encoder was chasing a moving target, and it is the most likely cause of
  `val_p_vqloss` *rising* from 0.0012 to 0.0056 over the `base_v0.5` run. It is
  a Python float, not a buffer, so it is not in the checkpoint and does not
  change any shape.

`_pitch_codec_forward` also forces `pq_up` to exactly `t_full` frames. `t_pad`
is computed from the *spectrogram* path's frame count, but the pitch path's
upsample lands on `4 * floor(T_ds)` using its own
`(downsample_kernel - down_factor)` floor, so the old `[..., :-t_pad]` trim
returned `f0_hat` `t_pad` frames short of `f0_target` whenever `t_pad != 0`
(measured 1802 vs 1804). Training never hit it (`segment_size // hop_length` =
800 ≡ 0 mod 4 ⇒ `t_pad == 0`), but `infer(use_pitch_recon=True)` on
arbitrary-length audio did.

**None of this is visible in the logged scalars**, which is the real lesson:
`pitch_dec_loss` is a masked MSE that can look converged while the contour is
2x too flat. The cheap guard is the per-clip **level regression slope** of
decoded level against target level, which should be ≈ 1.0 (it was 0.481). Also
do not chase `p_perplexity`: on *voiced* frames the books are healthy
(60/128 and 70/128); the low headline number is unvoiced frames collapsing onto
~2 codes, which is correct by design.

Toggling any of it needs **no re-preprocessing** to change the *config*, but the
codec weights change, so a fresh `exp_name` is required (v0.6) and the stage-2
codes must be re-extracted with the new checkpoint.

### Acoustic fine-tuning (stage 1, `--acoustic_only`)

A second stage-1 mode, symmetric to `--pitch_only` but the *opposite half* of the
model: `python 1_training.py --config configs/base.yaml --acoustic_only
--exp_name base_v0.7_spk2 --transfer_from checkpoints_stage1/base_v0.6a/last.ckpt`.

**The invariant: the codes do not move.** Everything that *produces* codes is
frozen — `enc_q`, `downsample`, both codec `encoder`+`projector`, and both
quantisers — and the trainable set is exactly
`modeling.generator.CODE_DECODE_PREFIXES`, i.e. what `infer_from_codes` runs:
`codec.decoder`, `codec.g_proj`, `upsample`, `dec`, `spk_emb`, and the whole
pitch decode path (`pitch_codec.decoder`, `pitch_codec.g_proj`,
`pitch_upsample`, `pitch_out_proj`, `pitch_uv_proj`). Measured split: **23.09 M
trainable (decode path) / 10.59 M frozen (code encoders)** of 33.67 M. Both
discriminators keep training (unlike `--pitch_only`), warm-started by
`--transfer_from`, which loads `net_d`/`net_dp` too.

Consequence, and the reason the mode exists: every `spec_codes`/`pitch_codes`
tensor already extracted for a corpus stays **bit-identical**, so a new speaker
set needs only its own `2_preprocess.py --only codes` run (a few GB, not the
325 GB corpus re-encode) and the existing stage-2 code vocabulary/semantics are
untouched. It is the transfer-learning knob: keep the code space, move the
voices.

Three things are needed for that, and only the first is obvious:

1. `requires_grad_(False)` on the encoder-side parameters (`freeze_code_encoders`).
2. **`Quantizer.freeze()` on both codebooks.** `requires_grad` does **not** stop
   the EMA update in `VectorQuantize.forward` — it is an in-place write to the
   `embed` *buffer*, so an unfrozen book would rewrite itself every step and
   silently move every code (`embed` 0.52 M + 0.03 M). `freeze` is a plain
   attribute, not a buffer, so `state_dict` is unchanged; it must be re-applied
   after loading, like `pitch_uv_threshold`.
3. **`eval()` + `no_grad()` over the encoder half** (`Generator._frozen_encode`).
   `VevoRepCodec`'s `Encoder` hard-codes `dropout=0.1`, and `encode_codes`
   (i.e. `2_preprocess.py`) *refuses* to run outside eval — training the decoder
   on train-mode latents would target a code distribution stage 2 never sees.
   This also makes the encode step forward-only: it was ~136 ms of an 805 ms
   step at batch 32 (`enc_q` + `codec` fwd+bwd), so expect roughly **−10 to
   −13 % per step**; the discriminator work (324 ms) is untouched, so this mode
   is for *code stability and transfer*, not throughput.

`VevoRepCodec.forward` was split into `encode_latent` (encoder→projector→
quantiser, optionally returning the code indices) and `decode_latent` (codebook
lookup already applied → `decoder`), and `Generator.forward` / `encode_codes` /
`infer` / `infer_from_codes` all now route through `_spec_encode` /
`_pitch_encode_inputs` + those two calls. That is what makes "training sees the
same codes `2_preprocess.py` extracts and `infer_from_codes` replays" a property
of the code rather than a hope. Verified bit-identical to the pre-refactor code
on a real checkpoint (`stage1_merged_last.ckpt`, 2 val clips, all 24 compared
tensors exactly equal).

Loss changes in this mode: `vqloss` / `p_vqloss` are constants (both sides of
each quantiser are frozen) so they are **logged but kept out of `loss_g`**;
everything else is the normal loss set (`mel`, `stft`, adversarial, q_recon and
all six pitch terms) minus the encoder-side gradients it cannot deliver.
`q_recon_loss` / `pitch_q_recon_loss` still matter — they pin the trainable
decoder output to the frozen encoder latent.

**Guards.** `train.frozen_code_check` (default `true`) captures `encode_codes`
of one val clip (read straight from `val_filelist`, so it is the same input at
every epoch) at `on_train_start`, re-encodes it at every validation epoch and
logs `frozen_code/{spec,pitch}_match` (must be exactly 1.0; prints a warning
otherwise) plus per-codebook `frozen_code/{spec,pitch}_perplexity_{q}`. The
perplexity is the number to watch on a **new speaker set**: a frozen encoder
trained on other speakers can quantise them badly, which shows as a collapsed
book rather than as a loss spike. The same invariant is re-checkable offline
with `scratch/check_frozen_codes.py` (graph level, and
`--checkpoint A --compare B` for two checkpoints).

The probe is called from `validation_step`, which Lightning runs inside the
`bf16-mixed` precision context (`strategy.validation_step` →
`precision_plugin.val_step_context()`), while `on_train_start` runs outside it.
`Generator.encode_codes` therefore pins its encode to fp32 with
`torch.autocast(enabled=False)` (like `_pitch_codec_forward`), so both captures
are the same function. Without that pin the bf16 latent picks a different
nearest codebook entry on a few percent of frames and the probe prints a
phantom "the codes changed" at every epoch — measured on `base_v0.7`, fp32 vs
bf16-autocast agrees on 95 % of spec codes but only 70 % of pitch codes (CPU;
the GPU run logged a constant 0.933 / 0.427 for 500 k steps, i.e. no drift at
all, which is the signature of a precision artefact rather than a moving
encoder). A match that is *constant* across epochs is that artefact; a match
that *falls* is a real freeze bug. Note the training-time `forward` still runs
its spec encode under the trainer's autocast, so stage-1 trains on bf16-derived
(≈5-7 % different) spec ids while `2_preprocess.py` extracts fp32 ones.

**What it does not fix.** Fine-tuning only the synthesis path still drifts the
*old* voices (the `dec` and `spk_emb` rows move), so if old speakers must be
preserved, mix a few percent of the base corpus into the fine-tune filelist —
replay, not a code change. Nothing is stored on disk for the mode, so no
re-preprocessing is needed to *toggle* it; but the decoder weights change, so it
needs a fresh `exp_name`, and it must be started with `--transfer_from` (a
`--resume_from` of a full-training checkpoint fails loudly on the optimizer
parameter-group sizes, because the generator's AdamW is built from
`requires_grad` parameters only).

### Codebook loss weighting (stage 2)

The per-codebook cross-entropies are **not** averaged uniformly. `CodeTransformer`
combines them as

```
loss = sum_k w_k * CE_k / sum_k w_k        w = CodeTransformer.loss_weights(epoch)
```

controlled by two optional keys in `configs/transformer.yaml`:

- `transformer.codebook_weights` — list of `codec.codebook_num +
  pitch_codec.codebook_num` floats, order `spec0..spec7, pitch8, pitch9`. Absent
  (or all `1.0`) reproduces the historical `losses.mean()`. Rationale for the
  shipped values: `spec0` is the coarse spectral envelope (errors there cost
  intelligibility and later books can't repair them), books 7 is near-inaudible
  residual detail, and the pitch books have a 2x larger vocabulary (`log 128`
  vs `log 64`) so their raw CE is much flatter.
- `transformer.codebook_weight_warmup_epochs` — soft curriculum: weights are
  linearly interpolated from uniform at epoch 0 to the list above at epoch
  `>= N`. `0` applies them immediately.

Notes:
- Only *relative* weights matter (the sum renormalises), and they only change
  the loss — **no re-preprocessing** is needed when tuning them.
- `code_loss`/`compute_batch_loss` take an `epoch` argument; `2_training.py`
  passes `self.current_epoch` for train and `None` (full target weights) for
  val so `val_loss` stays a fixed yardstick across the warmup.
- The weights are plain attributes, not buffers, so `state_dict` is unchanged
  and existing stage-2 checkpoints load with no key/shape drift.
- Logged per epoch as `train_loss_weight/{spec0..pitch9}`.

### Encoder → decoder conditioning (stage 2, v0.4.1)

The decoder only sees the text through cross-attention to the `PhonemeEncoder`
memory, and that channel can silently die: the loss keeps falling (acoustic
continuity is a strong prior) while the model ignores the phonemes entirely.
This is what happened in v0.4 — the encoder's pre-LN residual stream grew
~20 → ~4000 over six layers, one dimension carried ~4000 at every position,
the stock final `LayerNorm` divided by that dimension's magnitude, the memory's
variation across phoneme positions dropped to **0.7%** of its norm, and the
cross-attention became uniform (entropy / log N ≈ 0.99):
`CE(fixed phonemes) − CE(shuffled phonemes)` was **+0.003 nats**, i.e. zero.

Two `transformer` keys control it:

- `memory_norm` — `temporal` (default since v0.4.1) standardises every memory
  dimension over the *time* axis (masked instance norm + learnable
  `memory_gain`/`memory_bias`), so a runaway dimension can no longer suppress
  the others (measured on the same batch: the memory's per-dimension spread
  over phoneme positions goes from **0.007** to **1.01**, and the
  cross-attention entropy from 0.985 to 0.12 for the same queries). `layer`
  reproduces the historical single `LayerNorm` over the feature axis and exists
  only to load/evaluate ≤ v0.4 checkpoints; `none` returns the raw residual
  stream.
- `residual_scale` — GPT-2-style scaling of the *initial* weights of the
  residual output projections (`self_attn.out_proj`, `multihead_attn.out_proj`,
  `linear2`) by `1/sqrt(2·n_layers)` in the encoder and `1/sqrt(3·n_layers)` in
  the decoder, which stops the residual stream from growing in the first place.
  Initialisation only: no new parameters, no `state_dict` change.

Notes:

- A model built with `memory_norm: temporal` has two extra parameters
  (`encoder.memory_gain`, `encoder.memory_bias`) and **no**
  `encoder.encoder.norm.*`. Resuming a ≤ v0.4 checkpoint with
  `--resume_from` therefore fails Lightning's strict load; use
  `--transfer_from` (it reports the two unexpected keys and leaves
  `memory_gain` at 1.0 / `memory_bias` at 0.0), or evaluate the old checkpoint
  with `memory_norm: layer`.
- Setting `memory_norm: temporal` needs **no** re-preprocessing: it only
  changes how the encoder output is normalised at train time.

### Training window and word-boundary text crop (stage 2, v2.2)

`train.max_frames` is a **code-frame** budget at 25 Hz (48 kHz / hop 480 /
`Generator(down_factor=4)`), so the historical 256 was 10.2 s. Measured on
`transformer_hints_v2.1_wordsem_b`, the decoder's teacher-forced CE is normal
(~2.0-2.5 nats, text delta +0.2-0.5) up to column 255 and then jumps to
3.55-3.67 with text conditioning at ~0 -- exactly one column past
`max_frames + K - 1`. The shipped 512 (20.5 s) covers 99.0 % of items (93.7 % of
frames; p99 clip = 528), and at batch 16 on a 16 GB 5060 Ti is 527 ms/step /
7.4 GB (24 items at 512 would be 804 ms / 10.7 GB -- same items/hour, so 16 is
the safer point). No re-preprocessing: the codes do not change.

For a clip longer than `max_frames` the old dataset cropped only the audio and
kept the **whole transcript** (`_crop_frames`), i.e. for 23.9 % of training
frames most of the text had no corresponding audio. That teaches the model
that the start of the text need not be voiced, which is the "skips the first
few words / Traveler!" symptom. `train.word_crop` (default true) now snaps the
window **inwards to whole words** using the `.cond` fields written by
`hints/build.py --words` (`phone_word_idx`, `word_start_f`, `word_slot_f`;
`word_slot_f` is start-to-start, so word `i` ends where word `i+1` starts and
the last word ends at the clip end). The returned phone slice therefore
contains exactly the words in the audio, and all per-phone hint arrays are
sliced by the same span. Partial boundary words are dropped rather than kept
(a word of audio without text is the same disease); losing < 1 word at each
edge is deliberate. A missing/stale `.cond` (stale = `n_phone` mismatch, i.e.
the phonemizer changed after it was built) falls back to the old crop and is
counted in `n_word_crop_fallback`; a stale file still keeps its clip-level
intensity/register channels, only the per-word fields are dropped.

**Equal start frames are grouped.** `word_start_f` comes from the aligner and
`word_slot_f` is start-to-start, but the aligner gives two adjacent words the
**same** start frame for ~6 % of word pairs (114 225 words over the 151 653-clip
corpus). The first of such a pair gets a zero-length "slot", and a crop that
started at it would drop its phones while keeping its audio. `_word_spans`
therefore collapses runs of equal starts into one crop segment; `bounds[g]` maps
the group to its first word index, so the phone span stays contiguous. The
timing hint is repaired too: `_load_hints` sets `hint_slot` to **absent** (level
0, a trained state) for the first word of an equal-start pair instead of the
bogus 1-frame bucket. Pitch/word-semantics hints are untouched (they do not
depend on the boundary).

**Degenerate per-word durations are audited, not guessed.**
`scratch/audit_word_alignment.py` reports `word_slot_f / phones_in_word` and can
write a blocklist consumed by `train.alignment_blocklist` (paths are dropped at
filelist-build time, counted in `n_blocklisted`, printed at startup).
**`--source-filelist` is required for the real metric**: `phone_word_idx` indexes
g2pen **BPE tokens**, and the tokenizer merges phones (`FAY1N` = F AY1 N) and
attaches boundary markers, so `slot / token_count` is not frames/phone. With the
token proxy, 3.7 % of clips look like a degenerate first word; with real phones
it is **0.3 %** (477 clips over the full corpus; 69 % of them are also
equal-start pairs). The flagged words are overwhelmingly **vocatives, names and
interjections at the start of a line** — "Paimon," "Traveler!", "Alright",
"Forget", "Lyneyyyy" — which is exactly the "skips the first word" symptom.
Mid-sentence there are more (≈0.8 % of words with ≥3 phones < 1 f/phone), but
two thirds of those are the equal-start artefact; the non-equal-start remainder
is again dominated by names/vocatives ("Paimon", "Traveler") and a few adverbs
("about", "even", "always"). That is why the shipped blocklist targets the
*first* word only — dropping clips on "any word" would remove ~8-20 % of the
corpus for what is mostly a boundary artefact.
The shipped rule is `--first-word-only --min-word-phones 3` and the file is the
gitignored `data/genshin_plus_extras/degenerate_word_alignments.txt`. The audit
is ~1 min (`.cond` + transcripts, CPU), so regenerate on a fresh box; set
`alignment_blocklist: null` to disable. A broader rule (any word, not just the
first) flags ~20 %, almost all the equal-start function-word artefact above —
do not drop on that rule.

The crop is applied *before* FIM's `apply_fim`, so FIM remains a fully labelled
permutation inside a text-matched window. Keeping `fim_rate: 0.2` is fine; with
the crop fixed it is the only path that trains "start in the middle of the
text" (plain AR now always starts where its audio starts). A `fim_rate: 0.0`
control needs no shape change and can warm-start from the same checkpoint
(keep `transformer.fim: true`; `apply_fim` then sees an all-False mask).

### Truncated / mismatched transcripts (stage 2)

The v2 corpus was phonemized with `--phones_from transcript`
(`scratch/v2_pipeline/v2_rebuild.sh`), so the filelist text *is* the stage-2
conditioning. Many Genshin lines are fragments (16.3 % end in `...`), while the
audio contains the whole sentence: the model then learns to say only the prefix
of what it hears, and a WER reference is wrong by construction. Stage 1 is
unaffected (audio only).

`scratch/audit_transcripts.py` ASRs the **original source audio** (not decoded
codes) and classifies each line as `match`, `prefix_truncated` (transcript is a
word-prefix of the ASR), `mismatch`, `asr_short` or `review`, writing a
resumable JSONL cache, `transcript_drops.txt` (basenames) and
`wer_references_clean.json` (WER overrides). It is deterministic and resumable;
run the flagged subset plus a random control first:

```bash
python scratch/audit_transcripts.py --control 1000 --batch-size 16
```

Drop-only is the conservative policy: the filelist line is removed, no tensor
is changed and the existing `phone_ids` of kept clips stay valid. `dataset_codes`
matches the file by basename (the preprocessed filelist has no audio path);
`train.transcript_blocklist` points at the drop file. For WER, `drop` mode
(default) removes untrusted references; `override` mode substitutes the ASR
text for a truncated/mismatched line (circular and a different word
denominator -- use it only for diagnostics). `--reference_audit` /
`train.wer_reference_audit` applies that JSON. Keep a raw-reference arm for
honest comparisons.

Measured on the flagged subset (ellipsis/dash/open-paren, 18 686 clips) plus
1 000 no-flag controls, then all 5 137 val clips: short interjections and
spelling variants (`aw`/`oh`, `alright`/`all right`) are kept via
character/LCS/interjection checks; the first naive word-WER classifier would
have dropped 88 % of 1-clip speakers. Final policy drops 1 750 / 183 995 train
clips (0.95 %) and 162 val clips (3.2 %; 165 references in WER `drop` mode).
The rate is strongly bucket-dependent -- 79 % of audited 1-clip-speaker clips,
47 % of 2-5, 16 % of 6-20, 7 % of 21-100, 2.9 % of 100+ -- because rare NPC
lines are disproportionately fragments/interjections. On a paired 50-utterance
val sample the reference floor moves 7.65 % -> 7.03 % (71 -> 65 errors); the
gain is real but small, and the low-data coverage cost is the reason to add a
recovery path (ASR transcript + re-phonemize, or crop) before relying on
drop-only for a low-data speaker.

### Unspoken transcript tokens: "Traveler" and speaker labels (2026-11-29)

Two token classes in `MasterDataset/genshin_full_eng_text.txt` have no
counterpart in the recording, so the stage-2 text claims words the audio does
not contain:

* **`{NICKNAME}`** is the player-name placeholder; the generator maps it to
  "Traveler".  The English VO voices that slot in only about half of the lines
  -- the rest are recorded addressing the player without a name (the game
  inserts the chosen name at runtime).
* **Colour-wrapped speaker labels** (`<color=#37FFFF>Paimon: </color>`) in
  multi-speaker lines.  They are scene metadata, never read out.  Lines that
  carry a label *and* a name aligned only 29 % of the time (vs 92 % plain).

Measured with `scratch/audit_nickname.py` (ASR of the original audio, aligned
slot by slot): **2,066 `{NICKNAME}` lines, 51.3 % of slots voiced**; a control
group of **643 lines with a literal "Traveler" is voiced 99.1 %**, so the
classifier's false-negative rate is low.

The repair is at the listing level, because that is what every downstream
corpus reads:

* `MasterDataset/genshin_text.py` now owns the normaliser (imported by
  `gather2_text.py`); `strip_speaker_labels` defaults to **True**.
* `gather2_text.py` no longer executes `mlp_main()` at import, `get_chars`
  returns `sorted(...)` (set iteration order used to reorder every regenerated
  listing, and with it every train/val split), and `genshin()` applies an
  optional `genshin_nickname_decisions.json`.
* `scratch/fix_genshin_listing.py --write --decisions ...` rewrites the existing
  listing **in place, order-preserving**: **1,361 lines changed** (398 label
  strips, 1,011 name drops, 48 both), 0 empty lines, 0 unexplained diffs.  The
  per-line audit trail is `MasterDataset/genshin_text_changes.jsonl`.
* The same script mirrors `filelists_2/genshin_full_eng_text_linux.txt`.

Artifacts: `scratch/genshin_repair/{nickname_audit.jsonl,nickname_decisions.json,
genshin_text_changes.jsonl,nickname_exceptions.json}`, `scratch/vendor/
gather2_text.py.orig` (the pre-repair generator; MasterDataset is not
version-controlled).  `filelists_2/genshin_full_eng_text.txt` is now a
**symlink** to the canonical `MasterDataset/genshin_full_eng_text.txt`: it was a
stale copy, and `load_references` (which globs `filelists_2/*.txt`) silently
preferred it, so every WER reference and every re-alignment used the old text
until it was synced.  **7 clips are exceptions**
(`MasterDataset/genshin_text_exceptions.json`): their edited line cannot be
re-aligned by `hints/build.py` (the g2pen tokenizer cannot reconstruct quotes /
`[UNK]`), so they keep the published text and the fixer skips them.

One trap found the hard way: the first name-drop implementation glued the
remaining punctuation to the next token ("Traveler, look here." -> "look
here." was right, but "Traveler,look here." came out of the sentinel-based
`drop_slots` because the leading-punctuation regex matched the sentinel).  994
lines were affected and had to be re-phonemized/re-aligned a second time.  The
fixer now verifies that applying an edit only *deletes* words (the new word
sequence must be a subsequence of the old), and the audit's `drop_slots` keeps
leading punctuation in its own token.  Re-processing a second time cost ~25 min
for 888 clips, so always run the fixer dry and check its diff count before
touching the corpus.

Reprocessing the affected clips (1,257 of the 1,361 are in the corpus; 888 of
them were redone after the `drop_slots` bug above):
`2_preprocess.py --only phones --phones_from transcript --no-filelists` on a
subset filelist (the new `--no-filelists` flag stops a subset run from
overwriting the corpus train/val split), then `hints/build.py --words --force`
for the same subset, then delete their `word_timing.json` and re-run
`26_guided_tts/scratch/realign_words.py`, then rebuild the plan caches.
Phones-only rebuilds are idempotent (byte-identical `.phone_ids` for unchanged
text, verified), and a 2-clip `--words` re-run changed only float16 pitch
anchors, so the subset is safe.  `hints/build.py --allow-dropped-words` accepts
the 4.6 % of edited clips whose forced alignment drops one word (the hard
phone-sequence invariant still has to hold); without it those clips keep stale
word fields.  Results: 1,251 + 887 conds with word fields consistent with the
new phones, 0 inconsistent, 6 clips with no word fields (they had none before),
+190 usable plans across genshin+mlp, `plans_ctc_val` 4,857 clips, and the
206 affected WER references re-audited (2 now use the ASR text, 0 dropped).

### Non-speech annotations (stage directions)

The Genshin transcripts write nonverbal sounds as `*sigh*`, `*panting*`,
`*clears throat*`, ... — **1 845 clips (1.2 %), 1 143 with the annotation first
and 75 annotation-only**. `features.strip_stage_directions` removes a `*...*`,
`( ... )` or `[...]` span only when its lowercased text is in
`STAGE_DIRECTION_ANNOTATIONS`; anything else (Expresso's `*no*`, Genshin's
`*are*`/`*some*`) is **emphasis**, so only the asterisks go and the word stays.
Do not add real words to that set. Both phone paths apply it (`align` +
`phonemize_items` and `phonemize_text`), so the aligner and transcript corpora
stay identical; the inference REPL gets it for free via `phonemize_text`.

The published corpus was phonemized *before* this existed, so those spans are
real words in `phone_ids` (`*sigh*` -> `SAY1`, `*ahem*` -> `AH0 HHIY1 M`) and the
model is being trained to pronounce a sigh over sigh audio. A rebuild is
`2_preprocess.py --only phones --phones_from transcript` (cheap, no audio/ASR),
then `hints/build.py --words` (the expensive part — the `.cond` word timings must
match the new phone sequence). Until then, `train.stage_direction_blocklist`
drops the affected clips; `scratch/find_stage_directions.py --out-blocklist`
regenerates it. The shipped v2.2 config uses both blocklists (2 188 train / 100
val clips, 1.5 % / 1.9 %). Set that key to `null` once the corpus is rebuilt.

### Decoder RoPE (stage 2, v2.2)

`transformer.rope: true` replaces the decoder self-attention's absolute
sinusoidal table with RoPE (`modeling/transformer.py:RotaryMultiheadAttention`)
and stops adding the table there. It adds **no parameters** -- the subclass
keeps `nn.MultiheadAttention`'s `in_proj_weight` / `in_proj_bias` /
`out_proj.*` keys exactly -- so a checkpoint loads with no shape change. The
only trace is a persistent `rope_marker` buffer, which `uses_rope(state)`,
`stage2_repl`, `eval_stage2_checkpoints.py`, `eval_stage2_wer.py` and
`test_stage2_conditioning.py` read from the checkpoint (a parameter-free flag
cannot be inferred from tensor shapes). `2_training.check_special_layout`
refuses `--resume_from` across the flag in both directions and prints a NOTE
for `--transfer_from` (the weights transfer, the positional function has to be
relearned).

The encoder deliberately **keeps** the sinusoidal encoding: its memory is what
carries absolute phone order into cross-attention, and rotating the
decoder->phone axis would not mean "this phone at this time". Only the decoder
self-attention needs translation invariance. The motivation is measured, not
speculative: shifting the decoder table by +128 on a *short*, in-distribution
item already raised CE 2.31 -> 3.09 and killed the text delta (+0.34 -> +0.01),
and +256 reproduced the long-context cliff. Note `TransformerEncoderLayer`'s
fused **eval** fast path bypasses `forward()` entirely (which would silently
drop the rotation outside training); `RotaryMultiheadAttention` forces
`_qkv_same_embed_dim = False` to disable it. The decoder has no such path.

The REPL's duration display was also wrong (`sampling_rate // hop_length` = 100
Hz, but codes are 25 Hz), so every printed length and every `f` request was 4x
off; it now reads `data.code_down_factor: 4`.

### End-of-utterance token (stage 2, v0.5)

By default the decoder can only ever be asked for a fixed number of frames, so
every utterance is padded/truncated to `max_frames` (too long == trailing
babble, too short == clipped words). `transformer.eos_token: true` gives every
codebook **one extra output class** at index `vocab_size + 1` (pad/BOS stays at
`vocab_size`) and teaches the model where a clip ends:

- **Training** — `CodeTransformer._append_eos` appends one EOS frame at frame
  `code_lengths[b]` (i.e. right after the last real frame) to *every* codebook's
  stream, and this happens **before** `build_delay_pattern`, so "emit EOS" is a
  normal next-token target in each book (codebook `k`'s EOS lands in column
  `n + k`). It is only added for samples flagged `complete` — `dataset_codes`
  reports whether the item ended at the clip's real end; random mid-clip crops
  (the usual training case) get no EOS, otherwise the model would learn to stop
  after `train.max_frames` frames.
- **Inference** — `generate` stops at the first EOS from codebook 0 (it leads
  the delay pattern, so its column index *is* the frame count), still decodes
  the `K - 1` delay-tail columns, trims the result to the predicted lengths and
  handles a ragged batch by **repeating each shorter sample's last frame**, never
  the pad id (`vocab_size` is out of range for the stage-1 codec). `max_frames`
  becomes an upper bound, and `generate(..., return_lengths=True)` returns the
  per-sample frame counts. `stop_on_eos=False` restores the old fixed-length
  behaviour; the EOS class is masked in book 0 then, and in *every* book except
  the leading one always (only book 0 decides the end, and an EOS id in the
  output would be an out-of-range codec index).
- **Checkpoints** — the extra class widens all codebook embeddings and heads
  (`v + 1 -> v + 2` rows, plus one bias element per head), so an EOS-less
  checkpoint can **not** be `--resume_from`'d (Lightning's strict load fails on
  ~30 shapes, and the optimizer state is positional). `2_training.py` calls
  `check_eos_layout` and raises a `SystemExit` with that message — also for the
  reverse direction (EOS checkpoint, `eos_token: false`), which has no helper.
  Warm-start with `--transfer_from` instead: `expand_state_dict_with_eos` pads
  the old rows (and biases) with zeros, so only the new EOS class is fresh (a
  neutral logit, ~`1/(v+2)` probability, which then has to be learned).
- **Logging** — the new `sample/gen_frames_{j}`, `probe/gen_frames` and
  `ood/gen_frames_{i}` scalars show how many frames the model chose; for
  `ood` that is the interesting number, because the probe deliberately allows
  more frames than any val item.
- Toggling it needs **no** re-preprocessing (codes are unchanged) — only a new
  `exp_name` (`2_training.py:train` refuses to resume an EOS-less checkpoint
  into it). `dataset_codes` always emits `complete`, so an EOS-less model
  simply ignores it.


### Fill-in-the-middle / span regeneration (stage 2, v0.6-fim, v0.6-fim2)

`transformer.fim: true` adds **two sentinel classes per codebook** (`SUF`, `MID`,
at `vocab+2`/`vocab+3` when EOS is on, `vocab+1`/`+2` otherwise) and, with
`train.fim_rate > 0`, mixes prefix–suffix–middle reordered training samples with
plain AR samples. It exists so the model can **regenerate a span** at inference:
given a bad middle frame range, keep the prefix and suffix and resynthesise the
hole.

- **Order is `prefix <SUF> suffix <MID> middle` (PSM).** The middle is generated
  *last* in the sequence, so its length is free — but for the "regenerate this
  span" UX we fix it (below), which removes the duration problem *only together
  with `length_cond`*: without a length signal the model just emits its best
  continuation and the caller chops it (see the next bullet).
- **Frame-level reorder.** `CodeTransformer.apply_fim` moves whole frames (all
  `K` codebooks together) and drops the sentinels in as full frames *before*
  `build_delay_pattern`, so the delay pattern, masking and `code_loss` are
  untouched. It is vectorised (one gather index shared by all codebooks), so it
  adds no GPU→CPU sync. AR and FIM items can share a batch: AR items are padded
  to the same width and masked exactly like the existing padding. The 2 extra
  frames per FIM item are ≈0.8 % of `max_frames`.
- **`transformer.length_cond` (v0.6-fim2) is what makes the span length
  mean anything.** By default nothing in the model's input depends on
  `middle_frames`: the prompt tokens, sentinels, region tags and positions are
  *identical* for a 6-frame and a 72-frame hole, and the middle is always the
  tail of the reordered sequence (causally, the decoder cannot even see that the
  span ends), so it could only ever infer the duration from the phonemes + the
  suffix — which a weakly text-conditioned model cannot do, and the symptom is
  exactly "infill ignores the span length" (measured on
  `checkpoints_stage2/transformer_fim.ckpt`: chance-level free-running code
  match, teacher-forced middle acc ≈0.33 at the start of the span, and the same
  first frames sampled for `m=6` and `m=72`). It adds a second per-column
  additive embedding (`decoder.len_emb`, `n_len_buckets` = 9 rows) tagging every
  column inside a span with a log2 bucket of the **frames left in it**
  (1 / 2-3 / 4-7 / … ; bucket 0 = "not in a span", which is what AR, prefix and
  suffix columns get). `apply_fim` fills it from the drawn span
  (`remaining = first_middle + m − pos`, so `MID` reports `m+1` and the last
  middle frame `1`), `infill` from the caller's `middle_frames` with the *same*
  formula. One new `(9, hidden)` table → new `exp_name` + `--transfer_from`
  (`check_special_layout` reports the missing table as a NOTE there, and refuses
  `--resume_from` / the reverse direction).
- **The per-column tags are aligned to the column's *target*, not to the token
  it holds.** `code_loss` tags input column `j` with frame `j`'s tag
  (`_tag_to_columns`), i.e. the tag of the token about to be predicted. `infill`
  used to append each frame's tag *after* emitting the column, which lagged the
  whole side channel by one column: the model was told "prefix" while emitting
  `SUF` and "suffix" while emitting `MID`, i.e. it started the span under the
  wrong region (measured: |Δlogit| ≈3.2-3.8 against the training path, versus
  ≈1e-2 now). `test_fim.py:test_infill_alignment` force-feeds the ground-truth
  middle through `infill`'s loop and asserts the logits match `code_loss`'s, so
  the two paths cannot drift apart again.
- **`transformer.region_cond`** (independent switch) adds a decoder-side
  **region embedding** (0 normal / 1 prefix / 2 suffix / 3 middle) to every
  column, like `spk_emb`. It is a *dense* side channel that says what role a
  position plays; the `SUF`/`MID` sentinels are *sparse* boundary markers and are
  smeared across `K` columns by the delay pattern, so the region tag is what makes
  "am I in the middle?" trivial for the decoder. Set `region_cond: false` for the
  sentinel-only ablation.
- **Spans** are chosen in `dataset_codes.CodeDataset._sample_fim` (training items
  only, never validation): `mid_len ∈ [fim_min_frames, fim_mid_frac·T]`,
  `prefix_len ∈ [0, T−mid_len]` uniform. `2_training.py` passes the batch fields
  through; `code_loss` reports `fim_middle_loss` (CE over middle targets only),
  `fim_middle_acc` and `fim_middle_acc_{early,mid,late}` (teacher-forced top-1 by
  third of the span — a profile that only looks good at the *end* means the
  model wraps up rather than paces) and `fim_frac` (fraction of the batch that
  was FIM), all on diagnostics steps only. The `fim_middle_*` keys exist only
  when the batch has at least one middle target: validation items are plain AR
  and their all-False mask used to yield a literal `0.0`, which Lightning then
  wrote to the same tag the probe uses (see §5's diagnostics list —
  `val_fim_middle_loss` read as 0 for a whole run).
- **`train.fim_probe_batches`** (default 2) runs the epoch-level FIM diagnostics
  on the first N *validation* batches. Val items are plain AR, so the probe
  synthesises one split for the whole batch (`p = m = T//3`, `T =
  min(code_lengths)`) and then teacher-forces four control arms that change
  exactly one input: `val_fim_text_delta` (phonemes rotated),
  `val_fim_suffix_delta` (suffix frames taken from the next sample),
  `val_fim_region_delta` / `val_fim_length_delta` (`ablate_region` /
  `ablate_length`, which zero that side channel for the call only). Plus
  `val_fim_middle_loss` / `val_fim_middle_acc` (+ `/early|mid|late`) for the base
  arm — **the only writer of those `val_fim_*` tags** (the plain validation pass
  no longer emits them for its AR batches; see §5). This is the number that
  answers "is FIM working, and on which input?" —
  `sample/fim_middle_code_match_{j}` cannot: free-running code match at 100 Hz is
  at chance even for a healthy model (measured 0.025-0.069 vs 0.35 teacher-forced
  on `transformer_fim.ckpt`), so it reads "broken" for good and bad runs alike.
- **Inference**: `CodeTransformer.infill(phonemes, sid, prefix_codes,
  suffix_codes, middle_frames)` builds the `prefix <SUF> suffix <MID>` prompt and
  samples exactly `middle_frames`, masking sentinels/pad/EOS. Splice the result in
  *time* order `prefix + middle + suffix`. `generate` still does plain AR and now
  also masks the sentinel ids. `2_training.py:_log_infill` runs this probe every
  `sample_interval` epochs on a val item and logs target-vs-regenerated codes /
  audio plus `sample/fim_middle_code_match_{j}`. `scratch/stage2_repl.py`'s `n`
  is the interactive version of the same probe on whatever was sampled last.
- **EOS + FIM.** EOS is appended after the middle only when the suffix is empty
  (the middle reaches the clip's real end); a mid-clip middle gets no EOS,
  exactly like a mid-clip AR crop.
- **Checkpoints**: `+2` rows is a shape change like EOS, so `--resume_from` a
  pre-FIM checkpoint fails; use a fresh `exp_name` + `--transfer_from`
  (`expand_state_dict_with_special`, formerly `expand_state_dict_with_eos`,
  zero-pads the new rows). `2_training.py:check_special_layout` guards both
  directions. **No re-preprocessing** — the codes are unchanged.

`test_fim.py` is the CPU smoke test (apply_fim reorder + length buckets,
mixed-batch loss, sentinel masking in `generate`, `infill`, and the
`infill`-vs-training tag alignment), safe to run next to a GPU job.

### FIM seam continuity (stage 2, v0.7-seam)

PSM puts the middle **last** in the sequence, so plain FIM never predicts
anything after the span: the join `middle_end -> suffix[0]` exists only as
something the model can *infer* from having read the suffix earlier. Measured
symptom: a locally plausible middle whose last frames do not continue into the
suffix ("disjointed"). Two independent knobs target it, both in the
`transformer` block:

- **`fim_seam_frames` / `fim_seam_weight`** (default `4` / `4.0`) up-weight the
  CE of the last N *middle* targets, i.e. the frames time-adjacent to the
  suffix. Nothing is guessed here: ground-truth middle + ground-truth suffix is
  continuous by construction, so "get these frames right" *is* "make the join
  right". Applied in `code_loss` as `sum(w*ce)/sum(w)` (one extra
  `reduction="none"` CE per codebook, only when `weight != 1`), so the loss
  scale — and therefore the effective LR — is unchanged; only the gradient
  allocation moves. `0`/`1.0` restores the historical path bit-identically.
  Objective only: no tensors, no shape change, safe to `--resume_from`.
- **`fim_lookahead: N`** (default `0`, off) makes the transition a *target*:
  `prefix <SUF> suffix <MID> middle <SUF> suffix[:N]`. `apply_fim` repeats the
  first `min(N, suffix)` suffix frames after the middle (same region 2, bucket
  0), so the CE now contains "predict the real continuation of the span"
  (`fim_lookahead_loss`/`_acc`, epoch-level `val_fim_lookahead_*`). It also
  enables the inference-time scorer: `CodeTransformer.infill_seam_score(...)`
  teacher-forces `prefix <SUF> suffix <MID> middle <SUF> suffix[:a]` and returns
  the mean CE over that block per sample, and `infill(best_of=N)` draws N
  candidates and keeps the seam-best one (per sample). That is the difference
  between ranking by a proxy and ranking by "can this span predict the known
  next frames?" — the suffix is a label, not a heuristic. `scratch/stage2_repl.py`
  exposes it as `--infill_best_of` and prints the seam CE after every `n`;
  `2_training._log_infill` logs `sample/fim_seam_ce_{j}` on a lookahead run.

Contract details:

- `fim_lookahead` adds **no parameters** but is a training-layout change, and a
  mismatched checkpoint would otherwise load with every shape matching. It
  therefore registers a persistent `net.fim_layout_marker` buffer (like
  `rope_marker`) and `2_training.check_special_layout` refuses any mismatch in
  **both** directions (fatal — there is no conversion either way).
- `fim_seam_*` are plain attributes (not buffers), so `state_dict` is unchanged
  and no guard is needed: changing them on a resume is just a loss change.
- The span geometry is shared: `_fim_bounds` is the only place the
  prefix/suffix/middle clamps live (used by `apply_fim` and by `code_loss`'s
  seam/lookahead masks), and `_fim_frame_tags` is the prompt builder shared by
  `infill` and `infill_seam_score` (`apply_fim` is its vectorised twin).
  `test_fim.py` pins both pairs together, plus a short/empty-suffix case.
- No re-preprocessing: the codes are unchanged. `fim_lookahead` needs a fresh
  `exp_name` + `--transfer_from` (an existing FIM run resumes with
  `fim_lookahead: 0`).
- Watch `val_fim_seam_acc` (last N middle frames), `val_fim_lookahead_loss/_acc`
  (the transition) and `val_fim_middle_acc/late` (where drift accumulates).
  `fim_middle_code_match_*` is still free-running and stays near chance.

### Optimizers & manual optimization (stage 2)

`TrainModule` splits the parameters between **two optimizers** via
`_split_params`:

- `torch.optim.Muon` on the **2-D hidden linear maps** (attention / FFN /
  projection matrices), with `lr * train.muon_lr_mult` (`200` → `0.02` with the
  shipped `lr: 1e-4`; see the comment in `configs/transformer.yaml`), and
- `torch.optim.AdamW` on everything else (biases, LayerNorm gains, the
  `nn.Embedding` tables and the per-codebook output `heads` — see
  `muon_include_embeddings` / `muon_include_heads` in §4's step-cost section)
  with `train.lr` / `betas` / `eps`.

Lightning ≥ 2.0 refuses multiple optimizers in automatic optimization
(`Training with multiple optimizers is only supported with manual
optimization`), so `TrainModule.__init__` sets
`self.automatic_optimization = False` and `training_step` runs the step itself:
`zero_grad` → `self.manual_backward(loss)` → clip/log → `AdamW.step()` →
`Muon.step()` → both cosine schedulers. Consequences:

- `on_before_optimizer_step` is **never called** in manual optimization (it
  hangs off the precision plugin's automatic-mode closure), so clipping moved
  into `TrainModule._clip_and_log_grads`, which `training_step` calls
  explicitly. Do not re-add a clipping hook — it would not run.
- Only the AdamW step goes through its `LightningOptimizer` wrapper; that is
  what advances `Trainer.global_step`. Muon is stepped via
  `optim_muon.optimizer.step()`, because every wrapper `.step()` counts one
  global step and two per batch would silently halve `max_steps`,
  `cosine_anneal_end`, `every_n_train_steps` and friends. One batch = one
  step per optimizer, like the old single-optimizer runs.
- `Trainer(accumulate_grad_batches > 1)` is rejected by Lightning under manual
  optimization, so `TrainModule.__init__` raises if
  `train.accumulate_grad_batches > 1`.
- `train.limit_train_batches` (absent/`null` by default) is passed straight to
  `pl.Trainer` and caps the number of training batches per *epoch*. It exists
  for deliberately short ablations: validation and the per-epoch
  `last.ckpt`/`best-checkpoint.ckpt` fire on epoch end, so a run that stops at
  `max_steps` inside its first epoch validates zero times and writes no
  checkpoint at all. Set it equal to `max_steps` for a "one short epoch" run
  (the 2 k-step wiring arms in `scratch/HINTS_V1_PLAN.md` do exactly that).
  It changes no parameter, so it needs no fresh `exp_name` on its own.
- `self.optimizers()` order is `[AdamW, Muon]` and `lr_schedulers()` is
  `[sched_adamw, sched_muon]`; `training_step` unpacks them by position, so
  keep `configure_optimizers` in that order.
- Both optimizers are plain `torch.optim.Optimizer`s, so checkpoints keep two
  `optimizer_states` + two `lr_schedulers` entries; resuming from them works
  as before (a checkpoint saved by the old single-AdamW code would not match).

### Gradient clipping (stage 2)

`TrainModule._clip_and_log_grads` clips gradients before every optimizer
step (called from `training_step`; see the manual-optimization note above),
configured by two optional `train` keys in `configs/transformer.yaml`:

- `grad_clip_val` — max value; `0` (or absent) disables clipping. The
  pre-clip norm is logged either way.
- `grad_clip_algorithm` — `"norm"` (default, `clip_grad_norm_`: clip the total
  norm) or `"value"` (`clip_grad_value_`: clip each element). Only validated
  when `grad_clip_val > 0`; anything else raises `ValueError`.

Notes:

- Clipping is done in Python, **not** via `pl.Trainer(gradient_clip_val=...)`
  — Lightning forbids that with manual optimization (and it would clip twice).
- The gradient buffers are shared by both optimizers (disjoint parameters, one
  backward pass), so clipping once protects both updates.
- Logged: `train_grad_norm` (pre-clip — the spike detector, same tag/meaning
  as before clipping existed), `train_grad_clip_scale` (factor applied,
  `1.0` = no clipping), `lr` (AdamW) and `lr_muon` at `train.log_interval`,
  and per epoch
  `train_grad_norm_max` + `train_grad_clip_frac` (fraction of steps that were
  clipped). The two epoch scalars are computed on *every* step, so they expose
  spikes that fall between two logged steps; they only exist when clipping is
  enabled.
- All of it is tensor math (no `float()` on GPU tensors and no `if tensor > x`
  in the hot path), so the call adds no per-step device sync.
- Non-finite gradients are *not* repaired: Lightning's default
  `error_if_nonfinite=False` is kept, so an `inf` norm gives a clip factor of
  0 (harmless no-op step) while `nan` grads stay `nan`. A `nan`
  `train_grad_norm` means the run is already poisoned — restart from a
  checkpoint.
- Reference magnitude with `batch_size: 8` / `max_frames: 256`: the total grad
  norm is ~0.7-1.0 at init, so the shipped `grad_clip_val: 1.0` only bites on
  spikes. Clipping changes no checkpoint shape, so it needs neither
  re-preprocessing nor a fresh run — a spike can be fixed by resuming.

### Learning-rate schedule (stage 2): the anneal ends, the run does not

Both optimizers get a `CosineAnnealingLR(T_max=train.cosine_anneal_end,
eta_min=1e-6 / 1e-6*muon_lr_mult)`. That scheduler is **periodic with period
`2*T_max`**: it decays `base -> eta_min` over the first `T_max` steps and then
climbs `eta_min -> base` over the next `T_max`. Nothing stops training at
`T_max`, so a config with `max_steps > cosine_anneal_end` (the shipped values
were 1 M vs 300 k) spends most of its life *un*-annealing — at step
`2*cosine_anneal_end` the LR is back at the full `train.lr`. `TrainModule.
_check_anneal_end` now prints a one-time warning when a run (or a
`--resume_from`) is past the end, with the step at which the LR returns to
base. Treat `max_steps == cosine_anneal_end` as the default; only exceed it if
a re-warm is deliberate.

`logs_stage2/5090_transformer_v0.7` (300 k anneal, run to 335 k) is the
cautionary example. It also looks, at first glance, like "the low LR makes it
converge faster" — it does not, and the curves say why:

| window | LR | train_loss slope /100 k | val_loss slope /100 k |
|---|---|---|---|
| 30 k-130 k | 9.7e-5 → 7.0e-5 | −0.066 | **−0.047** |
| 130 k-217 k | 7.0e-5 → 1.9e-5 | −0.172 | **−0.054** |
| 217 k-300 k | 1.9e-5 → 1.1e-6 | **−0.245** (fastest in the run) | **+0.122** |
| 300 k-336 k | 1.1e-6 → 4.4e-6 (rising) | +0.115 | −0.041 |

The train curve really is steepest exactly where the LR is lowest — but that is
memorisation, not learning: over the same window the **val** curve turns
around. The generalisation gap goes from 0.17 nats at step 217 k to 0.45 at
step 308 k; train_acc 0.360 → 0.400 while val_acc 0.3263 → 0.3220. Per codebook
the coarse book is the casualty (`val_acc/spec0` 0.386 → 0.368 while the
residual books `spec4`/`spec5` gain ~0.003), i.e. capacity moved from the
text-conditioned envelope to fitting fine detail that does not transfer.
Free-running agreement (smoothed `sample/{spec,pitch}_code_match_frac_0`) also
peaks around step 235 k and is ~30 % lower at the end.

Measured with `scratch/eval_stage2_checkpoints.py` on the same 8 val batches
(best = step 213 710, last = step 335 830):

| | best | last |
|---|---|---|
| teacher-forced `val_loss` | 2.3060 | 2.3783 (+0.072) |
| `val_acc` | 0.3278 | 0.3241 |
| `val_acc/spec0` | 0.386 | 0.368 |
| FIM middle CE / acc | 2.2557 / 0.3596 | 2.2845 / 0.3547 |

So the last 122 k steps (36 % of the run) made both the plain AR loss and the
FIM span objective worse; `best-checkpoint.ckpt` (epoch 69) is the model to
keep. Note the val minimum (step 216 763) is *not* the same step as the
`best-checkpoint` (213 710, epoch boundary) and that the free-running metric is
noisy per epoch (2 sampled items) — use the teacher-forced numbers for
decisions and the code-match curve only for trends.

The end-to-end check agrees in direction but is much noisier: WER
(`scratch/eval_stage2_wer.py`, 24 val utterances, `--ignore_eos`, paired seed)
is 14.32 % for `best` vs 14.77 % for `last`, against a **6.82 % floor** measured
by decoding the *ground-truth* codes through the same vocoder + ASR.  So the
regression is real but ~0.5 pp is inside the sampling error at that sample size
— the teacher-forced loss decides, WER says how much of the remaining error the
transformer itself contributes (about half of it, above the floor).

Because the cause is capacity/data rather than the schedule, the fixes are:
stop at the anneal end (cheap), raise regularisation (`transformer.dropout`
0.05 → 0.1), or add data — an LR re-warm only masks it temporarily (in the
`300 k-336 k` row the rising LR *raised* train loss while val kept improving
slightly, i.e. it perturbed the model out of the sharp minimum without fixing
the gap). Continuing a run past its val minimum
also needs a decision about the schedule: `--resume_from best-checkpoint.ckpt`
restores step 213 710 *and* the cosine position, so with `cosine_anneal_end:
300000` only ~86 k steps of decay remain before the LR turns around again; a
longer budget means a fresh `exp_name` + `--transfer_from` (no optimizer state)
with `cosine_anneal_end` sized to the new total.

### End-to-end WER probe (stage 2, `train.wer_interval`)

`stage2_wer.py` is the single implementation of "codes -> stage-1 audio -> ASR
-> WER".  Both `2_training.py` (the per-epoch probe) and
`scratch/eval_stage2_wer.py` (the offline eval matrix) import it, so the two
numbers are the same computation -- including the text normalisation, the WER
definition, the decoding mode and the FIM splice.  Nothing in the module imports
`2_training.py`; the ASR import is lazy inside `stage2_wer.Asr`.

The probe is off by default (`wer_interval: 0`).  When enabled it runs from
`on_train_epoch_end` every `wer_interval` epochs and logs:

| tag | arm |
|---|---|
| `wer/generated` | plain autoregressive sampling (the real number) |
| `wer/fim` | the middle third of each item's **ground-truth** codes regenerated with `CodeTransformer.infill` and spliced back in time order (prefix/suffix real) |
| `wer/reference` | the item's own codes through the same vocoder + ASR (the floor, computed once and cached) |

plus `wer/<arm>_{sub,del,ins}`.  `wer/fim` is whole-utterance, not span-only:
two thirds of the audio is real, so it sits near the floor and answers "does the
regenerated span stay intelligible and join up", not "is the content right".
`--ignore_eos` (offline) / `train.wer_ignore_eos` decode exactly the item's
length; `wer_hints: cond` supplies the item's real `.cond`, the default `null`
is the trained level-0 state.

What the logged numbers actually are:

- **`wer/<arm>` is a corpus-level ratio, not a mean of per-utterance WERs**: all
  items' edit counts are summed and divided by the *total* reference word count
  (`stage2_wer.wer_summary`), so one long line weighs more than a short one and
  the value never drifts with the item count alone.
- **`wer/<arm>_{sub,del,ins}` are raw integer counts** over the whole probe, not
  fractions or rates: the Levenshtein breakdown of turning the reference into the
  ASR hypothesis — `sub` = a reference word recognised as a different word,
  `del` = a reference word missing from the hypothesis, `ins` = a hypothesis word
  with no reference counterpart — with `wer = (sub + del + ins) / ref_words`.
  `errors`, `words` and `n` are computed but **not logged**, so these three are
  the only denominator clue in TensorBoard (their sum is `errors`, and
  `errors / wer` recovers the word count of that arm). They are also the cheap
  diagnosis: rising `del` = dropped/clipped words (early EOS, too-short
  duration), rising `ins` = extra audio after the text (babble/repetition),
  `sub` = intelligible but wrong words.
- **Text normalisation is part of the metric**: lowercase, curly → straight
  apostrophes, then only `[a-z0-9]+(?:'[a-z]+)*` tokens survive (punctuation is
  dropped, so "don't" is one word and a number counts as a word). Both the
  reference and the ASR hypothesis go through it, which is why a
  punctuation-only difference is not an error.
- **The same utterances every epoch.** `wer_items` is an *evenly spaced* pick
  from the val rows that have a reference transcript (not a random draw), built
  once at the first probe and reused (`self._wer_state`), so per-epoch numbers
  are paired. With `wer_reference_audit` the pick is made over the pre-audit pool
  and untrusted refs are removed afterwards, so raw and audit arms score a
  subset of the same utterances instead of shifting every index.
- **`wer/reference` is one cached number** (`self._wer_floor`), computed at the
  first probe and re-logged unchanged every epoch: a flat line by construction,
  and a property of *that* stage-1 checkpoint + reference set. Changing
  `train.generator_checkpoint` (or the audit file) needs a fresh run to move it.
- **`wer/fim` is conditional**: only when the model has `transformer.fim: true`
  *and* at least one item produced audio, so its `_sub/_del/_ins` counts and
  word denominator can differ from `wer/generated`'s.
- **Sampling is seeded and isolated**: code sampling uses `wer_seed` (default 0)
  inside `torch.random.fork_rng`, so an epoch's probe is reproducible and does
  not advance the training RNG (FIM spans, hint dropout).
- Config keys (`configs/transformer.yaml` `train.` block, commented there):
  `wer_interval` (0 = off), `wer_items` (50 shipped, 8 if absent),
  `wer_fim` / `wer_reference` (true), `wer_hints` (`null`|`cond`, unknown values
  print and fall back to `null`), `wer_temperature` / `wer_top_k` (null →
  `sample_temperature` / `sample_top_k`), `wer_max_frames` (1000),
  `wer_batch_size` (4), `wer_ignore_eos` (false), `wer_seed` (0),
  `wer_asr_model` (`Qwen/Qwen3-ASR-0.6B`), `wer_language` (`English`),
  `wer_source_filelists` (null → every `filelists_2/*.txt`),
  `wer_reference_audit` / `wer_reference_audit_mode` (`drop`|`override`).

Details that matter:

- The eval dataset is built separately from `self.test_dataset`: the latter is
  cropped to `train.max_frames`, while WER must score the whole utterance the
  reference transcript describes.  References come from
  `train.wer_source_filelists` (null -> every `filelists_2/*.txt`).
- `synthesize_fim` / `fim_split` (p = m = T//3) are shared with
  `_log_infill`, so the eval span and the TensorBoard probe cannot drift.
- The probe runs under `torch.random.fork_rng`, so its seeded sampling does not
  perturb the training RNG stream (FIM spans, hint dropout).  Any failure (ASR
  OOM, missing reference, no `generator_checkpoint`) prints and disables the
  probe instead of breaking the run.
- `scratch/eval_stage2_wer.py` reads `rope` / `fim_lookahead` back from each
  checkpoint (`peek_layout`), so a mixed list of runs can be scored with one
  config.  Its `--arms` default is `generated,reference,fim`; `--fim_best_of`
  ranks candidates with `infill_seam_score` on a `fim_lookahead` model.
- Sample size: 8-24 utterances gives roughly +/-3 pp at 24; treat the WER trend
  as a sanity check next to the teacher-forced `val_loss`, not a decision
  metric on its own.  A spike in `wer/fim` while `wer/generated` is flat points
  at the seam/span path, not at text conditioning.
- **Speaker breakdown.** `--by_speaker` adds a WER row per *training-clip*
  bucket (`0,1,2-5,6-20,21-100,100+`) and `--speaker_buckets 0,1,2-5
  --num_items 0` scores every val utterance from speakers an evenly spaced pick
  skips.  The counts filelist is `--speaker_counts_filelist` (default
  `train.train_filelist`); pass the *stage-1* filelist to bucket by how much
  voice data the frozen Generator had, which is what its `spk_emb` row saw.
  WER is an intelligibility metric, not a voice-similarity/naturalness metric:
  the floor is flat across stage-1 buckets even though low-data stage-1 rows
  are near random, because the vocoder stays intelligible.
- **Under-trained speaker rows.** Both stages condition on an independent
  `nn.Embedding` row per id, so there is no parameter sharing between speakers.
  Row norms track clip count (stage-2 encoder, `0/1/2-5/6-20/21-100/100+`:
  0.03/0.83/1.08/1.52/1.87/2.30; stage-1 rows of rare speakers stay at the
  ~6.0 random-init norm vs ~5.55 for 100+).  `stage2_wer.stage1_speaker_fallback`
  / `transformer_speaker_fallback` (exposed as `--stage1_spk_fallback` /
  `--stage2_spk_fallback`) replace rows below `--stage1_spk_min_clips` with the
  reliable-row mean or zero, as an evaluation control; `scratch/
  impute_speaker_rows.py` writes a patched checkpoint.  These are stop-gaps:
  a real fix needs a representation shared across speakers (speaker encoder, or
  conditioning on the stage-1 voice embedding), not a per-id lookup.

### Speaker-embedding structure (stage 2, optional)

The default conditioning is two independent `nn.Embedding(n_speakers, hidden)`
tables (`encoder.spk_emb`, `decoder.spk_emb`): no parameters are shared between
speakers, and the encoder one is added *before* `_temporal_norm`, whose mean
subtraction removes a per-clip constant.  Measured on `transformer_hints_v2.3`
(24 val utterances, `--ignore_eos`, with the `speakers.json` decode map):
zeroing the encoder table changes WER 17.98 -> 19.24 %, zeroing the decoder
table changes it 17.98 -> 17.03 % (the decoder table is not carrying WER).
Corpus skew explains the interest: 1 559 / 2 704 speakers have <= 5 clips, and
stage-2 row norms track the clip count (0.03 / 0.83 / 1.08 / 1.52 / 1.87 / 2.30
for 0 / 1 / 2-5 / 6-20 / 21-100 / 100+).

Optional switches, all default-off and all a **new parameter set** (fresh
`exp_name` + `--transfer_from`; `spk_layout_marker` is checked by
`check_special_layout` in both directions):

| key | effect |
|---|---|
| `spk_rank: N > 0` | per-id code `(N,)` + a **shared** `N -> hidden` projection (encoder and decoder each get their own code table + projection); rare ids learn `N` numbers instead of 768 |
| `spk_norm: l2` | normalise the code to `sqrt(N)` (direction only, no free norm) |
| `spk_init: zero` | start at the neutral vector instead of a random direction |
| `spk_kl_weight: w` | per-id `logvar` + Gaussian KL (`z = mu + eps*exp(logvar/2)` in training, mean at eval). Optimisation-only term, logged `train_spk_kl`; `val_loss` stays pure code CE |
| `spk_film_memory: true` | speaker FiLM applied **after** `_temporal_norm` (zero-init identity); the additive path is before the norm and cancels |

`spk_kl_weight` requires `spk_rank > 0` (the prior is on the code).  The intent
is not that any one of these is a guaranteed win: they are the controllable
axes for an ablation -- sharing (`spk_rank`), constraint (`spk_norm`/`spk_init`),
smoothness (`spk_kl_weight`), and injection site (`spk_film_memory`).  A
pretrained speaker encoder or conditioning on the frozen stage-1 voice vector is
still the only mechanism that generalises to a speaker whose id never appeared
in training.

**Measured trap: `spk_rank: 64` + `spk_init: zero` collapses voice identity.**
`transformer_hints_v2.5` (rank 64, no norm, zero init, 125 k steps, warm-started
from `v2.4`) sounds like the speakers blend together, and the numbers agree:

| per-id speaker vectors | v2.4 (full 768-d tables) | v2.5 (rank 64, zero init) |
|---|---:|---:|
| encoder mean norm / effective rank | 1.31 / 120 | 0.26 / 8.5 |
| decoder mean norm / effective rank | 2.44 / 305 | 0.11 / 12 |
| decoder norm, 1-clip speakers | 1.64 | 0.014 |
| CE(true sid) | 2.292 | 2.287 |
| CE(+random sid) - CE(true) | **+0.289** | **+0.170** |

So the *loss* is slightly better while the model uses the speaker id 41 % less:
predicting the corpus-average voice is easier, and WER cannot see identity.
`spk_init: zero` makes every speaker start from the same vector, so the model
learns the mean voice first and the codes stay tiny (a 1-clip speaker is
effectively unconditioned). Rank is a second, smaller tax: rank 64 keeps 79 % of
the v2.4 encoder table's variance but only **50 %** of the decoder's (rank 128:
66 %, rank 256: 83 %).

`scratch/eval_speaker_identity.py` measures this without audio (true vs
rolled/random `sid`, plus the geometry table above) and should be run before
trusting any speaker-layout change. `scratch/init_lowrank_speakers.py` fixes the
initialisation by warm-starting the code/projection from the truncated SVD of an
existing full table (``code = U S``, ``proj = Vhᵀ``, so ``code @ projᵀ`` is the
best rank-r fit) and writes a transfer checkpoint:

```bash
python scratch/init_lowrank_speakers.py \
    --base_checkpoint checkpoints_stage2/transformer_hints_v2.4/last.ckpt \
    --speaker_checkpoint checkpoints_stage2/transformer_hints_v2.4/last.ckpt \
    --rank 128 --out /tmp/spk_init.ckpt
# then: fresh exp_name, matching spk_rank, --transfer_from /tmp/spk_init.ckpt
```

At step 0 that reproduces the full-table conditioning (rank 64/128/256: random-id
delta +0.281/+0.285/+0.287 vs +0.289). **Do not try to patch an already-trained
zero-init run** by writing the SVD vectors into it: `v2.5` + SVD vectors scores
CE 2.322 with a random-id delta still at 0.170, because its decoder learned to
ignore the channel. Warm-start from the full-table checkpoint and fine-tune
from there; that also means the run cannot be `--resume_from`'d across the
layout, and `configs/transformer.yaml` must have `spk_init: zero` (the marker
records the *constructor* flag, not the transferred values).

### LoRA fine-tuning (stage 2, `--finetune`)

`python 2_training.py --config <cfg> --finetune --transfer_from <base>.ckpt`
switches stage 2 to a **low-rank fine-tune**: `modeling/lora.py` injects adapters
into the model at construction time, `TrainModule.__init__` freezes everything
else, and a single AdamW trains only the adapters (plus the speaker tables).

Why it exists: a *full* stage-2 fine-tune overfits a small corpus almost
immediately.  `transformer_mlp_v1` (41 869 clips, 25 speakers, `lr: 5e-6`)
reached its val minimum at ~2.6 k steps (`val_loss` 2.25) and then went
backwards to 2.36 by 15.7 k while train CE fell 2.35 -> 1.96 and
`val_acc` 0.334 -> 0.317.  The adapters are ~2 % of the parameters and the base
model (hence the whole stage-1 code space) does not move.

What is adapted (`finetune.targets`):

| target | modules |
|---|---|
| `encoder_ffn` / `decoder_ffn` | every block's `linear1`/`linear2` (`LoRALinear`) |
| `decoder_attn` | the decoder **rotary** self-attention `out_proj` |
| `decoder_qkv` | the decoder rotary self-attention fused `in_proj_weight` |

The stock `nn.MultiheadAttention` modules (encoder self-attention, decoder
cross-attention) are deliberately **not** adapted: they never call `out_proj` as
a module — `F.multi_head_attention_forward` receives its weight tensors — so a
`LoRALinear` there is inert in eval and training (measured: exactly zero effect
on the module output), and an adapter that a merge cannot fold into a weight is
a silent-correctness trap.  Adapting one means reimplementing
`nn.MultiheadAttention.forward`.  A requested target that matches no module
(e.g. `decoder_qkv` with `rope: false`) raises instead of silently training
fewer adapters than the config names.

Two model-level details that make "trained == evaluated" hold:

- `LoRALinear` **adopts** the original `weight`/`bias` parameters instead of
  wrapping the module in a child, so `state_dict()` keys are unchanged
  (`...linear1.weight`, not `...linear1.base.weight`).  That is what lets
  `--transfer_from` load a plain checkpoint into a LoRA model (every adapter
  starts at zero, i.e. an exact identity), and what makes a merge a pure
  weight fold.
- injection calls `torch.backends.mha.set_fastpath_enabled(False)`.
  `nn.TransformerEncoderLayer` has a fused **eval** path
  (`torch._transformer_encoder_layer_fwd`) that reads `linear1/linear2.weight`
  as tensors and never calls the FFN modules; with it enabled the encoder
  adapters train and then silently do nothing at inference (measured).  The
  fast path only exists in eval and the cost is irrelevant next to correctness.
  (Don't reach for `self_attn._qkv_same_embed_dim = False`: on a stock
  `nn.MultiheadAttention` that flag selects the separate-projection branch,
  which asserts because `q_proj_weight` is `None`.  Only the rotary subclass
  overrides `forward`.)

Optimizer: `configure_optimizers` returns **one** `AdamW` at `finetune.lr`
(default `5e-4`, *not* `train.lr`; a fresh low-rank weight wants ~1e-3 while a
full fine-tune of this model uses 5e-6) with a cosine over
`finetune.cosine_anneal_end` (default: `train.cosine_anneal_end`).  Muon is not
used — all hidden 2-D matrices are frozen and its `sqrt(rows/cols)` LR scaling
is meaningless for a rank-16 A/B pair.  Because Lightning returns a bare
optimizer when there is only one, the manual-optimization loop normalises
`self.optimizers()` / `self.lr_schedulers()` with `_optimizer_list()`;
`_clip_and_log_grads(optims)` takes that list and logs `lr_muon` only when it
exists.  `train.accumulate_grad_batches > 1` stays rejected (manual
optimization).

Freezing (`freeze_except_adapters`): adapters + `encoder.spk_emb` /
`decoder.spk_emb` (`finetune.train_spk_emb`, default true — a new corpus has its
own speaker ids, whose frozen rows would be whatever the base run learned for
those ids) + optionally `memory_gain/bias`.  Keep `finetune.weight_decay` at 0
so the (mostly unused) speaker rows are not decayed towards zero.

Checkpoint contract (this is a **new parameter set**):

- fresh `exp_name` + `--transfer_from`; a plain checkpoint cannot be
  `--resume_from`'d into a LoRA run (strict load misses every adapter), and a
  LoRA checkpoint into `finetune.enabled: false` is **fatal** — every base key
  would still match, so the result would silently be the base model.
- `rank`/`alpha`/`targets` are part of the contract.  `rank` changes adapter
  shapes (silently skipped on load), `alpha` changes only the scale (would load
  completely and score a different function).  Both are recorded in the
  persistent `lora_marker` buffer (`[rank, alpha, n_targets]`) and compared by
  `modeling.lora.check_lora_layout`, which `2_training.check_special_layout`
  calls for both resume/transfer directions.
- `commons.load_state_dict_mismatch` refuses to *skip* adapter keys (it would
  otherwise be a perfect-looking load of the base model).  That guards the
  eval/REPL scripts, which bypass `check_special_layout`.
- `scratch/merge_lora.py --checkpoint <lora>.ckpt --config <run cfg> --out
  <merged>.ckpt` folds the adapters into the base weights, verifies on a probe
  batch that a plain model reproduces the adapted one, and writes an ordinary
  Lightning-style checkpoint.  Use it for downstream tools instead of passing a
  LoRA checkpoint around.
- No re-preprocessing: the codes are unchanged.

Config block (`finetune:` at the config root) is documented in
`configs/transformer.yaml` / `configs/transformer_mlp.yaml`; `--finetune` only
flips `enabled`, and `--finetune_rank` / `--finetune_lr` override the two knobs
most useful for a sweep (both imply `--finetune`).

### Stage-2 step cost, Muon, and metric gating (v0.6)

Two things dominated a stage-2 step that had nothing to do with the model, both
measured on `base2` codes at the shipped `batch_size: 24` / `max_frames: 256`
(GPU wall time, `scratch/bench_stage2_step.py`, median of 10 iters over 3-5
reps, fp32/TF32; run-to-run spread is ±6 %, so treat differences below ~5 % as
noise):

| part | before | after |
|---|---|---|
| fwd+bwd | 189 ms | 184 ms |
| `clip_grad_norm_` | 5 ms | 5 ms |
| `AdamW.step()` | 1.5 ms | 2 ms |
| **`Muon.step()`** | **82 ms** | **49 ms** |
| step total | 274 ms | 241 ms (**−12 %**) |

The forward+backward itself is ~1 113 GFLOP (B=24, `T=256`) — i.e. ~3.3 TFLOP
for fwd+bwd — while Muon's orthogonalisation was ~1.26 TMAC of **bf16** work in
a *batch-independent* per-step loop.

- **`train.muon_ns_steps`** (default `3`, was the library default 5). Muon runs
  `ns_steps × 3` matmuls per parameter (`torch/optim/_muon.py`,
  `_zeropower_via_newtonschulz`: `gram`, `gram²`, `gram @ grad`), in a plain
  per-parameter Python loop — `torch.optim.Muon` has no `foreach` path and
  raises if you ask for one (`"Foreach is not supported for Muon yet"`), so
  that is ~2 400 small, serially dependent kernel launches per step. 5 → 3
  removes 40 % of the FLOPs and ~40 % of the measured time.
- **`train.muon_include_embeddings` / `train.muon_include_heads`** (both
  `false`): embeddings and the per-codebook output heads now go to AdamW. The
  two `(4096, 768)` speaker tables alone were 52.8 GMAC of Newton–Schulz work
  per step (4.2 % of all of it) on matrices where only the handful of ids
  present in the batch has any gradient — the update is a linear combination of
  the *rows* of the gradient, so orthogonalising it is close to meaningless.
  The heads are the CE projection (a loss head), and
  `Muon._adjust_lr` was also scaling their and the embeddings' LR by
  `sqrt(max(1, rows/cols))` — 2.3x for a 4096×768 table versus 1.0 for the
  square attention matrices. Reference Muon excludes both for the same reasons.
- **Metric gating.** `code_loss` used to compute, for every one of the 10
  codebooks on *every* step, a second full `softmax` (for
  `code_usage_entropy`), an `argmax` pass, two boolean-mask gathers and an
  `if valid.any():` — that last one is a GPU→CPU sync, 10 per step. Then
  `_log_step_metrics` did ~30 `.detach().float().cpu().tolist()` calls, i.e. ~30
  more syncs plus ~33 `add_scalar` writes into TensorBoard, every step. Now:
  `code_loss(..., diagnostics=False)` skips the accuracy/entropy block
  entirely, `training_step` passes `False` on the steps Lightning would not log
  anyway (`global_step % train.log_interval`), the masked reductions keep pad
  positions out by multiplication (`clamp_min(1)` denominators, no branch), and
  the per-codebook vectors go to the CPU as one stacked tensor. `train_loss` is
  still logged every step, so the progress bar and per-step curves are
  unchanged in cadence; `train_acc`/`train_loss/spec0..pitch9` etc. now update
  every `log_interval` steps instead of every step (they were already
  `on_epoch=False`, so nothing aggregated is lost). `val_*` still computes
  everything on every batch because those *are* epoch-aggregated.
- **`train.compile_decoder`** (default `false`): compiles
  `DelayCodebookDecoder._forward_impl` with `dynamic=True`, patching the
  `forward` attribute rather than wrapping the module (an `OptimizedModule`
  would prefix every decoder key with `_orig_mod.` and break checkpoint
  loading — verified: 325 keys, no `_orig_mod`, in a checkpoint written by a
  compiled run). **Measured ~1.0x** (241.8 vs 246.9 ms median over 5 reps,
  inside the noise): the stack is large-GEMM bound, and FFN is ~8x the attention
  FLOPs at `L=265`, so there is no launch overhead left to recover. It exists
  for model shapes where that changes. The compiled call needs an **explicit**
  function signature — `code_loss` passes `sid=` as a keyword and
  `torch.compile` rejects a lambda that lacks it.
- **Batch size.** Because `Muon.step()` is batch-independent, throughput should
  improve with batch until something else saturates. Measured (median of 10
  iters, one run per point): `B=24` 247 ms → 350 items/h, `B=32` 320 ms → 360
  items/h, `B=48` 521 ms → 332 items/h. So the shipped 24 is already near the
  plateau and 48 is *worse*; do not assume a bigger batch buys throughput here,
  measure with the script. **Those points were all measured with a uniformly
  shuffled batch order, i.e. with 60 % padding** (mean width 316 frames in a
  16-item batch); with `train.bucket_batches` the width halves and the plateau
  moves — `B=24` measures 464 k items/h vs 161 k for the old order at `B=16`
  (see the next section).
- `_LayoutGuard` (`LayoutCheckedAdamW`/`LayoutCheckedMuon`) exists because a
  checkpoint's optimizer state is matched **by position**: changing the split
  makes `Optimizer.load_state_dict` raise `loaded state dict contains a
  parameter group that doesn't match the size of optimizer's group` (and, if
  the counts happened to coincide, would silently attach the moments to the
  wrong tensors). It keeps the loaded weights and the group hyperparameters and
  drops only the per-parameter state, with a printed warning, so a
  `--resume_from` across a split change continues instead of dying.
  `train.muon_ns_steps` lives in the Muon group's dict and would be restored
  *from the checkpoint*, so `_apply_muon_settings` re-applies the configured
  value in `on_train_start` and prints when it overrides the checkpoint's.

### Length-bucketed batching (stage 2, v2.3)

`train.bucket_batches` (default `true`) replaces the uniform `shuffle=True`
train loader with `dataset_codes.LengthBucketBatchSampler`: shuffle the index
list, cut it into pools of `train.bucket_pool_batches` batches (default 8),
sort each pool by length, and emit `batch_size` chunks (shuffled inside the
batch), re-drawn every epoch from `seed + epoch`.

Why: the collator pads every batch to its longest item, and the corpus is very
uneven — mean 124 code frames, median 99, p90 234, max 512 (v2.2's `max_frames`)
— so a uniformly shuffled batch of 16 has a **mean max of ~316-330 frames**,
i.e. ~60 % of every forward, backward and cross-entropy is computed on padding.
The loss masks those positions; the decoder still runs over them (`L = max
batch width + K - 1`, then a full CE per codebook). Measured with
`scratch/bench_stage2_step.py` (same items, same step code, median of 8):

| order | mean batch width | step | items/h |
|---|---|---|---|
| `shuffle=True`, B=16 | 316 | 358 ms | 161 k |
| bucketed pool=8, B=16 | 142 | 146 ms | 396 k |
| bucketed pool=8, B=24 | 151 | 186 ms | 464 k |

So it is a **2.5-2.9x** throughput win at the shipped recipe, and it *changes
nothing about what is trained*: same items, same crops, same FIM draws, same
optimizer, one optimizer step per batch as before — so `max_steps`,
`cosine_anneal_end`, checkpoint cadence and resume semantics keep their meaning,
and no re-preprocessing is involved. The only behavioural difference is that a
batch is length-homogeneous (measured width spread within an epoch is the
corpus's, because pools are drawn from a globally shuffled list, so every epoch
still mixes all lengths).

Implementation notes:

- `train()` calls `train_dataset.compute_lengths()` and passes the sampler to
  `DataLoader(batch_sampler=...)`; `pl.Trainer(use_distributed_sampler=False)`
  is required because Lightning's distributed-sampler rewrite only understands
  `sampler`-based loaders and would otherwise drop the `batch_sampler`.
- `CodeDataset.compute_lengths` caches to `<filelist>.lengths.npz`, keyed by
  **tensor path** and storing the *raw* frame count (the `max_frames` clamp is
  applied on read), so the cache is independent of `max_frames`, the two
  blocklists and the speaker map — a blocklisted corpus and an unblocklisted one
  share it instead of invalidating each other. Cold read is a `mmap` shape read
  (0.23 ms/item, ~13 s for 146 k items), warm read 9 ms; only missing paths are
  loaded and only a miss rewrites the file. Write failures (read-only corpus
  dir) print and continue uncached.
- The value is the *upper bound* of what an item contributes: `word_crop` can
  only shorten a long clip inwards to a word boundary, which is what the
  sampler wants (group by the bound, and the true width stays close to it).
- `train.bucket_batches: false` restores the historical uniform shuffle
  (e.g. to reproduce an older run's batch composition);
  `scratch/bench_stage2_step.py --no_bucket` compares the two.
- Validation/test loaders keep `shuffle=False`/`batch_size` — a val batch is
  padded the same way it always was, so `val_loss` stays comparable to earlier
  runs.

### Decoder input-token dropout (stage 2, v2.3)

`transformer.input_dropout` (default 0.05 in the shipped config, 0 in code)
zeroes the summed codebook embedding of a random subset of decoder **input**
columns during training only:

```python
if self.input_dropout > 0.0 and self.training:       # DelayCodebookDecoder
    keep_pos = torch.arange(L, device=x.device).view(1, L, 1) > 0
    drop = torch.rand(B, L, 1, device=x.device) < self.input_dropout
    x = x.masked_fill(drop & keep_pos, 0.0)
```

It is the cheap analogue of scheduled sampling: no sampling loop, no new
parameters, no `state_dict` change (a plain float, like `dropout`), so it needs
no fresh `exp_name` and a `--resume_from` with a different value is just a loss
change. The motivation is exposure bias — the model is trained purely
teacher-forced (plus FIM), so one bad frame during free-running decoding is an
input it has never seen, which is where the documented repetition/`seam` drift
comes from.

Properties that make it safe:

- Only the *code content* is dropped. Position (RoPE/sinusoidal), `spk_emb`,
  the FIM region/`len_emb` tags and the hint vectors are added after the mask,
  so a masked column still says "this is speaker 12, frame 400, inside a middle
  span with 6 frames left".
- Column 0 (the start-of-sequence token, which inference **always** supplies)
  is never masked — otherwise the first frame would be trained to predict from
  no context at all, a state the model never sees when decoding.
- It is a training-only branch, so `generate`/`infill`/validation and every
  probe are bit-identically unaffected (`test_bucketing.py` asserts eval output
  equality, that a p=0 model is unchanged, and that with everything masked the
  logits stop depending on the masked columns' codes while the start column
  still matters).
- Watch `val_loss` and `val_text_delta`: too large a value collapses the text
  delta before it shows up in the loss. 0.05-0.1 is the useful range; 0
  reproduces the historical behaviour bit-identically.

`test_bucketing.py` is the CPU smoke test for both (sampler coverage/epochs/
`__len__`, the length cache, and the dropout semantics above), safe next to a
GPU job.

### Conditioning-hint tensors (stage 2, `.cond`)

`hints/build.py` writes a sibling `<base>.cond` next to each `<base>.phone_ids`.
Its four modes all **merge** into the same file, so a corpus is built in stages
and each stage only tops up the keys it owns:

| mode | writes | needs |
|---|---|---|
| default | clip-level `intensity`, `register_st` (`semantic` only when `--hints semantic`) | `<base>.wave` / `.f0` in `--wave-dir`, or source audio for intensity |
| `--words` | `phone_word_idx`, `word_start_f`, `word_slot_f`, `pitch_word_st`, `pitch_word_voiced`, the V2 `pitch_anchors_*` | `--source-filelist` transcripts + audio; Qwen forced aligner |
| `--word-bert` | `word_bert` | `--source-filelist`, the existing word fields, `transformers` |
| `--fit-edges-only` | nothing — refits the level edges in `hints.json` | existing `.cond` files |

The default run uses only artefacts that already exist on disk:

```
<wave_dir>/<base>.wave    48 kHz waveform (1_preprocess.py)
<wave_dir>/<base>.f0      100 Hz f0 in Hz, 0 = unvoiced (1_preprocess.py)
filelists_2/*.txt         path|sid|transcript   (semantic / word passes)
```

No source audio and no aligner are touched *by the default run*. Source audio is
available for all four source corpora (`filelists_2/*_linux.txt`): Genshin
106 229, MLP 35 543, VCTK 43 885, Expresso-read 11 596 lines, ~100 % present on
this box. Stage-1 `.wave`/`.f0` tensors only exist for Genshin and MLP, so
`build.py` has an audio fallback: when `<base>.wave` is missing it reads the
clip's own file from `--source-filelist` (`--no-audio-fallback` disables). The
intensity hint is defined on the waveform, so that is an equivalent input;
`register` still needs an `.f0` (it comes free for the other corpora at the
alignment pass, which computes f0 anyway).

Contents (all optional; a missing key means "hint not provided"). The
clip-level and per-word values are **continuous** — the dataset buckets them at
load time, so the number of levels is a config change and never a re-run:

| key | type | meaning |
|---|---|---|
| `version` | int | 2 (the `.cond` layout with word fields / pitch anchors) |
| `n_phone` | int | `phone_ids.numel()`, the staleness anchor |
| `intensity` | float32(1) | calibrated + whisper-gated DSP prediction of **perceptual intensity** (emotional / phonation effort, 1..9). **Not loudness** — the feature set peak-normalises every clip on purpose. A deliberately coarse, *clip-level*, end-user control, not a reconstruction aid |
| `register_st` | float32(1) | voiced-median f0, semitones re: 100 Hz (absolute on disk even with `--relative-register`) |
| `semantic` | float16(384) | bge-small-en-v1.5 CLS embedding. **Removed in V2.2** — old `.cond` files still carry it, nothing reads it (see §4) |
| `phone_word_idx` | int16(n_phone) | word index of each phone (`--words`) |
| `word_start_f` | int32(n_word) | word start in code frames (`--words`) |
| `word_slot_f` | int32(n_word) | start-to-start word slot in code frames (`--words`) |
| `pitch_word_st` | float16(n_word) | word voiced-mean f0, semitones re the utterance's voiced median; NaN if unvoiced (`--words`) |
| `pitch_word_voiced` | bool(n_word) | whether the word has any voiced frame (`--words`) |
| `pitch_anchors_st` / `pitch_anchors_pos` | float16(n_word, A) | up to A `(value, position)` points of the word's f0 contour; position is a fraction of the word span (`--words`) |
| `pitch_anchor_n` | int8(n_word) | valid anchors; **0 = the word is unvoiced** (`--words`) |
| `word_bert` | float16(n_word, 768) | **V2.1** per-word `bert-base-uncased` last-hidden-state mean (`--word-bert`, text only) |

`hints.json` (next to the first `--filelist`, or `--hints-json`) carries the
provenance (DSP tier/calibration/gate, semantic model id), coverage, the
**level edges** per hint, and the word layout (aligner id, code frame rate, pitch
edges, slot-bucket count, anchor count and detector settings) plus the
`--word-bert` model/dim. The edges are equal-frequency quantiles of the corpus on
purpose: the DSP intensity regression is compressed (measured on the upstream
val slice, `dsp = 2.07 + 0.512 * label`, pred std 0.71 vs label std 0.93), so
fixed-width bins on the 1-9 scale would leave most of the level table unused.
`--relative-register` fits the register edges on the **deviation from each
speaker's median** and stores one offset per speaker in
`levels.register.speaker_means` (see §4); the `.cond` value stays absolute.

`hints/` is a port of `/mnt/data/Code/raraai/20_intensity_annotation` and is
**offline only** -- nothing that trains or runs stage 2 imports it; they read the
tensors. Two deviations from upstream, both in `hints/README.md`: the shipped
model was re-fitted under scikit-learn 1.9 (the upstream pkl was written by
1.7.2 and no longer unpickles), and the register hint uses the median voiced f0.

Word-level fields are written by the **`--words` pass** (not by the default
run): it needs forced-alignment word timestamps, so `python hints/build.py ...
--words` calls `FeatureExtractor.extract` per clip (the aligner is given the
transcript from `--source-filelist`, so no ASR runs) and
`FeatureExtractor.hint_words` turns the items into `phone_word_idx` /
`word_start_f` / `word_slot_f` / `pitch_word_st` / `pitch_word_voiced` and the
V2 anchors (`--pitch-anchors`, default 3; must match
`transformer.hint_pitch_anchors`). It is sequential on one GPU (~5 clips/s once
warm measured, i.e. ~9-20 h for the 151 k-clip corpus) and it **merges** into
the existing `.cond` instead of replacing it, so a `--words`-only re-run keeps
the clip-level hints. `--skip-existing` requires the anchor keys too, so a v1
file is rebuilt rather than left on the one-anchor fallback; `--force` redoes
the word fields for clips that already have them. The `--word-bert` pass is a
separate **text-only** merge (no audio, no aligner; ~10 min for 151 k clips at
~290 clips/s on a 5060 Ti) that needs the fields above so it can align one
vector per word; see §"Per-word semantic state" for the model contract. Three
properties make a multi-hour run safe to interrupt:

- **Writes are incremental, at every stage.** `build.py` flushes the audio stage
  in waves of `FLUSH_EVERY` (2000) clips, flushes every clip-level record after
  the embedding stage, and writes each clip's `.cond` immediately after its words
  are computed — so an interruption costs minutes, never the run. `--skip-existing`
  resumes from disk and only redoes clips whose requested keys are missing.
  Measured: killing a 200-clip run at 139 left 139 valid files and the resume
  finished the rest; with a 100-clip wave, files appear while the audio stage is
  still at 195/400. `coverage.clips_written` counts files and `coverage.writes`
  counts writes (a clip is written twice when it is flushed per stage).
  (Before this, *nothing* was written until the end, so an hour-8 failure
  discarded the entire pass — which happened twice.)
- **`--device` is validated up front** (`cpu` / `cuda[:N]`, checked against
  `torch.cuda.device_count()`), so a typo exits in a millisecond instead of
  after the aligner's weights load.
- **A partial run never refits the level edges.** `--limit` or a
  `--skip-existing` resume means only a subset of clips contributed values, so
  the existing `hints.json` edges are kept (printed as a NOTE). Equal-frequency
  edges are corpus-wide quantiles — refitting them on the last few clips would
  renumber every level for every clip. After a sharded/multi-GPU build (run with
  `--no-edges`), `--fit-edges-only` refits them from every `.cond` on disk, adds
  `coverage`, and writes `hints.json` without touching audio or any model.

The invariant that makes this safe: **both paths tokenize the words as one
sentence**. `phonemize_items` builds the sentence phone string and tokenizes it
once, then gives each item a *slice* (`phone_span`), so
`itertools.chain(it["phone_ids"])` is exactly what `phonemize_text` returns for
the same transcript -- `--phones_from aligner` and `--phones_from transcript`
produce compatible tensors, which they did not before (per-word tokenization
fragments the phones: the g2pen tokenizer merges across word boundaries, so
`ĠWAH1TĠ` is one token in context and five in isolation -- 44 vs 71 ids for one
20-word clip, and incremental prefix counts are not even monotonic, 43 → 42 when
one word merges into the previous token). `word_index_for_phones` is then just
"the stored ids are those slices → expand them", returning `None` (clip skipped,
counted, remedy printed) when they disagree -- i.e. when those `phone_ids`
predate the current phonemizer/dictionary. Measured on 200 Genshin clips: 197
reproduce exactly, 3 differ by 1-2 phones. In ASR mode (no caller transcript)
the aligner's own token list is used, so a word it cannot place is genuinely
missing -- that is a data difference, not a tokenization one.

**Two ways in, one implementation.** `hints/build.py` is the offline/bulk path
(parallel for the clip-level hints; the word passes are sequential, as their
models are); `features.py` exposes the same helpers as `hint_intensity` /
`hint_register` / `hint_semantic` / `hint_word_bert` / `hint_words` /
`extract_hints` (+ `hint_level` / `load_hint_levels` for bucketing and
`write_hints` for saving), which is the entry point for an inference UI. Those
wrappers import `hints/` **lazily**, because it adds parselmouth (Praat) and
loads the DSP / bge models -- scikit-learn and pandas are already pulled in by
`g2p_en`, so they are not the reason. `test_hints.py` asserts that
`extract_hints` and `hints/build.py` produce the *same* numbers for the same
clip (and the same 384-d semantic vector bit-for-bit).

### Conditioning hints in the model (stage 2, v0.8)

> Plan, status and measurements: **`HINTS_PLAN.md`**. This section is the spec;
> that file is the milestone/status view.

`transformer.hints: true` turns those tensors into **five additive side channels**
(one embedding each, all owned by `CodeTransformer` so the checkpoint has one
obvious place for them):

| channel | levels | where |
|---|---|---|
| intensity | `n_levels` equal-frequency bins from `hints.json` (perceptual intensity, loudness-independent) | encoder + decoder |

| register | `n_levels` equal-frequency bins from `hints.json`, fitted on the **deviation from the speaker's median** (v0.9; see below) | encoder |
| word pitch | **v2 (default): 3 per-word anchors** `(value st, position)` repeated over the word's phones, plus the phone's position in the word; **v1: 8 voiced bins** (2 st cuts in [-6, +6]) + 1 unvoiced | encoder, per phone |

| word timing | 8 log2 duration buckets (`n_slot_buckets`, fixed) | encoder, per phone |

Level id `0` is **"not provided"** in every table -- a trained state, because
`hint_dropout` (per channel) and `hint_null_all` drop hint channels on training
items. The unvoiced word-pitch class is the *last* row (`n_pitch_levels + 1`),
not `0`, so "this word has no f0" and "no hint" stay distinct.

> **Phase 0 fix: the unvoiced pitch id was colliding with the top voiced bin.**
> `word_pitch_levels` emitted `len(edges) + 1` (= 8) for unvoiced, but the voiced
> bins are `1..len(edges)+1` (the outer bins saturate), so unvoiced words were
> indistinguishable from `>= +6 st` and the table's real unvoiced row
> (`n_pitch_levels + 1` = 9) never received a gradient — measured on
> `transformer_v0.9`, `pitch_emb` row 9 was exactly 0.0. It is now
> `len(edges) + 2`. No re-preprocessing is needed (`.cond` stores the continuous
> `pitch_word_st` / `pitch_word_voiced`, and the bucketing happens at load).


Why intensity/register are corpus quantiles but pitch/timing are fixed: the
former are absolute scales, so equal-frequency edges make the table usable
across corpora; the latter are *relative* (semitones re: the utterance's voiced
median) or physical (code frames), and an inference UI has to be able to say
"raise this word a major third" / "make it 12 frames" and mean it. Quantile
edges would renumber the bins per corpus.

> **`register` is relative to the speaker (v0.9).** The channel used to be
> *absolute*, and measured on the Genshin train split it is **79 % between-speaker
> variance** (ICC(1) = 0.794; a speaker's mean bin predicts the clip's bin 66.7 %
> of the time) — i.e. largely a second, coarser `sid`, redundant with `spk_emb`
> and (being an oracle) confounded with it, so the inference knob was a
> voice-swap dial rather than a pitch dial. `val_hint_gap` cannot detect that.
> `hints/build.py --relative-register` therefore freezes one semitone offset per
> speaker into `hints.json` (`levels.register.speaker_means`) and fits the edges
> on the **residual** (`register_st − speaker median`; measured std 3.58 st,
> edges `[-2.48, -0.98, 0.34, 2.38]` st), and `dataset_codes` subtracts the offset
> at load time using the item's raw pre-`sid_map` id. A register level now means
> "this utterance is N semitones above/below this speaker's usual level", which is
> orthogonal to `sid` by construction and matches what word pitch already does.
> **The `.cond` files are unchanged** (they store the absolute value). The switch
> is presence of `speaker_means` in `hints.json`, and `transformer.relative_register`
> only *asserts* that the config agrees with the file — the level ids are identical
> either way, so nothing else can catch a mismatch. See `HINTS_PLAN.md` §8.5.

Wiring:

- **Dataset** (`dataset_codes.py`, `hints=True`): reads the sibling
  `<base>.cond`, buckets with the same `hints.json` the model reads, gathers the
  word-level fields to phones via `phone_word_idx`, crops the per-phone arrays in
  lockstep with `max_phone_length`, and applies dropout (train items only). A
  missing `.cond` is "no hints" for that clip; a **stale** one (`n_phone`
  mismatch) keeps its clip-level fields and drops the word-level ones. Both are
  counted and printed once after the first epoch (`Hints: N without a .cond,
  M stale`).
- **Collator**: pads `hint_pitch`/`hint_slot` exactly like `phone_ids`
  (0 = absent) and stacks `hint_int`/`hint_reg`.
- **Model**: `encode()` adds `int_emb(int) + reg_emb(reg)` to every phoneme and
  `pitch_emb(pitch) + slot_emb(slot)` per phone; `delay_decoder` gets one
  constant per sample (`dec_int_emb(int)`) added to every column, like
  `spk_emb`. **The sentence-level semantic channel was removed in V2.2** (it
  cost 0.004 nats and 45 % of it was predictable from the phones; see below) —
  the per-word state replaced it (V2.1 section further down).
  `decoder_hints: false` is the encoder-only ablation.
- **Every hint table is zero-initialised (v0.9).** The tables are added to *every*
  phoneme, so a random one is a large perturbation of a warm-started model's text
  memory; with zeros a `--transfer_from` reproduces its source exactly and the
  tables must earn their effect. `test_hints.py` checks both halves (zeros at
  init, a real loss change once perturbed).
- **Probes**: `train.hint_probe_batches` re-scores the first N validation batches
  with *every* channel dropped (`val_loss_nohint`, `val_hint_gap = that -
  val_loss`); `train.hint_channel_probe` drops each channel *separately* and logs
  `val_hint_channel_delta/{int,reg,sem,pitch,slot,all,omit}` plus
  `val_hint_channel_base`. Hints are audio-derived oracles, so a growing gap while
  `val_loss_nohint` rises is the leakage failure mode. Note CE deltas are ~0 for
  the clip-level channels even when the knob works (see v1.1) — they answer "is
  the channel predictive", not "is it controllable".
- **Generation runs in the trained null state, not "no hints".**
  `hint_dropout`/`hint_null_all` train **level 0** (``word_null`` for the
  per-word state, ``hint_word_valid=False``), so
  `CodeTransformer.null_hints(B, N)` is the only hint-free state the model ever
  saw. `resolve_hints()` maps `None` (and `"null"`/`"zero"`) to it;
  `"omit"` returns the `OMIT_HINTS` marker (an empty dict, *not* `None`, since
  collapsing them made the ablation arm a copy of the trained one) and omits the
  vectors entirely — a different, out-of-distribution function (measured +0.136
  nats vs +0.023 for the null state, a 52 % memory shift).
  `train.sample_hints: cond | null | omit` selects it for the TensorBoard
  samples, FIM infill, speaker and OOD probes; every log tag carries the state
  (`codes_hint/`, `codes_nohint/`, `codes_omit/`), plus `sample/hints_mode`
  (0/1/2) and a printed `=== Sampling (hints: …) ===` line.
- **Injection sites (v1.0, ship off).** The additive channels above
  `_temporal_norm` cannot express a clip-level value: the norm standardises each
  dimension over time, cancelling any position-independent offset (and a FiLM
  computed from it). `hint_film_memory` (`mem*(1+γ(h))+β(h)`) and
  `hint_decoder_proj` (`out + W·h` after the final decoder norm, before the
  heads) add post-norm paths, zero-init, each its own parameters (fresh
  `exp_name`). Measured: they carry the signal but do not improve the knob, so
  both default `false` (`scratch/HINTS_V1_PLAN.md` §5.6–5.9).
  `hint_guidance` / `hint_guidance_books` add generation-time CFG against the
  null state (`w=1` == identity, `w=0` == unconditional, second pass skipped
  when already null); the sweep is **negative** (`w=1` best), so it ships off.
- **Guards**: `check_special_layout` refuses hint tables with a different row
  count than this `hints_json` (the ids would be silently reinterpreted) and
  refuses a hints checkpoint into `hints: false`. A hints model warm-started from
  a hints-less checkpoint is the intended `--transfer_from` case (tables start
  fresh, printed as a NOTE).
- **No re-preprocessing**: the codes are unchanged; only config keys move. The
  *parameter set* changes, so it needs a fresh `exp_name` (+ `--transfer_from`),
  like `eos_token`/`fim`/`length_cond`.
- **The semantic channel was removed in V2.2**, and it was measurably dead
  weight: CE was 0.004 nats *worse* with the real bge vector than with the
  trained null state (negative at every epoch of `transformer_hints_v2`), the
  real vector sits closer to the null state than a swapped one does, 45 % of its
  leading variance is predictable from a bag of phone bigrams alone, and only
  1.5 % is linearly recoverable from the ground-truth codes (intensity: 50 %,
  register: 16 %). See `HINTS_PLAN.md` §11 /
  `scratch/hint_semantic_value.py` (historical: it reads `.cond`, not the
  model). Old checkpoints still carry `net.sem_proj`/`sem_null`; the loader
  ignores them and `check_special_layout` prints a NOTE.
  **Granularity was the problem, not the idea**: *word*-level states do predict
  word prosody beyond the phones -- bert-base token states +0.018 out-of-fold
  R2 (pitch +53 % relative), nltk POS +0.010, bge token states +0.007, while a
  hashed-spelling (lexical) control and the sentence CLS both sit at ~0.001.
  See `HINTS_PLAN.md` §12 / `scratch/hint_word_semantics_probe.py`;
  implemented as `hint_word_sem` in V2.1 (section below).
- Validation is `test_hints.py` (CPU fixture: bucketing, dropout, per-word
  gather, stale rejection, collator shapes, loss moves when hints are dropped).

### Monotone hint encoding + counterfactual margin (stage 2, v1.1)

A free per-level row left the clip-level level at 2 % of the memory norm after
433 k steps, so the "level" was a small random perturbation rather than a dial.
Two switches fix the representation (full measurements:
`scratch/HINTS_V1_PLAN.md` §5.7–5.8; scope closed in §5.9):

- **`transformer.hint_monotone`** replaces `int_emb`/`reg_emb`/`dec_int_emb`
  (`(n_levels+1, H)` rows) with one learned direction per channel times a linear
  `z(level) ∈ [-1, 1]`, plus a trained "absent" vector for level 0. Monotone by
  construction, one gradient for the whole range; `pitch_emb`/`slot_emb` keep
  their tables (categorical). New parameter set (fresh `exp_name`);
  `check_special_layout` refuses a monotone checkpoint loaded into a table model
  and vice versa (table→monotone is a NOTE under `--transfer_from`, directions
  start at zero).
- **`train.counterfactual_margin`/`_weight`/`_rate`/`_channels`**: on `rate` of
  steps, re-score the batch with each sample's level replaced by a *different*
  one and add `relu(margin - (CE_shifted - CE_true))`. The only cheap objective
  that rewards *dependence* on the level — plain augmentation trains invariance.
  It runs as a **second backward** after the main one (two live graphs OOM), and
  `counterfactual_weight` must stay well below 1 (its gradient is a full-strength
  ascent on the shifted arm); 0.2 at rate 0.25 ≈ 5 % averaged. Watch
  `train_cf_gap` climb towards `margin` and `val_loss` stay near the source.
- Diagnostics: `scratch/hint_injection_probe.py` (memory/logit shift,
  class-dependence, CE, per level) and `scratch/hint_knob_report.py` (decoded
  audio per level, `--shift` pacing). Both need the arm's **own config**:
  `load_submodule_prefix` is quiet, so a post-norm/monotone checkpoint loaded
  into a model without those flags silently loses the tensors;
  `eval_stage2_wer.load_transformer_weights` now raises instead.

### Pitch anchors (stage 2, Hints V2)

`transformer.hint_pitch_mode` selects the word-pitch representation:

- **`table`** — the v1 layout: one level id per phone, `(n_pitch_levels+2, H)`
  `pitch_emb`. Kept as the constructor default so every pre-V2 checkpoint stays
  loadable; evaluate an old run with this.
- **`anchors`** (shipped in `configs/transformer.yaml`) — each word's f0 contour
  is reduced to at most `hint_pitch_anchors` (**3**) `(value, position)` points
  and the whole vector is **repeated over the word's phones**, together with
  each phone's fractional position inside the word. The model encodes it
  monotonically (`dir_val[a] * tanh(st/6) + dir_pos[a] * (pos-0.5)`, per-slot
  nulls for unused slots, plus separate absent and unvoiced vectors).

Why: v1 stored one voiced **mean** per word — measured on Genshin words of >= 8
code frames it reconstructs the contour to 2.1 st, 3 anchors to 0.7 st, and
anchors beat uniformly spaced samples at equal count. But projecting anchors to
one value per phone is worth nothing beyond 2 (1.62 st) because a 320-440 ms
word averages 2.5 phones — hence the repeat-over-phones vector. The detector
(`hints.levels.detect_pitch_anchors`) is an exact DP over knot positions; it
reconstructs to **0.87 st** on the 885-word gate (the word mean: 2.09).

Contract and reload cost:

- `.cond` v2 adds `pitch_anchors_st` `(n_word, A)`, `pitch_anchors_pos`
  `(n_word, A)` and `pitch_anchor_n` `(n_word,)` (`0` = the word is unvoiced).
  The v1 fields are still written; a v1 `.cond` is read as **one anchor at
  pos 0.5**, so a half-rebuilt corpus trains.
- `A` is part of the checkpoint contract (`hints.json` -> `words.pitch_anchors`,
  `check_special_layout` compares it); `--resume_from` across `table`/`anchors`
  is refused in both directions, `--transfer_from` table→anchors is a NOTE
  (directions start at zero).
- **The anchors are relative to the utterance, so there is no global pitch
  knob.** Measured on `transformer_hints_v2` (step 100 k, 16 val items, paired
  greedy decode): a +-6 st shift applied to *every* anchor moves the decoded f0
  by <=0.5 st (the absolute level comes from `sid`), while +-3 st on the second
  half of the words moves that half by ~1.4 st. Flattening the per-word contour
  costs 28 % of the within-clip f0 spread. The channel is strongly predictive
  (CE +0.042 when absent, +0.064 when swapped) but it is a soft, relative
  control, not a calibrated one; `stage2_repl.py`'s `j` is a *global* shift and
  is therefore close to a no-op. Full numbers: `HINTS_PLAN.md` §11, probe:
  `scratch/hint_v2_kpi.py` (trim the decoded f0 to `return_lengths` first --
  `generate` pads the batch, so untrimmed statistics depend on batch size).
- Pitch stays encoder-only; the timing channel is unchanged. `phone_ids` do
  change (the phonemizer fixes below), so rebuilding is
  `2_preprocess.py --only phones` + one `hints/build.py --words
  --pitch-anchors 3`, plus a fresh `exp_name`. No stage-1 work.
- `scratch/stage2_repl.py` derives the mode/count from the checkpoint, and
  `j` shifts anchors in **semitones**. `hint_knob_report.py --shift
  pitch=-4,-2,2,4` is the semitone sweep (`hint_channel_probe.py` skips its
  level sweep in anchors mode; `hint_channel_deltas` still drops the channel).

### Per-word semantic state (stage 2, V2.1)

The sentence CLS is dead (§11 of `HINTS_PLAN.md`), but *word* granularity is
not. `transformer.hint_word_sem: true` (`hint_word_dim: 768`) feeds one
`bert-base-uncased` vector **per word**, repeated over the word's phones:

- **Corpus**: `hints/build.py --word-bert --source-filelist ...` writes
  `word_bert (n_word, 768)` float16 into each `.cond` (needs the `phone_word_idx`
  from the `--words` pass; no audio, no aligner; ~10 min for 151 k clips at
  ~290 clips/s on a 5060 Ti). `hints.json` records
  `words.word_bert = {model, dim, pooling}` — the width and the encoder id are
  part of the checkpoint contract (a projection trained on 768-d inputs cannot
  be fed another width, and a different encoder makes every dimension mean
  something else), enforced in the constructor and by `check_special_layout`.
- **Dataset**: `hint_word (B, N, 768)` + `hint_word_valid (B, N)`. The mask is
  the absent state (an all-zero BERT output is a legitimate vector, so zeros
  must not mean "no hint"); `hint_dropout.word_sem` (0.15) clears the mask only.
- **Model**: `word_proj: Linear(768, H)` + `word_null`, both zero-initialised,
  added to every phoneme (encoder-side, like the anchors). Decoder-side
  injection was ablated negative in v1.0.
- **Why 768 and not the probe's ~256**: the probe's saturation was a *sample
  size* artefact (`scratch/hint_word_semantics_probe.py --pca_list ...`), and a
  trained projection on 1.5 M words has no reason to keep an offline rank cap.
  Measured increments over `phones + speaker` on 30 k words: bert +0.018
  (pitch +53 % relative), POS +0.010, bge token states +0.007, hashed-spelling
  and sentence-CLS controls ~0.001.
- **No re-preprocessing of the codes**; only the `.cond` files change, so a new
  `exp_name` + `--transfer_from` is required (new parameters) and the corpus
  pass is `--word-bert` alone. A checkpoint without the channel is a NOTE under
  `--transfer_from`, and refused under `--resume_from`.


Phonemizer fixes shipped with it (see `HINTS_PLAN.md` §10):
hyphenated compounds were going through g2p_en's neural fallback
(`well-known` -> `WEH1L K AO1 N ER0`; 3.9 % of Genshin clips), typographic
apostrophes turned `don’t` into `dont` (1.9 % of Expresso tokens), `READ/VB`
was pinned to the present vowel (`RIY1D`; g2p_en's table is inverted) and `FOR`
to `F AO0 R` (it used to be identical to `FOUR`). `scratch/audit_oov.py`
generates the remaining OOV list per filelist; `test_phonemize.py --regress`
and `test_pitch_anchors.py` guard all of it.

### Text-driven duration (prototype, `transformer.duration_cond`)

The word-progress *auxiliary loss* (`transformer.word_progress`) is a per-frame
regression on the decoder hidden state. It converges in ~10 k steps and changes
nothing downstream, for a structural reason: its target
`(word_index + 0.5) / n_words` is a monotone function of **time**, not of the
text, so the head learns "roughly where am I in the clip" from positions and the
codes it has already heard; and being a masked mean over ~50 frames at weight
0.1 it delivers a decoder-side gradient ~4 orders of magnitude below the code
CE. Measured on the resulting run (`transformer_word_progress_v1`, 136 k steps
from `v2.4`): val_code_ce drifts **2.3035 → 2.3212** (memorisation) and WER is
unchanged (paired, 120 val utts, greed-free sampling: **−0.99 pp, 95 % CI
[−3.46, +1.30]**).

What the WER analysis did find (same 120 items, floor = ground-truth codes
through the vocoder + ASR = **6.08 %**):

| arm | WER | S | D | I |
|---|---|---|---|---|
| ground-truth codes | 6.08 % | – | 0.6 % | – |
| v2.4 (warm start) | 15.75 % | 117 | 8.4 % | 25 |
| word-progress run | 14.76 % | 115 | 7.7 % | 20 |

* Deletions are **tail-weighted** (last 20 % of the sentence: 18-23 %, mid 5 %,
  ground truth 0.6 %) -- ~1 word in 5 of the final fifth is never spoken.
* It is **not** a frame-budget problem: decoding every item at exactly its
  ground-truth code length makes WER *worse* (14.76 → 20.27 %, insertions
  20 → 68) because the model fills the extra frames with babble.
* It is **not** long-context drift: WER by utterance length quartile is flat
  (18.8 / 15.1 / 10.3 / 16.5 %).
* **Halving the phoneme sequence barely changes the generated length** (e.g.
  154 → 154 → 88 frames for 100 / 75 / 50 % of the text). The utterance length
  and pacing are an acoustic prior, not a function of the text -- which is the
  single root cause of both the swallowed final words and the drawn-out
  prosody.

`transformer.duration_cond` therefore conditions on duration **as an input**
instead of regressing it out of the hidden state: one additive vector per
decoder column, `prog_dir * (2p - 1)`, where `p ∈ [0,1]` is the normalised
position of the phone that should be sounding at that frame. `prog_absent` is
the trained "no schedule" vector (`train.duration_dropout`, whole clip, 0.1),
which is what inference without a duration predictor runs in.

* Dataset: `_phone_progress_targets` splits each word's `word_start_f` /
  `word_slot_f` span evenly over the phones that word owns (the same `.cond`
  fields the word crop uses), giving `dur_prog` `(T,)` + `dur_prog_mask`
  `(T,)`. Monotone and clipped to [0, 1] by construction.
* Model: `DelayCodebookDecoder.prog_dir` / `prog_absent`, both zero-init, so a
  warm start is an exact identity (verified: identical loss and identical
  `generate` output before training). Column `j` carries the tag of the frame
  it *predicts* (`progress[j]`, carried past `T`); `generate` slices the
  schedule per step, and the absent/short-schedule columns get `prog_absent`.
* Eval: `scratch/eval_stage2_wer.py --duration` supplies each item's oracle
  schedule from its `.cond`; **without** the flag the same checkpoint runs in
  the absent state, which is the paired control. `train.wer_duration: true`
  logs both every probe (`wer/generated` and `wer/generated_nodur`, same items
  and seed).
* This measured the **ceiling** of the mechanism, and the ceiling is zero:
  `transformer_duration_v1` (30 k steps from the word-progress checkpoint,
  `lr: 1e-5`) logs `wer/generated` 22.6/18.5/19.9 % against
  `wer/generated_nodur` 26.2/20.0/19.8 % -- a 3.6 pp gap that decays to 0.1 pp.
  The channel was **never learned**: `decoder.prog_dir` ends at norm 0.27
  against `input_bias` 13.2 on the same input, i.e. a ~1 % perturbation.
* Why: **the decoder has no alignment at all.** `scratch/check_alignment.py`
  captures the cross-attention of every layer: entropy / log N is **0.96-0.99**
  (1.0 = uniform) on `transformer_hints_v2.7_spk256` *and* on the prototype, at
  every layer, with the expected phone position pinned at ~0.48 whatever the
  frame. The memory is healthy (phone vectors pairwise cosine ~0, adjacent
  ~0.1), so this is the decoder ignoring a usable memory, not a collapsed one.
  A side channel cannot create an alignment that attention never learned --
  and the two earlier prototypes failed for exactly that reason.
* The text is still *read*: swapping one item's `phone_ids` for another's makes
  the model speak the swapped sentence (WER vs the swapped references 57.7 %,
  vs its own 103 %). So the model maps a **pooled** sentence representation to
  a memorised realisation; order comes from the corpus prior, not from
  attending to phones. That is why length/pacing is not text-driven, why the
  final word goes missing, and why a new corpus (the MLP fine-tunes) degrades.
* The next mechanism has to be **alignment supervision** (guided attention):
  a KL/CE from the `.cond` schedule onto the cross-attention of a few layers,
  with `need_weights=True` (the fused path does not expose weights). Judge it
  on the entropy above (low variance, no ASR) before WER. Note §4 "Encoder →
  decoder conditioning (v0.4.1)" measured 0.12 entropy after `memory_norm`;
  the current runs are back at 0.98, and nothing was watching.

### Alignment supervision (guided attention, `transformer.align_supervision`)

The fix for the above. It adds **no parameters**: the `multihead_attn` of
`align_layers` is replaced at build time by `CapturingCrossAttention` (a
subclass whose state-dict keys are exactly the parent's, like
`RotaryMultiheadAttention`), and capture is enabled only around the decoder call
inside `code_loss` -- `generate` and validation without a schedule stay on
torch's fused path. Because no tensor changes, an alignment checkpoint loads
into a non-alignment config and vice versa with no marker and no guard; only the
training loss differs.

* Target: the same `dur_prog` schedule the duration channel consumes, turned
  into a Gaussian over phones of width `align_sigma` (default 1.0 phone),
  centred on `dur_prog * n_phones - 0.5`. Masked to aligned frames and valid
  phones. `align_ce` is a per-head-averaged cross-entropy; `align_weight`
  (default 0.1) is its share of the loss, so the target's own entropy
  (~1.4 nats at sigma 1) is the floor, not 0.
* Logged: `{train,val}_align_ce` and `{train,val}_align_entropy` (the latter
  normalised by `log(n_phones)`, so 1.0 = uniform), next to `code_ce` (the pure
  code term, before any auxiliary loss). **Judge the mechanism on the entropy**,
  not on WER: it is a direct, low-variance measurement, and a 50-item WER probe
  cannot resolve the few pp the fix is aiming at.
* Measured (`transformer_align_v1`, 30 k steps from `v2.4`, lr 2e-5, weight
  0.1): `align_entropy` 0.82 -> 0.49 within 2.4 k steps and `align_ce`
  2.69 -> 1.67, with `train_code_ce` +0.06 nats and flat (a real transient, not
  the +0.45 land-slide the same checkpoint shows at lr 4e-5). The offline
  `check_alignment.py` number at step 0 is 0.96-0.99 per layer, so this is the
  first arm that moves it.
* `test_alignment.py` is the CPU guard: the term is additive and equals
  `log(n_phones)` at init, a fixed batch's entropy actually falls with only the
  alignment loss applied, and neither the no-schedule path nor `generate` ever
  enables capture.

Footguns: the codebook axis is dim 1 of `seq` (`(B, K, columns)`), so the
per-step slice is `seq.size(2)` -- using `size(1)` silently gives every step a
`K`-wide schedule and raises a shape error only once the sequence passes the
number of codebooks. `lr: 4e-5` (Muon 8e-3) on a converged checkpoint raises
the train CE by +0.45 nats inside 150 steps and does not recover; the prototype
uses `1e-5` and gains nothing from going higher, because the two channel
vectors are AdamW parameters (per-step move ≈ lr regardless of gradient
scale).


---

## 5. Conventions

- **Python version/style:** modern Python (3.10+), type hints on new code,
  `from __future__ import annotations`. No formatter is enforced, but follow
  the surrounding file's style. Newer modules (`dataset_codes.py`,
  `transformer.py`, `speaker_map.py`) use Google-style docstrings; older ones
  are less consistent.
- **Filelists** are newline-delimited, `|`-separated. Speaker id is always the
  last field. Preprocessing **skips empty lines and any line containing the
  substring `longform`**.
- **Windows long paths:** audio paths may come from Windows. Always route
  paths through `utils.win_longpath()` before `os.path.exists` / `load`.
- **Checkpoint loading:** use helpers in `commons.py`
  (`load_state_dict_mismatch`, `load_submodule_prefix`). Lightning checkpoints
  nest state under `state_dict`, and module params may be prefixed (`net_g.`,
  `net_d.`, `net_dp.`, `net.`). Always load full checkpoints with
  `weights_only=False`.
- **Devices:** default to `cuda:0` when available, else `cpu`. Both stages train
  with PyTorch Lightning `accelerator='gpu'`. **Stage 2 must run in
  `precision: 32-true` with `torch.set_float32_matmul_precision("high")`**
  (TF32 GEMMs; set in `2_training.py`'s `__main__` — keep the legacy setter,
  Lightning 2.6 still calls the legacy getter). `bf16-mixed` autocast silently
  corrupts the decoder `norm2.weight/bias` gradients by ~1e4x even at a healthy
  checkpoint, Adam amplifies that noise into a random walk of the LayerNorm
  gains, and the run explodes within a few thousand steps (this killed
  `transformer_v0.2` at step 18.8k and `v0.2.1` immediately). `precision` is
  read from `config.train.precision`, so don't delete the key. Stage 1 still
  uses `bf16-mixed`.
- **`mp.set_start_method('spawn', force=True)`** appears at the top of both
  training `__main__` blocks and is required on Linux; don't remove it.
- **Logging:** `logs_stage1/` and `logs_stage2/` hold the TensorBoard runs (one
  tree per stage — see §4; `train.log_interval` controls
  step logging). Validation audio for stage 2 is optionally logged by loading a
  frozen stage-1 Generator (`train.generator_checkpoint`); it is non-fatal if
  the checkpoint is missing, and every visual/audio log is skipped without a
  stage-1 checkpoint or TensorBoard logger. That Generator is held **outside**
  the module tree (`TrainModule._net_g_holder`, read through the `net_g`
  property), not as a submodule — see §6.19.
- **Stage-2 diagnostics.** `2_training.py` logs, per codebook, `{train,val}_`
  `loss/`, `acc/`, `usage_entropy/` (`spec0..7`, `pitch8..9`) — these per-book
  curves are always **unweighted** (raw diagnostics), whereas `{train,val}_loss`
  is the weighted combination described in §4, and
  `train_loss_weight/{spec0..pitch9}` shows the effective weights per epoch.
  It also logs
  `{train,val}_{acc,spec_acc,pitch_acc}`, `train_grad_norm` /
  `train_grad_clip_scale` (plus per-epoch `train_grad_norm_max` /
  `train_grad_clip_frac` when clipping is on — see §4), and `lr` (AdamW) /
  `lr_muon` (see §4 for the two-optimizer manual-optimization setup).
  Every epoch it also logs `val_text_delta` (plus `/spec` and `/pitch`): the
  teacher-forced CE on the first `train.text_delta_batches` validation batches
  with the phonemes rotated across samples *minus* the CE with the real ones.
  This is the "is the text conditioning alive?" signal — `val_loss` cannot show
  it, because acoustic continuity alone keeps the loss falling. ~0 nats means
  the decoder ignores the encoder memory (see §4 and
  `test_stage2_conditioning.py`); `0` in `train.text_delta_batches` disables
  the probe. Its FIM counterpart is the `_fim_probe` block (same cadence, first
  `train.fim_probe_batches` val batches): `val_fim_middle_loss`,
  `val_fim_middle_acc` (+ `/early|mid|late`), `val_fim_seam_acc` (the last
  `fim_seam_frames` middle frames), `val_fim_lookahead_loss`/`_acc` (the
  transition, only on a `fim_lookahead` run) and the four control-arm deltas
  `val_fim_{text,suffix,region,length}_delta` — see §4's FIM section. Per-step
  FIM scalars (`{train,val}_fim_middle_loss`, `_fim_middle_acc*`, `_fim_frac`,
  `_fim_seam_acc`, `_fim_lookahead_*`) come from `code_loss` on diagnostics
  steps. **`code_loss` emits those keys only when the mask actually contains
  the corresponding frames**
  (`float(fim_den) > 0`, the one deliberate sync in that diagnostics-only
  block): validation items are plain AR, so their `fim` mask is all-False and a
  `0 / clamp_min(1e-6) = 0.0` would both look like a perfect span and be written
  by Lightning's `on_epoch=True` flush to the same tags the probe writes — the
  zero landed ~4 ms *after* the probe's real number at the same step, so
  `val_fim_middle_loss` read as 0 in TensorBoard for a whole run (measured on
  `transformer_hints_v2.1_wordsem`; the `val_fim_middle_acc_{early,mid,late}`
  underscore twins were all 0.0 for the same reason). `fim_frac` is still
  reported on every batch with a mask, i.e. `val_fim_frac` is honestly 0.
  `test_fim.py` guards the empty-mask case. Every `train.sample_interval`
  epochs (and at train start) it also samples
  `sample_count` val items with `sample_temperature`/`sample_top_k` and logs
  `codes{tag}/{spec,pitch}_*` (target-vs-generated codebook heatmaps) plus the
  free-running agreement scalars `sample{tag}/{spec,pitch}_code_match_frac_{j}`,
  `mel{tag}/`, `pitch{tag}/`, and — when `train.speaker_probe > 0` and the val
  set has ≥2 speakers — `probe{tag}/*` (same phonemes re-generated per speaker,
  with `probe{tag}/{spec,pitch}_code_change_frac` and `probe{tag}/f0_delta_hz`
  as numeric "is the speaker conditioning doing anything" signals). `{tag}` is
  the hint state the sample was generated in — `_hint` (real `.cond`),
  `_nohint` (the trained null state, the default) or `_omit` (no hint vectors;
  pre-Phase-0 behaviour), and empty when the model has no hint tables — so it is
  always visible which state a clip came from; `sample/hints_mode` carries it as
  a number and the sampling pass prints it. Pitch curves come
  from `Generator.infer_from_codes(..., return_pitch=True)`, which returns f0
  in Hz at the audio frame rate (`sampling_rate / hop_length`).

  Each sampling pass also runs an **out-of-distribution text probe**
  (`train.ood_samples`, default 1; `0` disables): `DEFAULT_OOD_TEXTS` (or
  `train.ood_texts`) is phonemized on CPU via
  `FeatureExtractor.phonemize_text` with `load_qwen=False` — no ASR/aligner
  weights, ids cached after the first pass — and decoded autoregressively for
  `train.ood_frames` (default `4 * sample_frames` = 512) frames, i.e.
  deliberately longer than the val clips, which are capped at their own
  `code_len`. There is no target for unseen text, so only the generated side
  is logged: `ood/text_*`, `ood/{i}/codes_{spec,pitch}`, and (with a stage-1
  Generator) `ood/audio_*`, `ood/pitch_*`, `ood/mel_*`. Speaker is
  `train.ood_sid` or the first sampled val item's; failures are printed and
  never interrupt training.

  When `train.wer_interval > 0` the run also logs the end-to-end intelligibility
  probe from `on_train_epoch_end`: `wer/{generated,fim,reference}` plus the raw
  `wer/<arm>_{sub,del,ins}` counts and a one-line `wer @ step N: ...` printout
  (with the gap to the reference floor). Tags, arms, config keys and how to read
  them are in §4 "End-to-end WER probe"; the probe is silent (writes nothing)
  when disabled, when there is no `train.generator_checkpoint`, or after its
  first failure, which it prints and then disables for the rest of the run.

---

## 6. Footguns & gotchas

1. **Speaker-id spaces differ between stages.** The stage-1 `Generator` owns a
   frozen speaker-embedding table, so the *only* id that synthesizes the right
   voice is a **stage-1 id**. Stage-2 filelists may use unrelated ids.
   Canonicalise with `speaker_map.py`:
   - `2_preprocess.py` applies path **rules** (`--speaker_map`).
   - `dataset_codes.py` applies the **`sid_map`** fallback (no audio path
     exists in preprocessed filelists).
   - Both honour `unmapped: "skip" | "keep" | <int>`. Read the `speaker_map.py`
     docstrings before touching this.
   - `2_training.py` prints a warning if any speaker id is out of range of
     `transformer.n_speakers`.
   - **Measured on the shipped combined corpus: the ids did not line up**
     (`Nahida` was 1777 in stage 2 / 1563 in stage 1, `Paimon` 1228 / 1158;
     2 641 genshin ids map 1:1 by basename, the 127 MLP/VCTK/Expresso ids have
     no stage-1 speaker at all). Both runs used `speaker_map: null`, so every
     checkpoint made so far conditioned the transformer on one speaker and
     asked the frozen Generator to render another -- voice identity was wrong
     across the board, and the extra corpora had no voice at all.
     `speakers.json` now holds the basename-derived `sid_map`, and
     `train.stage1_speaker_map` applies it **only at `infer_from_codes` time**
     (training-time samples, `wer/*`, `scratch/stage2_repl.py --stage1_sid_map`,
     `scratch/eval_stage2_wer.py`), so an existing checkpoint renders the right
     voice without a retrain. `train.speaker_map` remains the data-time fix and
     needs a fresh stage-2 run (the transformer must be trained on the same ids
     it will decode with); setting both is a double map and is disabled with a
     warning. This is *not* the low-data problem: with the map the reference
     floor on the <=5-clip speakers moves only 35.3 -> 33.4 %, because those
     transcripts/audio are hard for ASR independently (the low-data WER is
     dominated by transcript mismatch, e.g. `"Forever may the Electro Archon
     reign..."` recognised as `"Glory to the Shogun in your everlasting
     reign."`). Voice identity needs a similarity/naturalness metric, not WER.
2. **`1_training.py` sets
   `warnings.filterwarnings('error', category=RuntimeWarning)`.** A benign
   RuntimeWarning (e.g. from numpy/pyworld) becomes a hard crash in stage 1.
   Don't casually add code that emits RuntimeWarnings there.
3. **`ultimate_xc` is imported for side effects** in both training scripts
   (`import ultimate_xc`) and never used by name. Do not "clean up" the
   apparently-unused import.
4. **Vendored code:** `modeling/vits`, `modeling/rvc`, `modeling/vits_decoder`,
   `vits_extend/` are third-party. They contain their own duplicate
   `commons.py`/`utils.py` — be careful *which* `commons` an import resolves to
   (`import commons` = repo root; `from modeling.vits import commons` =
   vendored).
5. **`--skip_existing` / `--only` / `skip_if_one_exists`:** in `2_preprocess.py`
   state is decided **per file and per tensor**, which is what lets one stage be
   re-run without the others. Each tensor is header-checked on its own
   (`tensor_shape` + `key_shape_ok`: non-empty 1-D `phone_ids`, 2-D
   `spec_codes`/`pitch_codes` with a non-zero frame count) so a truncated file is
   rebuilt instead of silently entering the filelist; the pair *reused* code
   tensors is additionally cross-checked by `code_lengths_agree`. Selected
   (`--only`) tensors are rebuilt unless `--skip_existing` finds them usable
   (`--force` overrides), while unselected tensors are reused and a clip is
   skipped with a hint if one of them is missing. A phonemizer change is
   therefore `--only phones` (no codec, no `--checkpoint`) and a new stage-1
   checkpoint is `--only codes` (no ASR/aligner weights). The old bug where the
   "already exists" check `return`ed from the *whole loop* on the first hit
   (truncating the filelists) must not come back. When the silence filter is on
   (its default — see §3) reused clips are still level-checked, which loads the
   audio but re-extracts nothing; if the source audio has disappeared the clip
   is kept as-is instead of being dropped (only a clip that still needs work is
   skipped). `FeatureExtractor` and the stage-1 `Generator` are built lazily and
   only as heavy as needed (`load_qwen=need_qwen`, RMVPE on demand), so a
   reuse-only run never constructs either and a bogus `--checkpoint` is harmless
   in that case. `1_preprocess.py` likewise skips
   per file and, with `--skip_existing`, also re-checks the clip length, so
   re-running it over an already-extracted corpus only rewrites
   `train.txt`/`val.txt` and never builds the heavy `FeatureExtractor`.
6. **Features require heavy downloads** on first use: `Qwen3-ASR-0.6B`,
   `Qwen3-ForcedAligner-0.6B`, RMVPE weights, `therealvul/g2pen_tokenizer_clean`.
   `FeatureExtractor.__init__` accepts `load_qwen=True` default; code that only
   needs spec/pitch can avoid loading Qwen when not needed.
7. **Code rates:** spec and pitch codes must have identical lengths per sample
   (both are produced at the decoder frame rate / `down_factor`). The Generator
   asserts this in `infer_from_codes`.
8. **`torch.load(..., weights_only=True)`** is used in `dataset_codes.py`, but
   `weights_only=False` is required for full checkpoints (see §5).
9. **The pitch codec predicts voicing (V/UV) itself.** `Generator.pitch_uv_proj`
   is a per-frame head trained with `c_pitch_uv` (BCE against `f0 > 0`) plus a
   small unvoiced-f0 regression weighted by `c_pitch_uv_frame`. At synthesis,
   `infer_from_codes(..., voiced=None)` thresholds these logits
   (`pitch_uv_threshold`) to decide voicing; pass an explicit mask to override.
   Consequences:
   - A stage-1 checkpoint created **before** this head existed loads it randomly
     initialized (`load_state_dict_mismatch(..., strict=False)`), so its
     predicted voicing is meaningless. Fine-tune with
     `python 1_training.py --config configs/base.yaml --pitch_only` (the head is
     in `freeze_non_pitch`'s trainable set) before relying on predicted voicing.
   - No voicing mask needs to be stored on disk for stage 2: the information
     lives in the pitch codes and is decoded by the head.
   - The pitch codec's *reconstruction* terms were gradient-starved until v0.6,
     so a pre-v0.6 checkpoint's `pitch_uv_proj` and `pitch_out_proj` are trained
     but its decoded f0 is shrunk ~2x towards the mean. `--pitch_only` does not
     fix that on its own (the pitch loss mix is identical in pitch-only mode);
     see "Pitch codec loss balance (stage 1, v0.6)" in §4.
10. **Stage-2 `decoder_speaker_cond` changes the parameter set.** The decoder
    now has its own speaker embedding (`transformer.decoder_speaker_cond:
    true`, default). Checkpoints trained without it (`transformer_v0.1`) do
    **not** load strictly: set `decoder_speaker_cond: false` *and* match the
    layer counts that checkpoint used (v0.1 was `encoder_layers: 4`,
    `decoder_layers: 10`) when resuming/transferring from it.
    `load_state_dict_mismatch` only reports shape/key mismatches, so silent
    partial loads are easy to miss — always check the reported keys.
11. **Preprocessed tensors are named by *basename* only** (`data/base/<basename
    of the source>.wave`, `data/base2/<basename>.spec_codes`). Two source files
    with the same basename in different folders therefore overwrite each other
    and both filelist lines point at the same tensor. `filelists_1/base_linux.txt`
    has 188 such collisions (502 extra lines) — 474 duplicate lines in
    `data/base/train.txt` and 27 items shared with `val.txt` — while
    `filelists_2/` currently has none. Check with
    `python dataset_duration.py data/base/train.txt data/base/val.txt`, which
    reports duplicate lines and train/val overlap.
12. **Changing `data.segment_size` requires re-running `1_preprocess.py`.** The
    generator slices training segments with
    `rand_slice_segments_with_pitch(yq, f0, spec_l, segment_size // hop_length)`
    (`modeling/generator.py`), and `x_lengths` there is the **real** clip length
    from `dataset_ac`, not the batch-padded `T`. For a clip shorter than the
    segment, `ids_str_max = spec_l - segment` goes negative, so
    `slice_segments` gets a negative start index and the slice comes back empty
    → `RuntimeError` on the assignment in `modeling/vits/commons.py`. Padding
    does not save you (`PadGroup(to_length=[257])` only lengthens the tensor).
    Because such clips are rare (a handful per 100 k), the crash lands a few
    hundred steps into a run instead of at startup. `1_preprocess.py` already
    filters them — its `min_frames` default is `segment / hop_length` — so just
    re-run it with `--skip_existing` after any `segment_size` change:

    ```bash
    python 1_preprocess.py --filelist filelists_1/genshin_full_eng_linux.txt \
        --output_dir data/genshin_full_stage1 --skip_existing
    ```

    This only re-validates lengths and rewrites `train.txt`/`val.txt`; nothing
    is re-extracted, and the val set stays ~identical (the shuffle is seeded
    with `--shuffle_seed 42`, and the 5 % split is the tail of the shuffled
    kept list, so dropping a few clips shifts only a handful of members).
13. **`transformer.eos_token` changes the parameter shapes**, so it is the one
    stage-2 switch that a `--resume_from` cannot absorb: every codebook
    embedding/head (weights *and* bias) grows by a row. `2_training.py` calls
    `check_eos_layout`, which exits with instructions in **both** directions
    (EOS-less -> EOS needs a new `exp_name` + `--transfer_from`, EOS -> EOS-less
    has no helper at all). Without that, Lightning's strict load would fail on
    ~30 tensors, and a `--transfer_from` would silently re-initialise them —
    `load_state_dict_mismatch` only reports shape mismatches, it does not fix
    them. `--transfer_from` runs `expand_state_dict_with_eos`, which zero-pads
    the old rows so only the new EOS class is fresh.
    `dataset_codes` emits the `complete` flag unconditionally, so EOS-less
    models and their configs need no change (see §4).
14. **The two stages write to separate checkpoint/log trees**
    (`checkpoints_stage1/` + `logs_stage1/` for `1_training.py`,
    `checkpoints_stage2/` + `logs_stage2/` for `2_training.py`). This is the
    point of the split: stage-1 runs are months long, so deleting a failed
    stage-2 experiment must never be able to reach them. Consequences:
    - The paths are set by `checkpoints_dir` / `log_dir` at the top of each
      `train()`. Adding a new `ModelCheckpoint` (or any other writer) **must**
      use those variables, not a literal `'checkpoints'`/`'logs'` — a single
      stray literal puts that artefact back in the shared tree.
    - `train.log_dir` in the config overrides only the TensorBoard root; the
      shipped configs set it to `logs_stage1` / `logs_stage2`. A config left
      with `log_dir: logs` silently writes both stages' runs into `logs/`.
    - Pre-split artefacts stay where they are. Both scripts only auto-resume
      from their own tree, so an old run needs `mv checkpoints/<exp>
      checkpoints_stage1/<exp>` (and the `logs/` equivalent) or an explicit
      `--resume_from checkpoints/<exp>/last.ckpt`.
    - Anything that *consumes* a checkpoint by path (`2_preprocess.py
      --checkpoint`, `scratch/test_stage1_codes.py`, `train.generator_checkpoint` in
      `configs/transformer.yaml`) is unaffected: those take a full path, so
      update it when you move a stage-1 run. Consumers *inside* `2_training.py`
      must read the stage-1 tree, never their own.
15. **`train.muon_include_embeddings` / `train.muon_include_heads` /
    `train.muon_ns_steps` change the optimizer, not the model.** The weights and
    every tensor shape are untouched, so a `--resume_from` still loads them —
    but a changed *split* invalidates the checkpoint's per-parameter optimizer
    state, which is matched by position (`Optimizer.load_state_dict` raises
    `parameter group that doesn't match the size of optimizer's group`, and
    would silently mis-assign the moments if the counts coincided).
    `LayoutCheckedAdamW`/`LayoutCheckedMuon` catch that: they keep the weights
    and the group hyperparameters, drop only the moments, and print a warning.
    `ns_steps` lives *inside* the restored group dict, so `_apply_muon_settings`
    re-applies the configured value in `on_train_start` (and prints when it
    overrides the checkpoint). Both are still best treated as "start a fresh
    `exp_name`" changes, because losing the momentum is a real (if small)
    transient. See §4.
16. **`--acoustic_only` must get a fresh `exp_name` (use `--exp_name`).** The
    mode itself is a plain attribute pair (`Generator.code_frozen`,
    `Quantizer.frozen`) — no parameter, buffer or `state_dict` key changes, so it
    cannot be detected from a checkpoint. `train()` auto-resumes whenever
    `checkpoints_stage1/{exp_name}/last.ckpt` exists, so running a fine-tune
    under the *base* `exp_name` silently resumes that run instead of transferring
    from it (and then dies on the optimizer parameter-group sizes, because the
    generator's AdamW only contains `requires_grad` parameters — the frozen
    encoders are missing from it). Always
    `--acoustic_only --exp_name <new> --transfer_from <base>.ckpt`.
    Related: the codebook freeze is a **plain attribute**, so anything that
    constructs a `Generator` and wants the mode must call
    `freeze_code_encoders()` (or `load` + re-apply); loading a checkpoint alone
    never restores it. Also do not touch the `codec`/`pitch_codec` blocks of the
    config for a fine-tune — the code space is the whole point, and a changed
    `codebook_size`/`code_dim` is a shape error at load time anyway.

17. **`transformer.fim` changes the parameter shapes** (like `eos_token`): every
    codebook embedding/head grows by 2 rows (`SUF`, `MID`), so a pre-FIM
    checkpoint cannot be `--resume_from`'d. Start a fresh `exp_name` and
    warm-start with `--transfer_from` (`expand_state_dict_with_special`
    zero-pads the new rows). `2_training.py:check_special_layout` guards both
    directions (it also covers `eos_token` now). `transformer.region_cond` adds
    a `decoder.region_emb` table — also new params, also fine via
    `--transfer_from`. `transformer.length_cond` (v0.6-fim2) adds
    `decoder.len_emb`, which `check_special_layout` treats differently: a
    checkpoint *predating* it is the intended warm-start case (printed NOTE under
    `--transfer_from`, the table starts fresh), while a checkpoint *with* trained
    length conditioning going into a `length_cond: false` model is a hard error
    — that would silently throw the trained table away. **No re-preprocessing**
    is needed: the codes are unchanged, so only `train.fim_rate` /
    `fim_min_frames` / `fim_mid_frac` change, and those are pure training knobs.
    The sentinel ids are out of range for the stage-1 codec, so
    `generate`/`infill` mask them out of every sampled column — if you add
    another sampling path, do the same.

    **`transformer.fim_lookahead` is the same kind of contract with a different
    trace.** It changes no shape and adds no parameters (it repeats the first N
    suffix frames after the middle during training), so nothing in
    `load_state_dict` would notice; a persistent `net.fim_layout_marker` buffer
    records the value and `check_special_layout` treats *any* mismatch as fatal
    in both directions. `fim_seam_frames`/`fim_seam_weight` are loss-only (plain
    attributes, no marker) and can be changed on a resume. See §4 "FIM seam
    continuity".

18. **`fairseq` turns the root logger to DEBUG at import time.** Importing
    `modeling.generator` pulls in the vendored NSF decoder
    (`modeling/rvc/my_nsf.py` → `svc_helper.svc.rvc.lib.infer_pack`), and
    `svc_helper.svc.rvc.modules.vc.utils` does `from fairseq import
    checkpoint_utils` (its `vc/pipeline.py` also imports `faiss`). fairseq's
    `models/wav2vec/wav2vec2_classification.py` runs
    `logging.basicConfig(level=logging.DEBUG)` **at module level**, which
    installs a root `StreamHandler` formatted
    `%(levelname)s:%(name)s:%(message)s` and sets the root logger to DEBUG. That
    is the source of `DEBUG:numba.core.byteflow:bytecode dump:` and
    `INFO:faiss.loader:` in the logs (measured: 47 such lines for one `njit`
    call). Consequences:
    - `logging.getLogger().setLevel(logging.WARNING)` alone is **not** enough
      when the Generator is imported lazily — `2_training.py:load_generator`
      runs at the first validation sample / OOD probe, i.e. after that line,
      and DEBUG came back (`1_training.py` and `2_preprocess.py` import the
      Generator at the top, so there the post-import reset did work).
    - The fix is `logging.basicConfig(level=logging.WARNING)` at the **top** of
      the script, before the heavy imports: `basicConfig` returns immediately
      once the root logger has a handler, so fairseq's call then changes neither
      the handler nor the level. Measured: root level 10 → 30, DEBUG lines 47 →
      0. It is in `1_training.py`, `2_preprocess.py`, `2_training.py`,
      `scratch/test_stage1_codes.py` and `scratch/stage2_repl.py`; add it to any new
      script that imports `modeling.generator` and prints to stdout.
    - `test_phonemize.py` deliberately does **not** need it: `features.py` only
      imports `svc_helper.pitch.rmvpe`, which does not reach fairseq.
    - Do not "fix" this by pinning `numba`'s logger (as the old
      `logging.getLogger('numba').setLevel(WARNING)` in `1_training.py` did):
      that silences one victim while the root logger stays at DEBUG for
      everything else.

19. **The frozen stage-1 Generator is NOT a `TrainModule` submodule.** It used
    to be (`self.net_g = load_generator(...)` in `setup()`), and because
    `nn.Module.__setattr__` registers any `nn.Module` assigned to an attribute,
    all 497 of its tensors went into `state_dict()` — i.e. into every stage-2
    checkpoint (+~134 MB each, verified: 822 keys = 325 `net.*` + 497
    `net_g.*`) and into Lightning's **strict** load contract. `setup()` only
    attaches it when `train.generator_checkpoint` resolves *on the current
    host*, so resuming on a box without that stage-1 run crashed with

    ```
    RuntimeError: Error(s) in loading state_dict for TrainModule:
        Missing key(s) in state_dict: "net_g.enc_q.pre.weight", ...
    ```

    (Lightning calls `trainer.strategy.load_model_state_dict` →
    `lightning_module.load_state_dict(ckpt["state_dict"], strict=...)`, and it
    calls `setup()` *before* restoring, so the failure depends on the host, not
    on the run being corrupt.) The generator now lives in
    `TrainModule._net_g_holder` (a plain list, so nothing is registered) and is
    read through the read-only `net_g` property, which keeps every
    `self.net_g` call site working; `state_dict()` is back to the 325 `net.*`
    keys. Consequences:
    - Old checkpoints are still resumable: `TrainModule.load_state_dict`
      drops any `net_g.*` key with a printed NOTE (those weights are never
      authoritative — the generator is rebuilt from
      `train.generator_checkpoint`). Never re-register the generator just to
      silence that message.
    - Do not assign a `Generator` to a plain-looking attribute of a
      `LightningModule` again. The same applies to any other inference-only
      helper model (`nn.ModuleList`/`ModuleDict` would register it too).
    - A missing `train.generator_checkpoint` is now merely "audio decode off"
      (printed on the first `setup()`), never a resume failure.

20. **`.cond` hint tensors are offline artefacts with three portability traps.**
    - `hints/models/dsp_intensity/*.pkl` is a joblib pickle of a scikit-learn
      estimator, so it is **bound to the sklearn version that wrote it**: the
      upstream file (1.7.2) fails to load under 1.9.x with `No module named
      '_loss'`. The shipped copy was re-fitted under 1.9.1 and reproduces the
      published metrics; re-fit after any sklearn bump (`hints/README.md` has
      the command, `hints/model_io.py` turns the failure into that message).
    - Keep `hints/` importable under its **original top-level module names**
      (`dsp_features`, `dsp_intensity`, `whisper_gate`): the pickle stores those
      module paths. `hints/__init__.ensure_importable()` puts the directory on
      `sys.path` for exactly that reason — do not "tidy" it into
      `hints.dsp_intensity` without re-pickling the model.
    - The DSP feature set puts `alpha = -120 dB` on a digitally silent frame and
      clip features are *frame means*, so a clip that is mostly digital silence
      gets an unstable intensity (up to ~0.5 away from the upstream cache, whose
      `.pt` files carry a noise floor). It only affects mostly-silent clips,
      which `2_preprocess.py` drops by default; `hints/verify_dsp.py` reports
      the clean and silent groups separately instead of averaging them.
    - **`torch.save` serialises a tensor's whole *storage*, not its view.** The
      clip-level hints are computed in batch: `encode_semantics` returns one
      `(n_clips, 384)` float16 matrix, and the builder used to store
      `embs[i]` — a row view. Every `.cond` then carried the *entire corpus*
      matrix: **116.5 MB per file** on the 151 653-clip corpus (≈0.3 MB at 400
      clips, 6 KB at 8 clips, which is why small fixtures looked fine), so
      3 784 clips filled a 440 GB volume in minutes and the run died with the
      disk at 100 %. `hints/build.py:write_cond` now (a) `.detach().clone()`s
      every tensor, which gives it a minimal storage, and (b) refuses to write
      anything over `MAX_COND_BYTES` (4 MB) with a message naming the file, so
      a recurrence is a loud failure instead of a full disk. Measured after the
      fix: 400 clips = 1.94 MB total, max 7.84 KB; the whole corpus ≈ 0.74 GB,
      and a healthy per-clip file is 4-10 KB (tensors are a few hundred bytes,
      the rest is container overhead — ~1 KB per tensor). Any builder that
      stores a slice of a batched array (`semantic`, and anything added later)
      must clone it, and the same trap applies to `features.write_hints` —
      both go through `write_cond`, so they are covered.

21. **`transformer.hints` changes the parameter set, and `hints_json` is part of
    the checkpoint's contract.** The hint embeddings (`net.int_emb`,
    `reg_emb`, `pitch_emb`, `slot_emb`, `sem_proj`, `sem_null`, `dec_int_emb`)
    are new tensors, so a pre-v0.8 checkpoint cannot be `--resume_from`'d:
    start a fresh `exp_name` and warm-start with `--transfer_from` (the tables
    load as untrained, which is reported as a NOTE). The reverse direction --
    a hints checkpoint into `hints: false` -- is fatal in
    `check_special_layout`, because it would silently throw those trained tables
    away. That check also compares the *row counts* against this run's
    `hints_json`: a different `hints.json` means a different level layout, so
    the same id would mean a different value and nothing would crash. Keep the
    exact file the run was trained with. Nothing about the *codes* changes, so no
    re-preprocessing -- and turning the switch on for an existing corpus just
    needs `hints/build.py` to have written its `.cond` files (the dataset degrades
    a missing one to "no hints", counting them for the one-time
    `Hints: N without a .cond` print).

    **V2 adds a second, independent layout switch:** `transformer.hint_pitch_mode`
    (`table` vs `anchors`) and `hint_pitch_anchors` (the anchor count). They
    change the *pitch* parameter set only, and `check_special_layout` refuses a
    mismatch in both directions (anchors→table is fatal: the trained directions
    would be dropped; table→anchors is the intended `--transfer_from` warm start,
    reported as a NOTE). `hints.json`'s `words.pitch_anchors` is compared against
    the config, because anchor slot `i` means a different point of the contour at
    a different count and no shape check would catch a *reinterpretation*. See
    §4 "Pitch anchors".

22. **`hints=None` is not "no hints" for a hint-enabled model (Phase 0).**
    `generate`/`infill`/`encode`/`forward` resolve `None` (and
    `"null"`/`"zero"`) to `CodeTransformer.null_hints()` -- the trained
    level-0 / `sem_null` state -- because that is the only hint-free state
    `hint_dropout` / `hint_null_all` ever trained. Passing no vectors at all is a
    *different* function (measured on the finished v0.9: **+0.136 nats** vs
    +0.023 for the null state), reachable only via the explicit `"omit"`, which
    returns the `OMIT_HINTS` marker: an **empty dict**, not `None`. That
    distinction is load-bearing -- resolving `"omit"` to `None` made `encode`
    re-resolve it to the null state, so the `omit` diagnostic arm read exactly
    like the trained one and hid the 0.113-nat difference it exists to measure.
    Consequences:

    - every generation path (TensorBoard samples, FIM infill probe, speaker
      probe, OOD probe, `scratch/stage2_repl.py`, `eval_stage2_checkpoints.py`)
      gets the null state for free, and the state is in the log tags
      (`codes_hint/`, `codes_nohint/`, `codes_omit/`) and in
      `sample/hints_mode`;
    - a v0.7 (hints-less) checkpoint loaded into a `hints: true` config has
      zero-valued hint tables, so for it null == omit and comparisons stay valid;
    - `train.sample_hints: cond` is the only way to log samples *with* the
      item's real `.cond`, and it is what a hint-quality claim must be measured
      on (the default is `null`, the honest no-oracle state);
    - do not add a new sampling path that forwards `hints` straight through
      from an optional argument without calling `_sample_hint_arg` /
      `resolve_hints` -- that is exactly how the mismatch above got in.

23. **`--finetune` (LoRA) is a new parameter set, and its adapters are only ever
    *additive*.** `finetune.enabled` (see §4 "LoRA fine-tuning") injects
    `lora_A`/`lora_B`/`lora_qkv_*` tensors plus a persistent `lora_marker`
    buffer, so a plain checkpoint cannot be `--resume_from`'d into a LoRA run
    (fresh `exp_name` + `--transfer_from`; the zero-initialised `lora_B` makes
    that an exact identity).  The reverse direction is **fatal** by design:
    `check_lora_layout` (and `commons.load_state_dict_mismatch`) refuse to drop
    trained adapters, because every base key still matches and the result would
    silently be the base model.  `rank`, `alpha` and `targets` are part of the
    contract; rank/alpha live in `lora_marker`.  Two sharp edges:
    - `LoRALinear` adopts the original `weight`/`bias` **parameters** (it is not
      a child module), so state-dict keys stay unchanged.  Do not "wrap more
      cleanly" with `self.base = nn.Linear(...)`: every `...linear1.weight`
      would become `...linear1.base.weight` and `--transfer_from` would drop
      the whole model.
    - Torch's fast paths bypass modules, not just kernels: the fused
      `nn.TransformerEncoderLayer` eval path reads the FFN weight tensors
      directly, and `nn.MultiheadAttention` reads `out_proj.weight` inside
      `F.multi_head_attention_forward`.  Injection therefore disables
      `torch.backends.mha` fast paths and does **not** adapt the stock
      attention modules.  If you add an adapter to a module torch reads as a
      tensor, verify it in **eval** mode (training alone hides it) and make sure
      `merge_lora` can fold it into a weight.
    - `scratch/merge_lora.py` is the way to hand a fine-tuned model to the
      eval/REPL scripts; passing an unmerged LoRA checkpoint to a config without
      `finetune.enabled` is the failure these guards exist for.



---

## 7. Useful commands

```bash
# Fetch the published stage-1 tensors (1204 .tar.zst shards, ~325 GB extracted)
# on a fresh vast.ai box; streams curl | zstd -dc | tar -x into /data, resumable.
# `--link-project .` symlinks data/genshin_full_stage1 -> <dest> for the configs.
docker/fetch_shards.sh --dest /data/genshin_full_stage1 --link-project .
docker/fetch_shards.sh --dry-run --dest /data/genshin_full_stage1   # plan only

# Stage-1 preprocessing / training
python 1_preprocess.py --filelist filelists_1/base_linux.txt --output_dir data/base
python 1_training.py --config configs/base.yaml            # auto-resumes last.ckpt

# Resume / transfer for stage 1
# (auto-resume looks in checkpoints_stage1/{exp_name}/last.ckpt; the explicit
#  paths below are a full path, so they can live in either tree)
python 1_training.py --config configs/base.yaml --resume_from checkpoints_stage1/base_v0.4.2/last.ckpt
python 1_training.py --config configs/base.yaml --transfer_from some.ckpt   # partial weight transfer

# Acoustic (frozen-code) fine-tuning: freeze everything that produces the RVQ
# codes and train only the synthesis (decode) path, so the codes the base
# checkpoint already produced stay bit-identical (see §4). `--exp_name` is
# mandatory: the base name would auto-resume the base run instead of
# transferring from it (§6.16). Add a fraction of the old corpus to the filelist
# if the old voices must not drift.
python 1_training.py --config configs/base.yaml --acoustic_only \
    --exp_name base_v0.7_spk2 --transfer_from checkpoints_stage1/base_v0.6a/last.ckpt
# ...then only the new speaker set needs codes extracted (no full re-encode):
python 2_preprocess.py --filelist filelists_2/25_stage2_spk2.txt \
    --output_dir data/spk2 --only codes \
    --checkpoint checkpoints_stage1/base_v0.7_spk2/last.ckpt

# Proof that the codes did not move: graph-level (freeze -> 3 steps) and
# checkpoint-level (two stage-1 checkpoints, same audio, identical codes).
python scratch/check_frozen_codes.py
python scratch/check_frozen_codes.py \
    --checkpoint checkpoints_stage1/base_v0.6a/last.ckpt \
    --compare checkpoints_stage1/base_v0.7_spk2/last.ckpt --max_items 4

# Splice the pitch codec path of one stage-1 run into another. The merged keys
# are exactly PITCH_PATH_PREFIXES in modeling/generator.py (pitch_downsample /
# pitch_codec / pitch_upsample / pitch_out_proj / pitch_uv_proj — the weights
# --pitch_only trains); everything else, including the metadata, comes from
# --base_checkpoint. Optimizer state is dropped, so continue training from the
# result with --transfer_from (--keep_optimizer_state keeps the base's instead;
# --include_pitch_disc also takes net_dp.* from the pitch checkpoint).
python merge_pitch_codec.py \
    --pitch_checkpoint pretrain/stage1_pitch_last.ckpt \
    --base_checkpoint pretrain/5090_stage1_last.ckpt \
    --output pretrain/stage1_merged_last.ckpt

# Dataset duration / duplicate / train-val-overlap report
# (auto-detects stage-1, stage-2 and raw-audio filelists; --json for scripting)
python dataset_duration.py data/base2/train_stage2.txt data/base2/val_stage2.txt \
    --per-speaker --hist

# Per-word alignment audit: frames per phone from the .cond word timings.
# `--source-filelist` gives real phones; without it the denominator is BPE
# tokens (merges phones, so it over-flags by ~10x).  Writes a blocklist for
# train.alignment_blocklist; the shipped rule targets the utterance-initial
# word (< 1 frame/phone, >= 3 phones -- impossible; Paimon/Traveler! cases).
python scratch/audit_word_alignment.py \
    --filelist data/genshin_plus_extras/train_stage2.txt \
               data/genshin_plus_extras/val_stage2.txt \
    --source-filelist filelists_2/genshin_full_eng_text.txt \
        filelists_2/mlp_linux.txt filelists_2/vctk_linux.txt \
        filelists_2/expresso_read_linux.txt \
    --first-word-only --min-word-phones 3 \
    --blocklist data/genshin_plus_extras/degenerate_word_alignments.txt

# Speaker map bootstrap
python speaker_map.py --filelist filelists_2/25_stage2_base1.txt \
    --stage1-filelist filelists_1/base_linux.txt --out speakers.json

# Stage-2 preprocessing / training
python 2_preprocess.py --filelist filelists_2/25_stage2_base1.txt \
    --output_dir data/base2 --checkpoint checkpoints_stage1/base_v0.4/last.ckpt \
    --config configs/base.yaml --speaker_map speakers.json
python 2_training.py --config configs/transformer.yaml

# LoRA fine-tune (see §4 "LoRA fine-tuning"): ~2 % trainable, base frozen, so a
# small corpus stops memorising.  Fresh exp_name + --transfer_from (a plain
# checkpoint cannot be --resume_from'd into the adapters and vice versa is a
# hard error).  Set train.max_steps / finetune.cosine_anneal_end to the short
# budget you actually want; the flag only flips finetune.enabled.
python 2_training.py --config configs/transformer_mlp.yaml --finetune \
    --transfer_from checkpoints_stage2/transformer_mlp_v1/best-checkpoint.ckpt
# ...fold the adapters into an ordinary checkpoint for eval/REPL (verifies on a
# probe batch that a plain model reproduces the merged one before writing):
python scratch/merge_lora.py \
    --checkpoint checkpoints_stage2/transformer_mlp_v2_lora/last.ckpt \
    --config configs/transformer_mlp.yaml --out /tmp/merged.ckpt

# Speaker-layout health check (no audio): teacher-forced CE with the true sid vs
# a rolled/random sid (a live channel is +0.2-0.3 nats), plus the per-id vector
# norms / effective rank.  Run it on any spk_rank/spk_init change; the rank-64
# zero-init run measured +0.170 vs the full table's +0.289.
python scratch/eval_speaker_identity.py \
    --checkpoints checkpoints_stage2/transformer_hints_v2.4/last.ckpt \
                  checkpoints_stage2/transformer_hints_v2.5/last.ckpt

# Initialise a low-rank speaker layout from a full table's truncated SVD, so a
# warm start begins from the voices the old model already had instead of one
# shared zero vector (see §4 "Speaker-embedding structure"):
python scratch/init_lowrank_speakers.py \
    --base_checkpoint checkpoints_stage2/transformer_hints_v2.4/last.ckpt \
    --speaker_checkpoint checkpoints_stage2/transformer_hints_v2.4/last.ckpt \
    --rank 128 --out /tmp/opencode/spk_init_r128.ckpt

# Conditioning hints for stage 2: one <base>.cond per <base>.phone_ids.
# intensity/register come from the stage-1 tensors; `semantic` is still
# computable but no longer consumed (removed in V2.2), so it is not the default.
# --words adds the per-word pitch/timing fields + V2 anchors via the aligner
# (needs the transcripts; merges into the existing .cond) and drops clips whose
# phone_ids are stale.  Resumable: re-run the SAME command with --skip-existing.
python hints/build.py --filelist data/genshin_plus_extras/train_stage2.txt \
    --wave-dir data/genshin_full_stage1 \
    --source-filelist filelists_2/genshin_full_eng_text_linux.txt \
    --hints intensity,register --words --pitch-anchors 3 --device cuda:0

# Per-word BERT states (Hints V2.1): text only, needs the --words fields above,
# merges word_bert into each .cond.  Also resumable with --skip-existing.
python hints/build.py --filelist data/genshin_plus_extras/train_stage2.txt \
    --source-filelist filelists_2/genshin_full_eng_text_linux.txt \
    --word-bert --device cuda:0

# Fit the relative register: one semitone offset per speaker plus residual
# edges.  Pass the *training* split (dataset_codes subtracts these means at load
# time).  A sharded/resumed build must not refit edges from a subset -- use
# --fit-edges-only once the corpus is complete.
python hints/build.py --filelist data/genshin_plus_extras/train_stage2.txt \
    --hints intensity,register \
    --hints-json data/genshin_plus_extras/hints_rel.json \
    --fit-edges-only --relative-register

# CPU smoke test for the whole hint stack (levels, word math, API == builder,
# dataset bucketing/dropout, per-word gather, model side channels)
python test_hints.py

# Turn the hints on: fresh exp_name (new parameters) + warm start, then watch
# val_hint_gap / val_loss_nohint (see §4).  For an inference UI,
# features.FeatureExtractor.extract_hints is the one-stop audio+text entry point.
python 2_training.py --config configs/transformer.yaml \
    --transfer_from checkpoints_stage2/transformer_v0.9/last.ckpt


# Stage 2, one tensor stage at a time (see §3): re-phonemize only
python 2_preprocess.py --filelist filelists_2/25_stage2_base1.txt \
    --output_dir data/base2 --only phones          # reuses both code tensors
python 2_preprocess.py --filelist filelists_2/25_stage2_base1.txt \
    --output_dir data/base2 --only phones --phones_from transcript   # no audio/ASR
# ...or re-encode only (new stage-1 checkpoint; no ASR/aligner weights)
python 2_preprocess.py --filelist filelists_2/25_stage2_base1.txt \
    --output_dir data/base2 --only codes \
    --checkpoint checkpoints_stage1/base_v0.5/last.ckpt

# Rewrite the stage-2 filelists only (no re-extraction), now also dropping
# silent/near-silent clips and clips that are <5% non-silent frames. The
# silence check is the default (-50 dBFS on the loudest 20 ms frame);
# `--min_rms_db none` disables it, `--min_rms_db -35` is stricter.
python 2_preprocess.py --filelist filelists_2/25_stage2_base1.txt \
    --output_dir data/base2 --checkpoint checkpoints_stage1/base_v0.4/last.ckpt \
    --config configs/base.yaml --speaker_map speakers.json \
    --skip_existing --min_speech_frac 0.05

# Stage-1 codec round-trip on your own audio (spec/f0 -> codes -> audio)
python scratch/test_stage1_codes.py test.wav \
    --checkpoint checkpoints_stage1/base_v0.4.6/last.ckpt --sid 0
# ...add --roundtrip for code -> audio -> code match fractions and
# --save_tensors to dump spec/pitch codes + both f0 contours.
# --codebook_levels writes one wav per progressive spec-codebook level
# (<name>_spec_k<K>.wav decodes with only the first K of 8 books; 'all' or
# '1,2,4'; pitch codes always stay complete) plus a per-level mel L1.

# End-of-clip transient ("blip" at the end of a generated sample, see §4): the
# stage-1 decoder zero-pads its right edge; `tail=0` is the pre-fix path, the
# default appends `DECODE_TAIL_FRAMES` copies of the last code frame before
# decoding and trims them.  Numbers are averaged over decoder noise draws, as
# unvoiced frames use random excitation.
python scratch/check_decode_tail.py \
    --stage1_checkpoint checkpoints_stage1/base_v0.7/last.ckpt \
    --stage2_checkpoint checkpoints_stage2/<exp>/last.ckpt

# Per-channel hint liveness + level sweeps on a stage-2 checkpoint (read-only,
# no Trainer): CE[channel dropped] - CE[all hints] per channel, plus `all`
# (trained null state) and `omit` (no vectors -- the pre-Phase-0 path), and a
# CE sweep over one channel's whole level table.  This is the "is the table a
# knob or decoration?" measurement; CE is the *diagnostic*, the audio sweep is
# the KPI.
python scratch/hint_channel_probe.py --checkpoint checkpoints_stage2/<exp>/last.ckpt
# Is the covariate even in the code space?  Ridge on code histograms with
# GroupKFold by speaker vs a speaker-mean control.  R2(codes) >> R2(speaker)
# means a dead channel is a wiring problem, not missing information.
python scratch/hint_codespace_probe.py --n 4000
# Semantic-only probe on OOD text (null vs own vector vs another sentence's):
# code agreement per prefix window, plus decoded duration/f0/energy when audio
# is on.  The safe default is --no_audio (codes only, seconds per draw).
# Historical (the sentence CLS was removed in V2.2; the script refuses to run
# on a current model rather than reporting a fake zero).
python scratch/hint_semantic_probe.py \
    --checkpoint checkpoints_stage2/hints_v1_p4_final_mono1/last.ckpt --no_audio

# Stage-2 step-time benchmark: parts + totals, no Trainer, real code tensors
# (see §4 "Stage-2 step cost"). Add --ns_steps 5 --muon_all for the pre-v0.6
# layout/values, --compile for torch.compile, --batch_size 32 to sweep.
# --bucket (default) / --no_bucket compares the v2.3 length-bucketed batch order
# against the historical uniform shuffle: same items, so the difference is the
# padding (measured 358 -> 146 ms/step at B=16).
python scratch/bench_stage2_step.py
python scratch/bench_stage2_step.py --no_bucket
python scratch/bench_stage2_step.py --diagnostics_per_step   # no metric gating

# CPU smoke test for guided attention (term additive, entropy falls, capture
# scoped, config guards) -- safe next to a GPU job
python test_alignment.py
# Does the decoder actually align frames to phones?  Per-layer attention
# entropy / log N, |pos - oracle| and tail pacing error against the .cond
# schedule.  1.0 entropy = uniform attention = no alignment (what every
# pre-align run measures).  Use it instead of WER to judge an align arm.
python scratch/check_alignment.py \
    --checkpoint checkpoints_stage2/transformer_align_v1/last.ckpt \
    --config configs/transformer_align.yaml

# CPU smoke test for bucketed batching + decoder input-token dropout (sampler
# coverage/epochs/__len__, the length cache, and the dropout semantics: eval
# no-op, start column never masked). Safe next to a GPU job.
python test_bucketing.py

# What is actually inside a stage-2 checkpoint? A run written before §6.19 also
# carries the frozen stage-1 Generator (497 net_g.* keys -> 822 total); current
# code writes 325 net.* keys and `load_state_dict` absorbs the legacy ones, so
# resuming either of them works.
python -c "import torch; sd = torch.load('checkpoints_stage2/<exp>/last.ckpt', map_location='cpu', weights_only=True, mmap=True)['state_dict']; print(len(sd), 'keys,', sum(k.startswith('net_g.') for k in sd), 'net_g.*')"

# fdisk-style REPL for stage-2 inference (scratch/stage2_repl.py): press a key
# per command, type a sentence, sample codes for a speaker id and decode them
# with the frozen stage-1 Generator.  Also compares a free-running sample
# against a val item's ground truth (`v`), writes wavs (`w`), plays them live
# through pydub (`b`, or `--play` to play every clip as it is decoded; needs
# simpleaudio or the ffplay binary) and switches to another stage-2 checkpoint at
# runtime (`s`, prompt; `?` lists the runs under checkpoints_stage2/).
# `n` (fill / infill) is the fill-in-the-middle test: it drops a span out of the
# last sample -- the last `g`/`v` result -- and re-generates it through
# CodeTransformer.infill from the kept prefix + suffix, printing an ASCII `#`/`.`
# map of where in the clip the span sat and the code match against the span it
# replaced.  The generation is not modified (the filled clip is a separate
# result), so `n` can be repeated on the same sample without compounding the
# damage; `a`/`b`/`c`/`w`/`x` act on the filled clip, `g`/`v`/`s` drop it.
# Span length/position default to the training draw
# (transformer.fim_min_frames / fim_mid_frac), `n 14:24` pins start:frames.  Only a FIM
# checkpoint supports it (currently checkpoints_stage2/transformer_fim.ckpt);
# on a pre-FIM run the SUF/MID classes are untrained, so `n` refuses with a note.
# The eos_token/fim/region_cond layout is read back from the checkpoint on every
# load, so a config newer than its checkpoint (or several runs with different
# layouts in one session) still loads the right thing.
#
# Hint controls (hint-enabled checkpoints; `p` shows the state): `e` intensity
# level, `r` register level, `j` word-pitch shift (semitones, 2 st/bucket),
# `u` word-slot shift (log2 duration), `d` word-semantics source
# (`cond|text|null` or a literal sentence / `swap:<sentence>` = inject *its*
# per-word BERT states).
# `cond` uses the loaded val item's own `.cond`; arbitrary text has none, so it
# falls back to the trained null state.  `text` embeds the current sentence's
# words with the corpus's BERT encoder, repeated over each word's phones; a
# literal sentence swaps word i of the current text for word i of that sentence
# (words it does not cover go through `word_null`).  One-shot equivalents:
# `--hint_intensity/--hint_register/--hint_pitch/--hint_slot/--hint_word/
# --hint_word_text`, plus `--seed` for paired A/B draws.  The hint/monotone/FiLM
# and word-BERT layouts are also re-derived from the checkpoint, so a v1.1
# (monotone) or pre-V2.1 (no word projection) run loads correctly against the
# shipped config.
python scratch/stage2_repl.py
python scratch/stage2_repl.py --checkpoint checkpoints_stage2/hints_v1_p4_final_mono1/last.ckpt
python scratch/stage2_repl.py --checkpoint checkpoints_stage2/transformer_v0.5a/last.ckpt --no_audio
python scratch/stage2_repl.py --list_checkpoints            # just list the runs
python scratch/stage2_repl.py --text "Hello there, traveller." --sid 12 \
    --frames 200 --out scratch/repl_out/hello.wav      # one-shot
python scratch/stage2_repl.py --text "Hello there, traveller." --sid 12 \
    --no_audio --hints null --hint_word text --seed 7   # word-semantics OOD

# Ad-hoc smoke tests (many modules have an `if __name__ == "__main__"` block)
python modeling/transformer.py    # constructs a CodeTransformer, runs fwd + generate
python modeling/generator.py      # constructs a Generator, runs infer

# Is the stage-2 text conditioning actually alive? (CPU by default, so it can
# run next to a training job; --device cuda for speed)
python test_stage2_conditioning.py \
    --checkpoint checkpoints_stage2/transformer_v0.4.1/last.ckpt --batches 4

# Compare stage-2 checkpoints on the SAME val batches: teacher-forced val_loss /
# accuracy (per codebook), the FIM probe's middle CE and control-arm deltas, and
# free-running code match on a few sampled items.  Seconds on GPU; use it to
# decide between best-checkpoint.ckpt and last.ckpt before spending hours on an
# inference pass (see §4 "Learning-rate schedule").
python scratch/eval_stage2_checkpoints.py \
    --checkpoints checkpoints_stage2/<exp>/best-checkpoint.ckpt \
                  checkpoints_stage2/<exp>/last.ckpt

# End-to-end intelligibility: sample codes from one or more stage-2 checkpoints,
# decode them with the frozen stage-1 Generator and score the result with
# Qwen3-ASR against the source transcripts (WER, with S/D/I counts).  The
# machinery is stage2_wer.py, shared with the training-time `wer/*` probe, so an
# offline number and a logged one are the same computation.  `generated` is
# plain AR sampling, `reference` decodes the ground-truth codes through the same
# vocoder (the floor), and `fim` regenerates the middle third of each item's
# ground-truth codes with `infill` and splices it back (seam/continuity arm).
# `--ignore_eos` removes the model's duration errors; `--save_dir` keeps wavs.
# `--fim_best_of N` ranks candidates by `infill_seam_score` (needs a
# fim_lookahead model).  `rope`/`fim_lookahead` are read from each checkpoint,
# so a mixed list works with one config.  Noisy: 24 utterances (~440 words) is
# a ~+/-3 pp 95 % interval, so use --num_items 50+ before acting on <1 pp.
python scratch/eval_stage2_wer.py \
    --checkpoints checkpoints_stage2/<exp>/best-checkpoint.ckpt \
                  checkpoints_stage2/<exp>/last.ckpt \
    --num_items 24 --generator_checkpoint checkpoints_stage1/base_v0.7/last.ckpt
# ...with the hint channels supplied from each item's .cond instead of running
# in the trained null state.  Run both ways: the hint arm should improve WER
# (measured -1.2 to -3.0 pp on transformer_v0.9); an identical result means the
# dataset did not actually carry the hints.  Needs transformer.hints: true + a
# checkpoint that has the hint tables.
python scratch/eval_stage2_wer.py --hints \
    --checkpoints checkpoints_stage2/<exp>/last.ckpt \
    --num_items 24 --generator_checkpoint checkpoints_stage1/base_v0.7/last.ckpt \
    --ignore_eos

# Same metrics during training: every `wer_interval` epochs the run decodes
# `wer_items` val utterances and logs wer/{generated,fim,reference} (plus S/D/I)
# and prints a one-line summary.  Off by default (0); the ASR weights load on
# the first probe only.  `wer_hints: cond` uses each item's .cond, the default
# "null" is the trained no-oracle state.
#   configs/transformer.yaml:
#     wer_interval: 5
#     wer_items: 8
#     wer_fim: true

# FIM / span-regeneration smoke test (CPU; safe next to a GPU training job):
# apply_fim reorder + length buckets, mixed AR+FIM loss, sentinel masking in
# generate, infill, and infill's per-column tags matching the training path
python test_fim.py

# LoRA fine-tune smoke test (CPU): base keys preserved + exact identity at init,
# freezing, adapter gradients, merge == plain model (incl. rotary qkv), and all
# checkpoint/rank/alpha/target guards
python test_lora.py

# Phonemization smoke test: both stage-2 paths (transcript-only vs aligner),
# per-word word|tag|phones tables plus PASS/FAIL checks and a cross-path diff
python test_phonemize.py                     # default sentences + test.wav (ASR)
python test_phonemize.py --skip_audio        # transcript path only (no Qwen, CPU)
python test_phonemize.py --skip_text --audio test.wav \
    --transcript "Hey. you don't sound too excited."   # forced alignment
python test_phonemize.py --skip_audio --text "Use it." --expect YUW1S  # pin output
```

There is no test suite in this repo; validation is done by running the ad-hoc
`__main__` blocks in `modeling/*.py` and by training on a small filelist.
`scratch/test_stage1_codes.py` is the exception worth knowing about: it exercises the
exact encode (`2_preprocess.py`) / decode (stage-2 validation) path of a stage-1
checkpoint on arbitrary audio and prints mel/f0/voicing metrics plus per-codebook
usage. `test_stage2_conditioning.py` is its stage-2 counterpart: it reports the
encoder-memory scale/spread, the per-layer cross-attention entropy and the
teacher-forced loss with real vs shuffled vs random phonemes, and prints a
DEAD/WEAK/HEALTHY verdict on the text conditioning (see §4).
`test_phonemize.py` covers the text side instead: it runs both ``phone_ids``
paths (`phonemize_text` = ``--phones_from transcript`` and
`align` + `phonemize_items` = ``--phones_from aligner``), prints the per-word
word / Penn tag / phones table, checks the tensor invariants (non-empty, no
``[UNK]``, ids inside the vocab, ``decode(ids)`` round-trip) and diffs the two
paths on the same utterance, exiting non-zero on failure.
