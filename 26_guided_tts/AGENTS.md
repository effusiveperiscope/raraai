# 26_guided_tts — agents guide

A rewrite of 25_transformer stage 2 as **plan → renderer**: a word-rate *plan* (durations,
pitch contour, intensity, nonverbal tokens) is expanded to frame rate and
rendered by a **non-autoregressive** decoder over the stage-1 RVQ codes.
Stage 1 (codec + NSF vocoder) is reused unchanged from `../25_transformer`.

Read `../25_transformer/AGENTS.md` for the stage-1 codec, the `.cond` format,
`features.py` and the phonemizer. This file covers only what is new, plus the
measurements that motivated the rewrite.

---

## 1. Why this project exists

Four stage-2 arms were measured on `25_transformer` (120 val utterances, ASR
WER, floor = ground-truth codes through the same vocoder = 6.1 %):

| arm | what changed | WER | notes |
|---|---|---|---|
| `transformer_hints_v2.4` | – (baseline) | **15.75 %** | S117 D161 I25 |
| `transformer_word_progress_v1` | word-clock auxiliary loss, 136 k steps | 14.76 % | CI [−3.5, +1.3] ⇒ no effect |
| `transformer_duration_v1` | oracle phone-progress as a decoder *input* | +0.1 pp vs its paired control | channel never learned (`prog_dir` norm 0.27 vs `input_bias` 13.2) |
| `transformer_align_v2` | cross-attention supervised to the alignment | +2.3 pp | CI [−0.35, +5.1] ⇒ no effect |

Three findings drive this project:

1. **Guidance channels do not reach the model.** `hint_slot` +0.004 nats,
   `hint_int` −0.0005, `hint_reg` +0.003 when dropped. The cause is structural,
   not a weight: `memory_norm: temporal` standardises every memory dimension
   *over time*, which subtracts any constant added to all phones, so clip-level
   conditioning is erased before the decoder sees it.
2. **There is no alignment to pace with.** Cross-attention entropy / log N is
   **0.96–0.99 in all 12 layers** (1.0 = uniform), on every checkpoint, with a
   healthy memory (phone vectors pairwise cosine ≈ 0). The decoder sequences
   from an acoustic prior. Consequence: length is not a function of the text
   (halving the phoneme sequence leaves the generated length unchanged).
3. **The failure survives the obvious fixes.** ~1 word in 5 of the final 20 %
   of each sentence is dropped; forcing the exact code length makes WER
   *worse* (14.8 → 20.3 %), and it stays unchanged when the attention map is
   made to track the alignment exactly (`|pos − oracle| = 0.015`). Supervising a
   map changes what it looks like; it does not change what the decoder is
   driven by.

Conclusion: in an AR codec decoder, *time is a decision* that the code CE never
trains, and soft side channels are ignorable. Both have to become structure.

## 2. Goal

A strongly guidable voice-imitation TTS for voice acting / content creation:

- **coarse, human-settable prosody** that the model interprets into natural
  micro-prosody: per-word duration, register/pitch contour, intensity/emphasis;
- **phoneme input**, so OOV words and names can be corrected (the baseline
  mispronounces exactly those: Paimon→Python, Mora→Laura);
- **no skipped or stretched words**;
- **nonverbal phenomena** (sighs, laughs, breaths) under explicit control;
- **small**: consumer GPU, ideally CPU;
- trainable on ~100 h / one 16 GB card, and useful *without* guidance in
  low-resource settings.

Not voice conversion: prosody must be settable independently of any source
audio, so the control surface is symbolic/numeric, never extracted from a
reference's acoustics.

## 3. Architecture

```
plan (word rate)                           renderer (non-AR, one pass)
  segments: <sil> / <word>                  phones → phoneme encoder
  dur_frames[word]                   ──→    → expand at 100 Hz by phone duration
  dur_frames[phone] @100 Hz                 + per-frame plan features
  register + pitch anchors (st)             → frame decoder (L = Σ word + pause)
  word level (dB)                           → 8 parallel spec heads
  emphasis / <sigh> / <laugh>               → 2 depth-AR pitch heads
                                            → stage-1 Generator (reused) → audio
```

- **Length is computed, never decided**: `L = lead + Σ(word + pause)`, no EOS,
  no delay pattern. The plan partitions the code frame axis exactly; this is
  what removes the tail truncation by construction.
- **Every frame is built from its phone** (the expanded memory *is* the input),
  not from an attention map the model may ignore. Phone durations are stored at
  **100 Hz**, not 25 Hz: a 40–80 ms word can hold 3–5 phones, and one code frame
  each would either stretch the word or drop a phone. The renderer expands at
  100 Hz and pools the hidden state 4:1 to the code rate.
- **Global context, not just convolutions.** The dilated-conv frame stack has a
  receptive field of `1 + 4·(1+2+4+8+1+2) = 73` code frames (~2.9 s), and the
  phone convs see ~33 phones. Both are too local for a sentence-level plan.
  The renderer adds **1 phone-attention layer + 2 frame-attention layers**
  (non-causal, key-padding masks), which makes every frame see the whole plan.
  The v2 default is 28.7 M params.
- **The content path must be forced, not hoped for.** On the first conv-only
  baseline (v1, 24 epochs, WER 99 % at its best checkpoint) zeroing *all* phone
  input moved spec CE only **3.53 → 3.74 nats**, and zeroing the plan
  3.53 → 3.67. The model was a speaker-conditioned code prior: good f0/level
  (corr ~0.77) with no words. The fix is a **phone-identity auxiliary head**
  (predict the plan's dominant phone per code frame, weight 0.5), which makes
  the hidden retain content; `val_phone_acc` is the diagnostic to watch.
- **Codebook heads: measured, not assumed.** Within-frame dependence is weak in
  this codec: conditioning on all previous books saves ~0.4 bits per spec book
  (marginal 5.6 bits, 64 codes), falling pairwise as 0.38 → 0.13 bits from book
  0→1 to 6→7 (937 k frames). So the 8 spec books get **parallel heads**, with a
  `depth_ar_spec_books` knob (2 steps buys ~0.8 of the ~2.7 bits) as the
  insurance ablation. The **pitch** books are different: `MI(c0,c1) = 1.23` of
  ~6 bits, so they get depth-AR (one extra step).
- **The plan has three sources, one interface**:
  1. *authored* — sliders/markup/an editable per-word JSON;
  2. *derived from a reference recording* — align it, extract per-word duration,
     coarse f0 and energy → a plan (prosody transfer; keep it coarse, never pass
     the source's spectral detail or this becomes VC);
  3. *predicted* — variance adaptors inside the renderer infer the plan from
     text + speaker, and the user overrides the fields they care about. Same
     slots, predicted or set.
- Plan units: **absolute register** (`register_st`, semitones re 100 Hz) plus a
  **contour relative to it** (anchors, semitones re the clip's voiced median),
  word duration in code frames, level in dB re the clip's median word. A
  whole-line "raise it by 2 st" is the register field; it must not be
  re-normalised against the realised median or the guidance erases itself (the
  same failure as `memory_norm: temporal`).
- **Two intensity axes, kept apart** (measured on 1,200 Genshin clips):
  `word_db` is per-word level in dB re the clip median — the clean emphasis
  control, speaker- and clip-normalised. `cond.intensity` is the subjective
  1–9 DSP score; it is **not loudness** (corr 0.08 with peak-normalised level)
  and is strongly tied to pitch/voice type (corr 0.62 with `register_st`, 0.45
  within speaker; ~⅓ of its variance is between speakers, within-speaker std
  0.40). Keep it as a **clip-level style condition**, but expose it as a
  **slider** (user decision: it is cross-influenced with register/pitch yet it
  demonstrably does something they want). `Plan.intensity_rel` is the slider
  value: `(raw - shrunk speaker mean) / global std`, so 0 = this character's
  usual delivery, +1 = more intense than usual. Label it **"Delivery"**
  (or "Energy") in any UI, not "intensity" — the score is partly pitch, and
  the name should not promise loudness. Sweep its adherence separately after
  training; if it only moves f0 it duplicates register and should be demoted
  to a predicted style input.

## 4. Data contract (all read from the symlinked `data/`)

Per clip (`<base>.{phone_ids,spec_codes,pitch_codes,cond}`):

| tensor | shape | meaning |
|---|---|---|
| `phone_ids` | (N,) | g2pen phone ids, the text |
| `spec_codes` | (8, T) | RVQ spec codes @25 Hz |
| `pitch_codes` | (2, T) | RVQ pitch codes @25 Hz |
| `cond.phone_word_idx` | (N,) | phone → word |
| `cond.word_start_f`, `word_slot_f` | (W,) | word start / start-to-start, in code frames |
| `cond.pitch_anchors_st`, `pitch_anchors_pos`, `pitch_anchor_n` | (W,A),(W,A),(W,) | f0 contour per word, semitones re the utterance's voiced median, with positions in the word |
| `cond.pitch_word_st`, `pitch_word_voiced` | (W,) | word mean f0 / voicing |
| `cond.register_st`, `intensity` | (1,) | clip-level register (semitones re 100 Hz) and perceptual intensity 1–9 |
| `cond.word_bert` | (W,768) | per-word bert-base state |

The plan is **derived at load time** from these — no new preprocessing pass.
Word durations are the slot minus the trailing silence found by an energy VAD
over the stage-1 `.spec` (the features are peak-normalised per clip, so the
threshold is relative to the clip's 95th percentile; a code frame is silent when
≥ half of its four 100 Hz frames are below `p95 − 35 dB`). Per-phone durations
are an even split of the word at **100 Hz**; per-word pitch is the anchors
interpolated across the word, with the level supplied by `register_st`.

Five gotchas, all of which have already caused bugs elsewhere:

1. **A clip's code frames include lead/tail silence**, and `word_slot_f` is
   start-to-start with the last slot running to the clip end, so the edge
   silence lives *inside* the first/last word's slot. The plan splits it out
   with the VAD; without that, expanding the edge word's phones over its slot
   stretches them into the silence. Measured on 284 val clips: lead median 1
   frame, tail median 2, pauses 9.1 % of all frames; 13.3 % of words have a
   pause ≥ 2 frames.
2. **Stage directions are stripped** by the current corpus build
   (`features.strip_stage_directions`), so `*sigh*` is *not* in `phone_ids`.
   Nonverbals need a reserved token id written at phonemization time; this is a
   corpus decision, not a model one.
3. **Word timings are word-level**; phone splits within a word are even. Treat
   per-phone durations as a supervised but noisy target, and measure adherence
   at the word level.
4. **`word_slot_f` is start-to-start** (a word ends where the next starts), and
   adjacent words occasionally share a start frame; collapse equal starts into
   one run before deriving durations (3.8 % of words in the val sample).
5. **Zero-phone words exist** (114/400 Genshin val clips carry at least one,
   usually a punctuation token) and so do degenerate runs (2 frames for 3
   words). `plan.py` drops the former and renumbers; a run that cannot give one
   100 Hz frame per phone is rejected (`PlanError`) and the clip is skipped —
   5.5 % of the val sample. Do not "fix" those by stretching: they are broken
   alignments, not fast speech.

## 5. Reuse map

Symlinked (data and artefacts only — never copy, `data/` is 417 GB):

| link | target |
|---|---|
| `data`, `filelists_1`, `filelists_2`, `hints` | `../25_transformer/*` (all corpora, `.cond`, alignments) |
| `checkpoints_stage1`, `checkpoints_stage2` | stage-1 codec + the baselines to compare against |
| `speakers.json`, `speaker_map_genshin.json` | stage-2 → stage-1 speaker id mapping |

Imported by path (`shared.py` appends `../25_transformer` to `sys.path`):
`features`, `hints`, `stage2_wer`, `commons`, `utils`, `speaker_map`,
`horsephonemizer`, `modeling.generator`, `dataset_codes` (for reference only).

**Not reused:** `modeling/transformer.py`, `dataset_codes`' hint plumbing,
`2_training.py`. The AR stage 2 is the thing being replaced; the old runs stay
useful only as baselines and as an expressiveness reference.

**Reserved module names** — do not create files called `features.py`,
`utils.py`, `commons.py`, `stage2_wer.py`, `speaker_map.py`, `hints/` or a
`modeling/generator.py`: the local project root comes first on `sys.path`, so a
same-named file would shadow the shared one for every import here. New modules
are named for what they do (`plan.py`, `renderer.py`, `dataset_plan.py`, ...).

`shared.py` is the only place that knows about the old tree:

```python
from shared import DATA, CORPORA, STAGE1, BASELINE_WER, build_stage1
net_g, cfg = build_stage1()          # frozen 33.7 M codec + vocoder
```

## 6. Metrics

Judge on these, in this order — none of them is CE, which cannot see prosody
(a per-frame code CE is flat across pitch/intensity changes because they move
probability mass between equally plausible codes).

1. **Plan adherence** (primary). Realised vs requested: per-word duration error
   (%), frame-level f0 correlation with the requested contour, energy response
   to the intensity knob, and monotonicity across a level sweep. A guidance
   channel that does not move these is decoration, regardless of CE.
2. **Intelligibility** — `stage2_wer` (ASR WER), same 120-utterance set and
   audit as the baselines: floor **6.08 %**, current best **15.75 %**.
3. **Deletions**, by position (head/mid/tail) — the symptom this rewrite targets;
   the baseline loses 18–23 % of the words in the final 20 %.
4. **Nonverbals** — a listening rubric: present when requested, absent when not.
5. **Cost** — params, step time, and CPU real-time factor.

## 7. Status

- Project created; `shared.py` verified: resolves every artefact and loads the
  stage-1 Generator (33.7 M params, 8+2 books, 3 frames → 5760 samples at
  48 kHz).
- **`plan.py` implemented** (CPU only, no model): word/silence segments at
  25 Hz, phone durations at 100 Hz, 100 Hz pitch contour (`register + anchors`),
  per-word dB, exact partition invariant. `test_plan.py` guards the edge cases
  (equal starts, zero-phone words, edge silence, stale `.cond`).
- `scratch/validate_plan.py`, 1,000 Genshin val clips: partition exact on all
  946 accepted clips, 9.4 % of frames explicit silence, word-level plan pitch
  vs `.f0` **corr 0.977 / slope 1.007 / 67 cents median**, frame-level after
  offset 66 cents (the anchors are a coarse 1–3 points per word; the renderer is
  meant to add the micro-prosody). 5.4 % of clips are rejected: 3.6 % degenerate
  word runs and 1.7 % word/phone length mismatches. On MLP (noisier corpus)
  the word-level figures are 0.927 / 0.967 / 98 cents.
- **Head design, corrected by measurement** (see §3): 8 spec heads and 2
  depth-AR pitch heads, but the spec objective changes with v3. Pre-quantisation
  `z` is still rejected (needs ~18 GB of reprocessed latents; the frozen decoder
  only saw `zq`). `zq` itself is free from the stored codes, and the 64-way CE
  is **metric-blind**: on 3 clips the vocoder log-mel L1 is **3.81** for a random
  wrong code, **1.37** for the nearest other code (same CE loss!), **1.70** for
  nearest-other across all 8 books, and only **0.16–0.26** for 1–30 % Gaussian
  noise on `zq`. A linear probe from the v2 hidden to `zq` gets L1 0.31
  (R² 0.49) and decodes closer than the sampled codes (mel 1.96/2.33/1.80 vs
  2.59/2.74/1.86). v3 therefore uses a **continuous `zq` head** with L1 weight
  5; the 64-way CE is a 0.1 auxiliary. Pitch keeps its codes: round trip on
  `base_v0.7` is **0.22 cents median / 0.6 p90**.
- **Dataset implemented** (`dataset_plan.py`): word-aligned crops, 100 Hz
  phone index for the expansion, per-frame plan features, masked collator, and
  a compact plan cache (`plans/<corpus>/<clip>.npz`, ~8.6 KB/clip) built by
  `scratch/build_plan_cache.py` (287 clips/s). Plans are cached because the
  derivation needs the 0.5 MB stage-1 `.spec`; training must not read 75 GB of
  spectrograms per epoch. Use `--require-cache` after building so degenerate
  alignments are skipped rather than raising mid-epoch.
- **Renderer implemented** (`renderer.py`): phone conv encoder, 100 Hz weighted
  expansion pooled 4:1, dilated-conv frame decoder (non-causal), 8 parallel
  spec heads, 2 depth-AR pitch heads (parallel ablation flag), optional f0
  regression head, **global phone/frame attention**, and a **phone-identity
  auxiliary head**. **18.7 M** conv-only, **28.7 M** with attention + aux at
  512/4+6, **~38 M** at 576/5+7 + attention. A real 4-item batch
  (≤161 frames) is 0.25 s forward+backward conv-only on the 5060 Ti.
- **Training loop implemented** (`train_renderer.py`): masked code CE +
  optional f0 L1, bf16 autocast, warmup/cosine, grad clip, val CE/accuracy,
  `best.ckpt`/`last.ckpt`, resume. Smoke-tested for 4 steps with a 1.7 M
  throwaway model; checkpoints go to the gitignored `checkpoints/`.
- **Intensity slider wired**: `scratch/fit_intensity_stats.py` fitted on the
  combined train split (146,441 clips, 2,704 speakers; global mean 4.328,
  std 0.822) writes `intensity_stats.json` (gitignored, regenerate with
  `python scratch/fit_intensity_stats.py`). `Plan.intensity_rel` uses the
  shrunk speaker mean and the global std; the validator sees it centred at 0
  (p10 −0.59, p90 +0.68). The file is optional: without it the loader falls
  back to the global mean, and a fully authored plan can set the field itself.
- Environment: conda `raraai25` (same as `25_transformer`).

- **Plan cache built** for genshin+mlp train+val: **115,115 plans**, 6,713
  skipped (5.7 %: 4,864 degenerate runs, 1,762 length mismatches, 87 no word
  fields), 428 s. `plans/` is gitignored.
- **Eval path implemented** (`eval_renderer.py`): generated codes -> frozen
  stage-1 -> 48 kHz, ASR WER, plan-vs-generated f0, true-f0-vs-generated f0,
  per-word level, optional oracle decode (codec ceiling), and
  `--register-shift`/`--level-shift` for later adherence sweeps. Validated with
  the oracle: true f0 vs oracle decode **corr 0.996, 25 c median**, oracle WER
  10 % on a 6-item probe. The 400-step smoke model gives WER 108 % and f0 corr
  0.41 -- expected at that budget, and exactly the gap the first real run is
  meant to close.
- **v1 (conv-only) stopped at epoch 24** as a negative baseline: val spec CE
  3.49 nats, WER **99 %** on 12 items (oracle 9.3 %), f0 plan-corr 0.77.
  Checkpoints remain in `checkpoints/renderer_v1/`.
- **v2 finished (conv + attention + phone-aux)**: val spec CE **3.4912** vs
  v1's 3.4867, `val_phone_acc` **0.959**, WER **102.9 %** (oracle 9.3 %). The
  attention and the phone head did not make the content path load-bearing; the
  phone head solved its own task in a subspace the code head ignored.
- **v3 finished (continuous `zq` objective)**: same attention/phone-aux model
  plus a `zq` L1 head (weight 5, spec CE auxiliary 0.1), 20 epochs, 137,820
  steps, best at epoch 14 (`checkpoints/renderer_v3_zq/best.ckpt`, step
  103,365). `val_zq_l1` **0.292** (init ~0.69; the v2 linear probe ceiling was
  0.31), `train/zq_l1` 0.24, `val_spec_ce` 3.498, `val_phone_acc` 0.958.
  **WER 45.0 % vs v2's 99.5 %** on the same 120 val items (oracle 9.9 %),
  plan-f0 corr 0.813, true-f0 corr 0.848, word-level plan/generated corr
  0.829 / slope 0.981 / MAE 2.20 dB. So the continuous target -- not attention
  or the phone head -- is what makes the content path work. Remaining errors
  are substitution-heavy (S589 D277 I31), and f0 error after removing the
  clip-level offset is still ~122 cents median: micro-prosody is the next gap.
- **Detail gate (v3, zero training)**: the residual `r = zq_true - zq_pred` is
  extremely low-rank (top-8 PCs = 87 % of its variance, top-64 ~100 %; global
  AR(1) rho 0.19). Sampling `r` from that covariance at correct variance
  restores the 4-8 kHz band (0.64 -> 0.88 at K=128) with no >8 kHz hiss, **but
  WER goes 38.2 -> 95.5 %** (and mel L1 1.87 -> 2.50). So the residual is not
  free texture: those directions carry phonetic information, and the sampler
  must be *conditioned*. Corollary: for a stochastic decoder, log-mel L1 vs the
  single original is the wrong objective (it rewards the blur); judge by WER,
  band ratios and listening.
- **v4: conditional residual flow** (`ZQFlow` in `renderer.py`). The L1 `zq`
  head stays the conditional median; a small conv flow head models
  `p(zq - zq_pred | hidden, zq_pred)` with flow matching: training draws
  `t ~ U(0,1)`, `x_t = (1-t) eps + t r`, regresses `v = r - eps`; inference
  Euler-integrates noise -> residual in 8 steps and decodes
  `zq_pred + r_hat`. `zq_pred` is detached as the flow's condition, so the mean
  is still owned by L1. ~9 M extra params at width 384/3 layers; `--flow-aux
  --flow-weight 1.0 --flow-steps`, logged as `train|val/flow_mse`, audio/eval
  use the sampled path automatically. The 16-epoch run finished; its result is
  the next bullet.
- **v4/v5/v6/v7 flow arms finished -- the continuous sampler does not work
  (2026-11-28)**. v4 (mean + residual flow): `val_zq_l1` 0.2928, `flow_mse`
  0.74, WER **43.4 % at `--flow-steps 0`** (60 items) vs **76.6 % at 8 steps**
  (120) and 84.7 % at 16 steps (60). v5 (full CFM, no mean head) **108.7 %**;
  v7 (full-latent CFM + L1 anchor) **98.8 %**; v6 (residual flow, spec-CE 0.5)
  74.3 %. Oracle stays 9-10 %.
  Calibration: the sampled `zq` has **4.9x** the target std and L1 0.79 vs 0.287
  for the mean alone; steps 2/4/8 give the same 4.9x. Velocity projection
  `v.x/|x|^2` is **-0.22 at t=0** (Gaussian value -1) and +0.60 at t=1 (+1), so
  the field underfits the noise end and Euler leaves the training tube, where
  the field amplifies instead of transporting. More steps do not help.
- **Why: `zq` is a code-sum lattice, not a continuous latent.** The vocoder
  only ever saw `sum_b emb[c_b]`; there is no KL/prior making the off-lattice
  space smooth (unlike RVC/VITS, where a flow+KL gives the decoder a dense
  latent). CFM is fitting a mixture of deltas and decodes points 4.9x outside
  the decoder's support. Low-rank residual (top-8 = 87 %), rho 0.19, is mostly
  code-choice/quantisation structure, not smooth prosody. Same explanation for
  the zero-training gate (independent detail at correct variance: WER 38 -> 95).
  On-manifold tests (24 items): v3 greedy codes **54.7 %**, sampled codes 88.3 %
  (temperature 0.9 kills it), v6 spec-CE-0.5 sampled 79.5 %, nearest-code
  projection of the mean 66.7 % (and gain range jumps to 78 dB). So greedy code
  decoding is viable-ish, sampling codes or projecting a continuous mean is not.
- **TensorBoard spectrograms**: `spec/gen|oracle|orig/<index>_<name>` (log-mel
  dB, 10 ms frames) plus `spec/diff/<tag>` (gen - orig, +-25 dB), logged next
  to every `audio/...` clip in both training and `eval_renderer.py
  --audio-logdir`. `audio_utils.spec_figure`.
- **v9 (straight-through codebook sum) failed**: decoding `zq` as the argmax
  code sum with L1 gradients through the softmax does not optimise the hard
  objective. `val/zq_l1` drifted 0.409 -> 0.468 over epochs 0-2,
  `val/spec_acc` stayed at 0.098, `val/spec_ce` ~3.62. Killed at epoch 3.
- **v10 (mean-conditioned quantiser) -- best content so far**: continuous `zq`
  head (L1 5) plus a zero-init linear hint from `zq_pred.detach()` into the
  spec logits, CE weight 1.0. `val_zq_l1` 0.2896, `val_spec_ce` 3.464,
  `val_spec_acc` 0.124, phone 0.952. **Mean WER 34.3 %** (v3 45.0 %, oracle
  9.8 %) on 120 items; greedy-code decode 46.7 %. The mean gain is mostly the
  strong (1.0) code CE shaping the shared hidden, not the hint itself: per-book
  exact code accuracy is 0.124 for the learned head vs 0.046 for nearest-code
  of the mean, so the mean is not a code oracle and the head does real work.
  Code path spectrum: 4-8 kHz **1.01** vs 0.64 for the mean -- fuller, no HF
  excess, but 12 pp more WER. With matched greedy pitch: mean 35.0 %, codes
  46.7 %; **sampling codes at T=0.9 collapses to 81.4 %**, so only argmax codes
  are usable. Greedy pitch also improves f0 adherence (83 vs 127 cents
  offset-removed).
- **v11 (coarse-book head) -- best content and best code path**: v10 plus a
  dedicated books-0/1 residual head conditioned on `[hidden, zq_pred.detach()]`
  (zero-init final layer; books 2-7 untouched). `val_zq_l1` 0.2889,
  `val_spec_ce` 3.456, `val_spec_acc` 0.125. **Mean WER 33.4 %**, **greedy-code
  WER 41.3 %** (v10: 34.3 / 46.7). Per-book exact accuracy is basically
  unchanged (b0 0.226 vs 0.224, b1 0.117 vs 0.109), so the gain is fewer
  decoder-damaging joint errors, not better coarse identity; the per-book
  substitution curves also flatten (fixing any one book gains only 2-3 pp).
  Code spectrum keeps the consonant detail (4-8 kHz 1.02, 16-24 kHz 0.95);
  the mean stays dull (4-8 kHz 0.64, 8-16 kHz 0.84).
- **v12 (masked generative code head) -- first competitive generative arm**:
  a per-frame 2-layer transformer over the 10 code tokens (8 spec + 2 pitch),
  conditioned on `[hidden, zq_pred]`, trained with 50 % token masking and CE
  (weight 0.5). Inference (`--mask-steps`) masks the least-confident 50 % of the
  deterministic codes and refills them by confidence over 4 rounds.
  `val_mask_ce` 40.4 -> 3.03; **mean WER 32.0 %**, **masked-refine WER 36.6 %**
  at 4 steps/frac 0.5, **34.4 %** at 4 steps/frac 0.8 (greedy codes 41.3 %;
  oracle 9.8 %). On the matched 60-item subset: mean 24.5 %, refine 27.7 %,
  **full-mask argmax sampling 31.0 %** (at 8 steps; the `--mask-temperature`
  argument was dead, see the audit bullet). Spectrum is the
  most balanced of any arm: 4-8 kHz **0.90-0.97**, 8-16 kHz 0.92-0.97,
  16-24 kHz 0.99 (mean: 0.66 / 0.92 / 0.82). Per-book exact accuracy is
  unchanged (b0 0.225); the gain is joint consistency, not coarse identity.
  Training is slow (~4 h at width 384) because the head runs a transformer over
  B*T frame-token sequences. This is refinement + full-mask sampling; different
  samples are different takes **only after the 2026-11-28 audit fix** (the
  temperature argument was dead in v12).
- **v13 (variable masking)**: stopped at epoch 3 after the audit below; v14 is
  its replacement.
- **Audit fixes (2026-11-28, from `checks/`)**: (1) `--mask-temperature` was
  dead in `refine_codes`; every earlier "temperature" run was argmax (the
  identical f0 stats were the tell). It now samples codes and ranks confidence
  by the sampled probability, with a unit test that two seeds differ and temp 0
  is reproducible. (2) `frac=1.0` is now an explicit full mask (the audit's
  claim of a base-code leak was wrong: `conf <= max` already masks all, but the
  special case is clearer) and `--mask-schedule cosine` was added. (3)
  `zq_to_audio` now replicates `DECODE_TAIL_FRAMES` for both the spec latent
  and pitch, matching `Generator.infer_from_codes`; discrete refine output goes
  through `codes_to_audio`. (4) Mask training now runs only on valid frames
  (padding frames previously went through the transformer: 7.7 it/s, 2.5 GB
  retries) and samples an exact per-frame mask count k~U{1..10}; validation uses
  a fixed k=5 pattern so `val_mask_ce`/best.ckpt are comparable. (5) When
  `--mask-steps > 0`, the model is called with temperature 0 so pitch book 1 is
  conditioned on the greedy book-0 code that `refine_codes` actually uses.
  (6) The stage-1 vocoder is **stochastic**: repeated `codes_to_audio` on
  identical codes differs (max abs 0.19/0.62), so waveform equality is not a
  valid check; judge by WER, f0, band stats and listening.
- **v14 (audit-fixed masked arm)**: v12/v13 config with width 384, 16 epochs,
  per-frame mask counts and padding-filtered mask training (2.46 h, 1.6x faster
  than v12). `val_mask_ce` 2.766, `val_zq_l1` 0.2891. **Mean WER 31.7 %**,
  refine(4,0.8,linear,T0) **34.5 %**, refine cosine 35.4 %, full-mask
  (8,1.0,cosine) with true T=0.7 sampling **47.9 %**. Temperature sweep:
  full-mask argmax **34.1 %**, refine argmax 34.5 %, refine T=0.3 43.0 %,
  full-mask T=0.3 51.9 %. So with a working temperature the stochastic path
  costs real content at every usable T: the conditional code distribution given
  `[hidden, zq_pred]` is sharp, and sampling mostly injects wrong codes. The
  earlier 31 % was argmax. **Use the masked head as a deterministic joint
  refiner/generator (full-mask argmax, 34.1 %), not as a sampler**; diversity
  must come from perturbing the plan/conditioning, not token noise.
  Spectrum: refine 0.93/0.94/0.96, full 0.94/0.97/0.97 vs mean
  0.62/0.87/0.83.
- **v15 (RVQ residual-conditioned mask head)**: the mask head now sees the
  exact remaining latent, not just `[hidden, zq]`: it computes
  `z_partial = sum_{b unmasked} E_b[c_b]` from the frozen stage-1 codebooks and
  conditions on `[hidden, zq, rem]` with `rem = zq - z_partial`. This turns the
  `64^8` code-sum lookup into residual quantisation on the lattice and targets
  the coarse/vowel books directly. `mask_codebooks` is a non-persistent buffer
  installed from stage 1 at train/eval, so v12/v14 checkpoints still load.
  16 epochs; evals are mean, refine-argmax, full-mask-argmax, full-mask T=0.3,
  and the per-book diagnostic.
- **Bug fixed**: the training loop called `forward_loss(...)` without the
  codebooks, so `zq_l1` was only ever computed in validation (the first v3
  attempt trained without the objective). Smoke test asserts both
  `train/zq_l1` and `val/zq_l1` now exist.
- **Batch-padding decode bug fixed**: the collator pads codes to the batch max;
  the decoder must be called per item with `lengths[i]`, or short items get a
  tail of zero-code frames (an audible drone and extra length). Both the eval
  and TensorBoard loggers now use the per-item path.

- **Diagnosis 2026-11-28 — where the content loss actually lives**: the plan's
  word timing is exact (aligner start-to-start), so the renderer never *places*
  a word; it only decides what to put in each frame. But **inside** a word the
  frames are split *uniformly* over the tokenizer's phoneme chunks
  (`plan.py`: `phone_dur = _allocate(4*word_dur, ones)`), and those chunks are
  BPE merges, not phones ("retribution" = `REH2 | TR | AH0B | YUW1 | SHAH0N`,
  five equal slots for a 400 ms word). `phone_aux` (val 0.93) then supervises
  that uniform grid, so the model is trained to render phones at the wrong
  times.
  Measured on the v14 120-item set (word-level ASR alignment; `orig` = real
  audio, `oracle` = the clip's own codes, both transcribed with the same ASR):

  | plan slot | % words | orig WER | mean WER | refine WER |
  |---|---|---|---|---|
  | <40 ms | 3.2 | 18.2 | **87.9** | 81.8 |
  | 40–59 ms | 5.3 | 3.7 | **63.0** | 63.0 |
  | 60–79 ms | 2.4 | 4.0 | 36.0 | 48.0 |
  | 80–119 ms | 29.5 | 3.6 | 31.7 | 33.0 |
  | ≥120 ms | 59.6 | 3.8 | 26.6 | 29.2 |

  Words under 60 ms/token are 8.5 % of the data and carry 19 % of the mean's
  errors, at 63–88 % WER against a 4 % real-audio floor. It is **not word
  length**: 1–2-token words at 40–59 ms slots are 77 % WER with a 0 % floor,
  while ≥4-token words at ≥80 ms slots are 40 % with a 13 % floor. The mean's
  within-word *envelope* still tracks the oracle (r 0.86, lag 2 frames) and its
  level is right; what collapses is the spectral identity (log-mel shape cosine
  0.92 → 0.83 at short slots) — it renders a blurred token, not a displaced
  one. The masked head cannot repair this: it keeps 78–85 % of the mean's word
  errors, fixing 24 % of 1-syllable mean errors but 13 % of 3-syllable and 0 %
  of 4+, while the oracle fixes 87 % / 63 % / 33 %. So the user's read is
  right — the L1 mean is not a solid base for the refiner — but the cause is
  the **uniform token grid**, not L1's inability to decide timing: timing is
  not a decision the model makes at all.

- **v15 result (2026-11-28): a no-op, and why.** Per-epoch curves track v14
  (val_mask_ce 3.0997 vs 3.1173 at ep0; 2.7657 vs 2.7661 by ep13), and the
  conditioning ablation (`scratch/mask_condition_ablation.py`, fixed k=5 spec
  mask, 8 items, CPU) shows the head runs off the backbone, not the mean:

  | cond | v14 CE | v14 b0 acc | v15 CE | v15 b0 acc |
  |---|---|---|---|---|
  | normal `[h,zq]` | 3.039 | 0.268 | 3.061 | 0.258 |
  | `zq=0` | 3.145 | 0.224 | 3.080 | 0.256 |
  | `zq` from another clip | 3.199 | 0.211 | 3.093 | 0.236 |
  | `zq` frame-shuffled | 3.179 | 0.207 | 3.085 | 0.240 |
  | `h=0` | 4.347 | 0.026 | 4.124 | 0.041 |

  Uniform CE is 4.16 nats. A *wrong* clip's mean costs 0.03 nats in v15 (0.16
  in v14); zeroing it costs 0.02/0.11; zeroing `h` collapses the head. The
  residual `rem = zq - sum_{unmasked} E_b[c_b]` is a linear function of inputs
  the head already had (zq and the unmasked token embeddings), and the learned
  `rem` weight block is fully used (0.90x the zq block norm), so v15 is a
  reparameterisation, not new information. The real bottleneck is **`h`**: it
  is shaped by the L1 objective (zq weight 5.0 vs mask 0.5) into the
  conditional mean, and both the mean head and the mask head read from it.
  Any post-hoc head on `h` inherits the blur, which is why refinement keeps
  78-85 % of the mean's word errors.
- **v15 final numbers** (against v14 on the same 120 items): mean 32.31 vs
  31.71, refine 33.12 vs 34.47, full-mask argmax 33.42 vs 34.12, full T=0.3
  44.46 vs 51.93. Per-book exact accuracy b0 0.226 vs 0.225 (the target of the
  residual conditioning) — everything within the ~1 pp noise. Treat v15 as
  equivalent to v14; the masked arm is a deterministic joint decoder and its
  conditioning is not the limit.
- **Attention is not the missing aligner.** There is no frame->phone attention:
  each frame's phone is a hard `gather` from the uniform `phone_index`
  (`expanded_phones`). `phone_attn` is self-attention among *tokens* and
  `frame_attn` among *frames*. Measured normalised entropy on v14
  (`scratch/attention_entropy.py`, 4 items): phone self-attn **0.957**,
  frame self-attn **0.928** (1.0 = uniform) — both diffuse, so the frame stack
  is closer to a global average than to a local coordinator. Frame attention is
  easy and it did learn something, but there is no parameter that says "token k
  starts at frame t", so it cannot learn timing. Making timing learnable means
  replacing the gather with frames attending over the word's tokens (the
  concrete shape of the CTC/alignment arm), not adding attention capacity.
- **v16 result (2026-11-29): the timing change is a real content win.** 16
  epochs (2.5 h), v14 config with `--duration-mix --no-phone-aux`,
  `--no-mask-residual`. `val_zq_l1` 0.2836, `val_spec_acc` 0.1309,
  `val_mask_ce` 2.7394, `val_dur_mae` 0.076 (from 0.003 at init). WER on the
  same 120 items:

  | decode | v14 | v16 |
  |---|---|---|
  | mean | 31.71 | **23.48** |
  | refine (4, 0.8) | 34.47 | 25.24 |
  | full-mask argmax (8, cos) | 34.12 | 25.89 |
  | `--dur-jitter 0.5` | – | 26.89 |

  Paired per-item bootstrap v14→v16 mean: **+7.26 pp** [95 % CI +4.07, +10.53],
  52 items better / 17 worse / 51 equal. By plan token slot (mean WER):
  <40 ms 87.9→87.9 (unchanged; those words have fewer code frames than tokens),
  40–59 ms 63.0→**48.1**, 60–79 36.0→28.0, 80–119 31.7→**21.1**, ≥120
  26.6→21.7. By syllables: 27.1→19.2 / 36.6→28.8 / 44.3→33.9 / 46.9→40.6.
  **Attribution — corrected by the control.** `renderer_v16b_nophone`
  (identical config, no duration mix, no phone aux) gives mean **24.03 %**,
  full 24.74 %. Paired v14→v16b: **+7.70 pp** [95 % CI +4.30, +11.44], 56 items
  better / 20 worse. Paired v16→v16b: **+0.73 pp** [−3.15, +4.97], 22 better /
  20 worse — i.e. the duration head is **neutral for content**, and essentially
  the whole 7.7 pp win is **removing `phone_aux`**, not learning timing. The
  earlier `--dur-ablate` reading (26.19 %) was a train/eval mismatch artefact:
  the backbone had adapted to learned timing and forced back to uniform it is
  out of distribution. Mechanism: the aux head (weight 0.5, 1024-way CE on
  every frame) was trained to reproduce the plan's uniform token at each frame
  — the arbitrary assignment at boundaries and in <60 ms slots — so it shaped
  `h` around the grid instead of the acoustics. Removing it improves short
  slots without moving timing at all (40–59 ms 63.0 → 51.9). Keep the duration
  head for the *diversity* knob (`--dur-jitter` 26.89 % vs mean 23.48 %), not
  for content. The head behaves sensibly:
  vowel-bearing tokens get median 1.07× the plan's duration (mean 1.20),
  consonant-only 0.86×, and whitespace tokens are driven to ~0 so their frames
  go to real phones.
- **v18 (aux-head cut): neutral.** v16 minus `f0_aux`, `spec_coarse_head` and
  `zq_quant_cond` gives mean 24.89, refine 26.79, full 26.54, jitter 26.89.
  Paired v16->v18: mean +1.06 pp [-1.59, +3.96] (33 better / 33 worse); full
  -0.43 pp [-3.15, +2.20] (39/38). v16b->v18 is the same story (+0.62 mean,
  -0.18 full). Plan-f0 adherence is unchanged (median offset-removed 124.8 ->
  121.0 cents) even with the f0 head gone, because the metric runs on the
  decoded pitch codes. `val_zq_l1` 0.2828 is the best in the series, again
  showing L1 is not WER. Conclusion: the 7.7 pp from `phone_aux` was specific
  to that head (a 1024-way per-frame copy of the plan's uniform token), not a
  general "aux heads are harmful" effect. The remaining aux heads can be
  dropped for simplicity at no cost; v16 / v16b / v18 are statistically tied
  at ~24 % mean and ~25 % full-mask.
- **v18 (aux-head cut, original plan):** base = v16 (duration mix, no phone_aux)
  minus the three remaining auxiliary heads: `--no-f0-aux`,
  `--no-spec-coarse-head`, `--no-zq-quant-cond`. Motivation: deleting the
  `phone_aux` aux head was worth 7.7 pp, so the other heads are audited the
  same way. The combined cut is one arm; if it wins, the isolation runs are
  v18a (drop f0 only) and v18b (drop the two mean-conditioned spec heads only).
  Note the two spec heads were the v10/v11 wins (coarse head 33.4 vs 34.3 at
  the time), so a regression would mean the old baseline's gains no longer
  apply on top of the no-aux model, not that the heads were never useful.
  Evals: mean, refine, full-mask, `--dur-jitter 0.5`; watch plan-f0 adherence
  (the f0 head is gone, but the metric is computed from decoded pitch codes, so
  it is comparable).
- **v17 (mask-head temporal conv): a regression on WER despite a better CE.**
  `renderer_v17_maskconv` = v16 + `--mask-temporal`. `val_mask_ce` drops hard
  (2.7394 -> **2.4750**) but the decodes get worse: mean 24.39 (conv unused in
  the mean path), refine 26.99 (v16 25.24), full-mask argmax 27.95 (v16 25.89).
  Paired v16->v17: full **-3.19 pp** [-6.96, +0.44], refine **-2.72 pp**
  [-5.99, +0.19]. Full-mask T=0.3: v17 32.41 vs v16 33.02 (no gain).
  Interpretation: `val_mask_ce` uses the fixed k=5 pattern, where the conv can
  exploit the known books at neighbouring frames; under full masking that
  information is absent and the conv's cross-frame smoothing correlates errors
  across boundaries. **The validation CE is not a proxy for full-mask WER.**
  Zeroing the trained conv at eval is *not* a valid ablation (full 48.72 %,
  refine 36.43 %) — the rest of the head adapted to it, the same artefact as
  `--dur-ablate`. Only retrained A/Bs count. If locality is still wanted, the
  options are (a) train with whole-frame masks much more often so the head is
  in the full-mask regime, (b) put the conv in the backbone/duration head
  instead, (c) a local window in `frame_attn` (which is diffuse at H/log N
  0.928).
- **Temporal conv implemented (v17, off by default).** `MaskedCodeHead` with
  `temporal=True` holds per-channel taps `conv_w (3, d)` + bias, applied as a
  depthwise k=3 conv over the *frame* axis between the transformer layers via
  `(prev, next)` row indices. Zero-init = identity, unit-tested equal to the
  non-temporal path. Neighbour helpers `valid_frame_neighbors(frame_mask)`
  (training, valid-only flattening) and `dense_frame_neighbors(lengths, T)`
  (refine/eval) keep the conv inside one item. `--mask-temporal`,
  `mask_temporal` saved in args; `refine_codes(..., lengths=...)` builds the
  dense neighbours. v17 = v16 + `--mask-temporal`.
- **v16 mechanism.** The plan's word spans stay hard; inside each word a small
  head predicts a
  positive duration per token (`token_durations`), normalised within the word so
  `sum_n d = 4*word_dur` exactly. The head's logit is
  `log(plan phone_dur) + correction` with a zero-initialised correction, so at
  init the durations are the plan's integers and the whole model reproduces
  v14 *exactly* (verified: `zq_pred` relative difference 0.000 %). Durations
  become a soft monotone occupancy on the 100 Hz axis; the forward occupancy is
  the hard tiling with a straight-through soft term (tau 1 frame) carrying the
  gradient, so inference always renders one token per frame. `--duration-mix`,
  `--dur-tau`; `dur_jitter` adds Gaussian noise to the duration logits at
  inference for different takes; `dur_mae`/`val_dur_mae` log the deviation from
  the plan's split (it grows from ~0.003 to >0.008 in 80 steps, so the head does
  learn). Caveat: `phone_aux` is **disabled** in v16 because its target is the
  uniform `frame_phone` grid — keeping it would supervise the very assignment
  the duration head is moving, i.e. fight the mechanism. That is a confound for
  the A/B (v14 has it, v16 does not); if content regresses, the control is a
  v16b without `--duration-mix` and without `--phone-aux`.
- **The text path is 100 % load-bearing, and L1 cannot see it.** Zeroing the
  phone embedding on v14 (40 items, `--ablate-phones`) leaves `zq_l1` almost
  unchanged (0.3215 → 0.3446, token acc 0.1045 → 0.0854) but destroys
  intelligibility: **WER 22.48 % → 100.72 %**, deletions 36 → 571. So `zq` L1
  and spec CE are blind to phoneme identity (the L1 is dominated by timbre and
  prosody), and this is the same trap as the v3 detail gate: judge content by
  WER, never by L1. It also means the content gradient through the text path is
  strong, so a frames→tokens attention has real signal to learn from once the
  gather is removed — the reason to add CTC is monotonicity/identification, not
  a missing gradient.

Next: add per-token (micro) duration supervision so the plan is not uniform
inside a word; a phone-level forced alignment over the corpus (or a duration
predictor trained on it) is the missing input, and `phone_aux` must move to that
alignment. Until then the temporal conv smooths choices inside the wrong grid.

### Alignment inspector

`scratch/build_alignment_page.py` writes `samples/align/index.html`: for each of
the 120 eval items it draws the **word spans the plan allocates**, the **BPE
token** spans inside each word (space/punctuation coloured, tokens >400 ms in
red), and the 50 ms energy envelopes of **orig / oracle / gen** on one time
axis, with audio for all three (click a bar to seek).  Items are sorted by
frames in >400 ms tokens, so the degenerate cases are at the top.  Run with the
usual server: `python -m http.server 8010 --directory samples` -> `/align/`.

The timings come from `Qwen/Qwen3-ForcedAligner-0.6B` (forced on the transcript;
`hints/build.py --words`), recorded in `hints.json` as
`words.aligner`, with `word_slot_f = max(round(next_start - start), 1)` at
25 fps.  The `max(.., 1)` clamp is why several words can end up with a
one-frame slot when the aligner gives them the same start.

### Reference audit (abbreviated transcripts)

`eval_renderer.py` now applies `25_transformer`'s
`data/genshin_plus_extras/wer_references_clean.json` via
`apply_wer_reference_audit(mode="drop")` (as in 25), so untrusted references
(`prefix_truncated`, `suffix_truncated`, `mismatch`, `asr_short`, ...) are
removed from the WER set; `--no-ref-audit` restores the raw refs. Of the 120
eval items, 14 are flagged but only 2 are in the untrusted classes; dropping
them moves the corpus WER by ~0.5 pp (v16 22.99 vs 23.48, v16b 23.49 vs 24.03,
v18 24.41 vs 24.89). The `match_paraphrase` / `match_short` classes are kept by
the 25 policy; also excluding them would move another ~1.1 pp (v16 21.89). The
page builder applies the same rule: flagged items get a `ref <class>` badge and
are excluded from the run aggregates.

### The aligner's timestamps are on an 80 ms grid

`Qwen/Qwen3-ForcedAligner-0.6B` emits word starts on an **80 ms** grid, not at
the 40 ms code-frame rate: in 6,012 words from 600 val clips, **99.9 % of
`word_start_f` values are even** 25 fps frames, and re-running the aligner on
the original audio reproduces the shipped timings exactly (every duration is a
multiple of 0.08 s). Consequences:

* ~5.5 % of consecutive word pairs get the *same* timestamp; `word_slot_f =
  max(next_start - start, 1)` then clamps them to **1 frame (40 ms)**, and
  `plan.py` groups equal starts and squeezes the whole run. 4.4 % of slots are
  that sentinel `1`.
* two adjacent 40 ms words are below the aligner's resolution, so fast/expressive
  speech collides.
* Collisions rise with register: equal-start pairs per clip 0.46 (below 15 st) ->
  0.48 (15-20) -> 1.12 (20-25) -> **1.63 (25+)**; 41.5 % of clips have at least
  one. `corr(register, long-token share) = +0.29`, `crush = +0.29`, partial
  correlation controlling speech rate is unchanged (+0.27..+0.30), so it is not
  a rate confound.

Pitch-normalised re-alignment is **not** a fix: shifting -6 st before alignment
changes which words collide (Klee's zero-length last word recovered) but the
1.28 s word just moves to another token and the outlier ratio stays 8x; slowing
1.45x collapses the alignment entirely (one word absorbs the clip). The grid,
not the pitch per se, is the limit. Fixes must be data-side (redistribute
collision groups / cap duration per phone, or a finer aligner) or a model that
tolerates coarse boundaries (symbol expansion / intra-token progress).

### A CTC aligner fixes the timing distribution (whisperx's backend, no whisperx)

`torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H` + `torchaudio.functional.forced_align`
is exactly the stage whisperx uses for word alignment (wav2vec2 CTC, 20 ms
frames), and the weights are already in `~/.cache/torch`.  No new dependency:
`scratch/ctc_align_probe.py` (single clips) and `scratch/ctc_align_validate.py`
(random sample).  Measured:

* 18 most-degenerate eval clips: median `max_dur / median_dur` **7.4x -> 2.1x**;
  equal-start collisions 1-10 per clip -> **0**.  `Paimon_235204`'s 1.28 s
  "And" becomes 0.10 s; `Paimon_169101`'s 0.96 s "now," becomes 0.24 s.
* 60 random val clips: outlier 3.7x -> 2.6x; equal-start pairs 0.90 per clip
  (45 % of clips) -> **0**; word-count match with the existing `.cond` split
  90 % (the rest are +/-1-2 words, so a corpus pass needs a text-level mapping,
  e.g. difflib on the word strings, with interpolation for unmatched words).
* Runtime: wav2vec2-base on GPU, ~0.1 s/clip; the corpus pass is a few GPU-hours.

Caveat: the 960h model is LibriSpeech (read) English; check the acoustic
consistency (every word span should contain speech) on a sample before trusting
it everywhere.  The plan cache is keyed by `.cond` word fields, so a corpus fix
means rewriting `word_start_f`/`word_slot_f` (and restaleness of the pitch word
fields/anchors) and rebuilding the plans.

### v19: trained on the re-aligned corpus

Training-corpus pass (`realign_words.py --write --all --resume`): 89,016
sidecars in `data/genshin_full_stage2/` (4,455 val + ~84.5k train). Coverage is
corpus-dependent - 86.7 % on genshin val, 57.7 % on the whole train filelist,
because mlp/expresso/vctk transcripts tokenise differently (the `transfer_words`
difflib mapping covers the +/-1-2 word cases; it was added after this pass, so a
second `--resume` pass can raise it). Plan failures 6,474 (4.4 %; mostly the
pre-existing ones). `plans_ctc` has 139,961 entries across the four corpora,
but v19 restricts to **genshin_full + mlp** (`--corpora`, 110,248 items) to stay
comparable with v18's corpus; the val plans were copied from `plans_ctc_val`.

v19 config = v18 exactly (width 512, 4/6 layers, no phone/f0/coarse/quant aux
heads, duration mix, no mask residual, no mask temporal) with
`--cache-dir plans_ctc`. Evals: mean, refine, full-mask, `--dur-jitter 0.5`.

**Result: the timing fix is a large, real gain, but only when the plan is
CTC-timed.** 120 audited items, v18 and v19 scored on the same item set
(`scratch/paired_wer.py`, paired bootstrap over per-item error rates):

| run | plan cache | WER | S | D | I |
|---|---|---|---|---|---|
| v18 | `plans_ctc` | 19.44 % | 266 | 122 | 31 |
| v19 | `plans_ctc` | **11.28 %** | 158 | 61 | 24 |
| v18 | `plans_qwen` | 20.26 % | 198 | 134 | 25 |
| v19 | `plans_qwen` | 19.72 % | 232 | 185 | 20 |
| oracle | | ~7.2 % | | | |

Paired v19 - v18 on CTC plans: **-10.94 pp, 95 % CI [-14.96, -7.27]** (better
70, worse 11, tie 39). So training *on* the aligned distribution is what pays
(v18 got only -1.5 pp zero-shot); v19 with the old Qwen timings is no better
than v18. Decode variants on CTC plans: mean **11.28**, full-mask argmax 11.74,
mask refine 12.30, `--dur-jitter 0.5` 12.90 (diversity still costs ~1.6 pp).

The error signature moved from deletions to substitutions (122 -> 61 deletions),
which is what correct word starts should do. The 40-59 ms phone-slot bucket
loses its deletions completely (8.8 % -> 0.0 % del; 29.4 -> 17.6 % word error),
and every slot bucket roughly halves. Residual errors concentrate on long
polysyllabic words (>= 4 phones, 80+ ms slots: 22.5 % vs 7.3 % for short
words) and on high-register Paimon clips (16 items, 59.7 -> 32.1 %; other items
15.4 -> 9.2 %). With the codec floor at 7.2 %, only ~4 pp of excess remains.

**Coverage is now the limiting factor, not the model.** Splitting the same 120
items by whether a `word_timing.json` exists: 113 with a sidecar score **9.22 %**,
7 without score **28.89 %**. So a second `transfer_words` pass (the difflib
mapping was added after the corpus pass) is the next cheap win; the first
200-clip probe of sidecar-less clips recovered 22.5 % (25 exact, 17 transferred
of 45 aligned). At ~57 ms/clip a full `--only-missing` pass is <1 h.

**Where the remaining errors are** (same 120 items; `scratch/asr_saved_wavs.py`
gives orig/oracle controls, so the model's excess over the codec floor is
separable):

| split | n | orig | oracle | v19 | excess over oracle |
|---|---|---|---|---|---|
| register low | 40 | 3.1 % | 5.0 % | 9.1 % | +4.1 pp |
| register mid | 40 | 5.2 % | 6.3 % | 7.8 % | +1.5 pp |
| register high | 40 | 7.2 % | 10.7 % | 18.8 % | +8.1 pp |
| Paimon | 16 | 9.7 % | 13.8 % | 32.1 % | +18.3 pp |
| non-Paimon | 104 | 4.4 % | 6.3 % | 9.2 % | +2.9 pp |

The high-register bucket is 16/40 Paimon; per-word, capitalised (name-like)
words error at 30 % vs 6.7 % for lowercase, but a large share of that is whole
items failing, not isolated names. Short clips (<2 s) error at 21.6 % vs ~11 %
for longer ones.

**Second alignment pass (transfer + coverage).** After `transfer_words` was
added, `realign_words.py --write --all --only-missing` ran over the train
filelist again: +4,720 sidecars (93,736 in `genshin_full_stage2`, 89,281 train)
in ~15 min at ~3-6 ms/clip for already-done clips.  It did **not** raise the
genshin+mlp training set: `PlanDataset --corpora genshin_full mlp` reports
110,038 items vs 110,248 before, because most of the newly-covered clips are in
the other corpora and the finer timings push a few hundred clips into
"degenerate word run" (plan failures 6,474 -> 6,944).  Genshin val coverage is
unchanged at 86.7 %: the remaining unmatched clips are genuinely unalignable
(short/overlapping/OOV), not a tokenisation artefact.  The pass is still worth
having for the other corpora.

Also: `build_plan_cache.py` now deletes the cache entry when a plan no longer
builds.  A `PLAN_CACHE_VERSION` bump leaves old entries in place, and a stale
entry that no longer constructs makes `load_plan` raise inside a training
worker and kill the run (observed with v20: `word run 0: 2 frames for 1
words/10 phones`).  After a version bump, remove the corpus dirs and rebuild, or
let the new deletion path clean them.

### v20: retrained on the refitted plans -- guidance recovered, content unchanged

v20 = v19's config, trained from scratch on the `PLAN_CACHE_VERSION 2` plans
(refitted anchors, 110,038 items; `checkpoints/renderer_v20_anchor`).  Eval on
the same `plans_ctc_val` as `v19_anchor`:

| | WER | plan f0 corr | f0 |err| after offset | pitch offset |
|---|---|---|---|---|
| v19 (trained on stale anchors) | **10.12 %** | 0.779 | 167 c | -44 c |
| v20 (trained on refitted) | 11.46 % | **0.890** | **108 c** | **-4 c** |

Paired v20 - v19_anchor: **+0.46 pp, 95 % CI [-1.76, +2.45]** -- a wash on
content (corpus WER differs because a few long items dominate).  Decodes:
mean 11.46, refine 11.79, full 12.02, jitter 13.92.  By register (v19 -> v20
excess over the codec floor): low +4.1 -> +5.7 pp, mid +1.5 -> +2.2, high
**+8.1 -> +4.8**, Paimon WER 28.6 -> 26.0 %.  So the retrain bought the guidance
back (corr 0.78 -> 0.89, error 167 -> 108 cents, offset -44 -> -4 cents, the
best f0 numbers since v16) and improved the worst bucket, at no significant
content cost.  v20 is the model to build on; `v19_anchor` stays the best
content-only checkpoint.

**The pitch anchors had to be refitted to the new spans.** The `.cond`'s
`pitch_anchors_*` are fitted per word to the *old* (Qwen) span, so re-timing the
words without refitting them left the plan's pitch contour describing the wrong
audio: over 25 val clips the plan's contour matches the source at corr 0.80
(Qwen spans) vs **0.65** (CTC spans, stale anchors).  `scratch/recompute_anchors.py`
refits them from the 100 Hz `.f0` (verified to reproduce the stored anchors
exactly: median max-diff 0.0-0.18 st on 5 clips) and writes
`register_st`/`pitch_anchors_st`/`pos`/`n` into the sidecar; `plan.py` prefers
them when it applies sidecar timing (`PLAN_CACHE_VERSION` 2), so `.cond` stays
untouched.  Result on the same 120 items with the *same* v19 checkpoint
(zero-shot on the better plans):

| | WER | plan f0 corr (Paimon / others) |
|---|---|---|
| stale anchors | 11.28 % | 0.30 / 0.72 |
| refitted anchors | **10.12 %** | **0.70 / 0.78** |

Paired WER -1.59 pp, 95 % CI [-3.28, +0.06] (better 27, worse 16, tie 77); the
plan-vs-source contour goes 0.723 -> 0.947 on the 34-clip probe.  So the f0
regression below was a *plan* bug, not the model learning to ignore pitch --
Paimon's guidance adherence more than doubles.  Absolute f0 error is still
~167 cents after offset removal, so v20 (retrained on the refitted plans) has
room to improve there.

**f0 trade-off.** v19 follows the plan's pitch less well than v18 on the *same*
CTC plans: plan-vs-gen corr 0.786 -> 0.701, |error| after offset removal 121 ->
172 cents (v18 on Qwen plans: 0.813 / 124). Paimon is the extreme (corr 0.30,
gt 0.51) and non-Paimon is 0.72/0.82. Content improved 11 pp, so this is a
trade, not a free win: the likely cause is that CTC word spans are much shorter
than the Qwen slots, and the per-word pitch anchors (`pos` in [0,1], resampled
over the new span) were fitted to the *old* spans, so fast/high lines ask the
pitch heads to track a contour the anchors describe badly. Untested fix:
recompute `pitch_anchors_*` against the new spans in `hints/build.py`. Register
(level) adherence is unaffected (level corr 0.88 for Paimon).

### Full-val CTC re-alignment: -1.5 pp on 400 items

`realign_words.py --write --all` on `val_stage2.txt`: 4,455 / 5,137 clips got a
sidecar (86.7 % word-count match), 4,849 plans in `plans_ctc_val` (the other 394
kept Qwen timings; 288 clips fail plan construction regardless, as before).
Zero-shot v18, same 400 items, audited:

| | WER | S | D | I |
|---|---|---|---|---|
| Qwen timings (`plans_qwen`) | 18.88 % | 730 | 468 | 52 |
| CTC starts (`plans_ctc_val`) | **17.41 %** | 793 | **301** | 86 |
| oracle | 8.02 / 7.88 % | | | |

The gain is deletion-driven (468 -> 301), which is what better word starts
should do. The 120-item subset showed -2.9 pp; on 400 it is -1.5 pp, still
positive. Training-corpus re-alignment is running
(`logs/realign_train.log`, ~115k clips, ~5-6 h) and will be followed by
`plans_ctc` + v19.

### Corpus quirk: "Traveler" and speaker labels are in the text but not the audio

Two classes of transcript tokens have no corresponding speech, so the plan asks
for phones where the target codes are silence or different words:

* **"Traveler"** is Genshin's stand-in for the player name.  2,737 / 97,603
  genshin train clips (2.8 %) and 137 / 5,137 val clips contain it.  Re-running
  the ASR on 60 val clips whose reference contains it: the *original* recording
  contains "traveler" in only **55 %** of them; the rest say nothing
  ("Night, Traveler." -> "Night.") or a different phrase ("How are you feeling
  today, Traveler?" -> "How are you feeling today, honorary knight?").
* **Speaker labels** (`Paimon: ... Traveler: ...`) inside multi-speaker lines:
  397 genshin train clips (78 label-only, 319 with "Traveler" too).

These words also break the CTC alignment.  Genshin-train sidecar coverage by
class: plain **91.8 %**, Traveler-only 87.4 %, label-only 83.3 %,
**Traveler+label 28.8 %**.  Across the corpus they explain only ~7 % of the
missing sidecars, so they are a label-quality problem more than a coverage one.

Detection: frame energy does **not** identify an omitted word (its CTC span
usually sits on other speech: -1.6 dB re the clip median, 83 % of 20 ms
subframes above the silence gate).  The CTC per-word mean posterior does
separate *this* pair: words the ASR heard median **0.912**, words it did not
median **0.128**.  But as a general "transcript/audio mismatch" detector it is
too noisy: over 400 sampled genshin-train clips 3.0 % of words have p < 0.4, yet
in the 40 lowest-p cases only 20/40 were actually absent (function words like
THE/I/TO align loosely but are spoken).  So use it with the text filter, not
corpus-wide.

Scripts: `scratch/traveler_probe.py` (ASR probe + substitution histogram),
`scratch/align_confidence_probe.py` (per-word CTC confidence).

**Fixed at the source (2026-11-29)**, not by masking: the transcript listing was
repaired and the affected clips reprocessed (see `25_transformer/AGENTS.md`,
"Unspoken transcript tokens").  1,361 lines changed: 398 speaker labels removed,
1,011 `{NICKNAME}` names dropped where the recording leaves the slot silent
(48 lines had both).  For this corpus: 1,257 affected clips got new
`.phone_ids`, new `.cond` word fields (1,251 consistent, 6 have no word fields
and were already unusable), new CTC sidecars (947 written, 240 plan failures --
clips whose new spans are degenerate) and rebuilt plans (+183 genshin clips
usable).  `plans_ctc_val` is now 4,857 clips.  So there is no loss mask and no
"unspoken" sidecar key: the text simply matches the audio.

Also corrects an earlier note: genshin-train sidecar coverage is **91.5 %**; the
57.7 % figure pooled all four corpora (mlp/expresso/vctk transcripts tokenise
differently and are largely unaligned).

### Word-timing sidecars and explicit pauses

`scratch/realign_words.py --write` now writes `<base>.word_timing.json`
(`version`, `aligner`, `start_f`, `end_f` in 25 fps frames) next to the `.cond`
instead of editing it, deletes the stale plan-cache entry, and rebuilds the
plans into `--cache-out`.  `plan.py` reads the sidecar if present: starts always
replace `word_start_f`; **ends are opt-in** (`PLAN_USE_WORD_ENDS=1`) because the
current renderer was trained on start-to-start spans.  Measured zero-shot with
v18 on the audited 115-item set:

| plan | WER |
|---|---|
| Qwen starts | 24.41 % |
| CTC starts, start-to-start (pauses inside words) | **21.52-21.62 %** |
| CTC starts + explicit ends/pauses | 30.23 % |

So the starts are the win; explicit pauses are out of distribution until a
retrain (the model renders the new silence gaps badly).  Keep
`PLAN_USE_WORD_ENDS=0` for v19 and revisit pauses after the model has seen them.

v19, same 120 items and the same CTC starts: **11.28 % start-to-start** vs
**18.26 % with explicit ends** (deletions 61 -> 135).  The reason is not (only)
distribution shift -- the CTC *ends* are systematically too early for this
corpus.  With ends enabled, **33.3 %** of plan frames are marked silence
(start-to-start: 9.8 %), but the audio in those "gaps" is only **4.6 dB** below
the in-word level on median, and only 5 % of clips have gaps 20 dB down.  So the
gap is the tail of the word (CTC emits its last phone early; filler/breath also
sits there).  Marking it silence commands the renderer to delete real speech,
which is exactly the deletion increase.  Conclusion: `word_end_f` should not be
used as a silence boundary on this data; the VAD-derived `pause_after` (the 9.8 %
of true silence frames) is the correct explicit-silence channel, and it is
already in the plan.  A word span in this plan = "speech incl. its trailing
transition", not "phoneme emission".
`PlanDataset` now stores the filelist index on each item (so filtered caches
keep the original eval tags, e.g. `00123_Paimon_...` instead of `00000_...`).

### Pilot: CTC re-alignment improves WER zero-shot

`scratch/realign_words.py --write` re-aligned the 120 eval clips with wav2vec2
CTC (108/120 had a matching word count; the other 12 kept the Qwen timings),
rewrote `word_start_f`/`word_slot_f`, rebuilt the plans into `plans_ctc`, and
restored the `.cond` files.  Evaluated the **existing v18 checkpoint** (no
retraining) on the audited 115-item set:

| | Qwen plans | CTC plans |
|---|---|---|
| corpus WER | 24.41 % | **21.52 %** |
| Paimon (24 clips) | 66.7 % | **55.0 %** |
| others (91) | 17.1 % | 15.7 % |

Paired per item: +7.37 pp mean [CI -0.28, +19.99], 38 better / 33 worse (the
unweighted mean is noisy on short items; the corpus and Paimon numbers are the
signal).  Acoustic check on 99 clips: CTC has **0 % dead word spans and 1.1 %
spans with an internal >=80 ms silence gap**, vs Qwen 2.0 % / 13.9 %.

Caveats: only 108/120 clips were patched (word-count mismatch), the word-relative
pitch anchors were not recomputed, and the plan still treats a word's span as
start-to-start, so an inter-word pause stays inside the previous word (235204's
1.24 s word is now a real pause rather than misplaced speech).  The natural next
step is to store the CTC word *end* in `.cond` (e.g. `word_end_f`), have
`plan.py` emit an explicit pause for the gap, and retrain on the full corpus.

### High-register speakers and long-token drones (Paimon)

**Paimon is 24 of the 120 eval items (15 % of words) and 41 % of all word
errors**: 67.0 % WER vs 7.9 % for the real audio and 11.0 % for the oracle, on
the same ASR. Register (`.cond` `register_st`) is the strongest covariate:
Paimon median **26.1 st** (~450 Hz) vs 10.9 st for the rest, `corr(register,
per-item WER) = +0.60`, and the high-register tercile of non-Paimon items is
29.8 % vs 10-12 % for low/mid. But the failure is not the model inventing
content: it is the **plan** faithfully reproducing degenerate forced alignment.

Examples from `.cond` (`word_start_f` / `word_slot_f`):

* `Paimon_235204`: "And" owns **1240 ms** as the single token `ĠAH0NDĠ`, then
  "now" 160 ms, "there" 40 ms (`DHEH1RĠ`), ... The energy envelope of the decode
  in that span is a plateau, while the oracle and the real recording show 5-6
  syllable bursts — i.e. the renderer is holding one token across several words.
  That is the audible "long scream".
* `Paimon_169101`: "now," gets 960 ms split evenly over `N | , | Ġ` (240 ms
  each, most of it punctuation), and "the" gets 480 ms (`DHAH0Ġ`), while
  "right" gets 40 ms.
* `Paimon_347955`: "Sigewinne!" gets **1600 ms** over 7 tokens (230 ms each,
  including `!` and the trailing space); "What's our first mission?" gets
  40-80 ms per word.

So two defects compose: (1) the word timings are badly distributed (one word
stretched 10-40x, the tail crushed), and (2) `plan.py` gives **every BPE token
an equal share**, including space/punctuation tokens, and merged phoneme chunks
are one token (`AH0ND`, `RIH1LIY0`). A 1.24 s token is constant conditioning,
so the L1 mean can only hold a vowel.

Prevalence (800 val clips): 1.93 % of tokens are >400 ms, but 38 % of clips have
at least one and for the worst 10 % those tokens cover >=28 % of frames; 5.8 %
of clips have a >=3-token word squeezed into <=1 code frame. Candidate fixes,
data-side: rebalance word durations against phone counts when a word is
anomalous, drop space/punctuation tokens from the timing allocation, and expand
merged tokens to ARPAbet symbols for intra-token structure.

### Sample A/B page

`scratch/build_compare_page.py` scans `samples/*/manifest.jsonl`, aligns each
hypothesis to its reference with `stage2_wer.wer_per_item` (so the page's WER
matches the eval logs exactly), and writes an inlined-index
`samples/compare/index.html`: one card per item, one row per run with a
word-level diff, a single shared audio element, run checkboxes (defaults to the
`_mean`/`_full` decodes), filters (text, min WER, "only disagreements"), sort by
spread / worst WER / index, and keyboard control (space, <-/-> run, up/down
item, r replay, o original, k oracle). Rebuild after new evals:

    python scratch/build_compare_page.py            # v14+ runs, >=100 items
    python -m http.server 8010 --directory samples  # 8000 is SillyTavern here
    # http://localhost:8010/compare/ (SSH tunnel if remote)

`--all` includes the historical probes, `--match/--exclude` filter run dirs.

**Controls are scored too (2026-12-01).**  Every item shows the **original
recording** and the **oracle** (the clip's own codes through the same ASR) with
their own word diff and WER, an `oracle X.X%` badge in the item header, and a
`+X.X` next to each run in the list: the run's mean per-item WER minus the
oracle's on the *same items*, i.e. how much of its error is the model's rather
than the ASR's.  Inside a run's diff, an error the oracle also makes is
underlined dotted instead of solid red -- those words are ASR/codec, not the
model.  The data comes from `orig_manifest.jsonl` / `oracle_manifest.jsonl` in
any sample dir (`scratch/asr_saved_wavs.py`), keyed by tag, so one control dir
per item set is enough.

`eval_renderer.py` only writes `_oracle.wav` when `--oracle` is passed; for a
dir made without it, `scratch/make_oracle_wavs.py <dir>` synthesises the codec
floor from the stored codes (model-independent, no renderer needed), then
`asr_saved_wavs.py <dir> --kind oracle`.

Gotcha that cost an hour: filtering the oracle list with `if it['oracle']['wer']`
drops every *perfect* item (0.0 is falsy), which averaged only the items with
errors and reported the floor as 17.8 % when it was 10.2 %.

### Queued: temporal conv (requested 2026-11-29)

`frame_attn` is diffuse (H/log N 0.928), so it behaves like a global average and
does not sharpen 1-2-frame decisions. A depthwise `Conv1d(k=3, groups=d)` is the
cheap local complement (3*d params, RF +2 frames per layer).

Placement, in order of value:

1. **Mask head, across frames** (the audit's suggestion). The plumbing is the
   obstacle: training pre-filters to valid frames, so `mask_logits` never sees
   the `(B, T)` grid. Fix by making `mask_logits` take dense `(B, T, ...)` plus
   a `valid (B, T)` mask and flatten *inside* it (one path for train, refine and
   eval). Then: `cond (B,T,C) -> depthwise Conv1d over T (residual) ->
   flatten -> 10-token transformer`. Insert a conv before the transformer and,
   if unrolled, between layers so conv and within-frame mixing alternate.
2. **Duration head, across tokens** (v16-specific and cheaper): a masked 1D
   conv over the word's token axis before the duration MLP, so a stressed vowel
   can take frames from its neighbours instead of each token deciding alone.
3. Backbone frame path: least useful — `frame_blocks` already have dilated
   convs; the gap is locality in the *attention*, not in the conv stack.

Do not edit `renderer.py` while a training+eval chain is pending: the chained
evals load the current file. v17 = best v16 config + (1), launched after the
v16 numbers land.

Still open, before the first training run:

1. **Nonverbal tokens**: reserve ids in the existing g2pen vocabulary, or add a
   small parallel token stream? Needs a `--only phones` re-phonemization either
   way.
2. **Pitch plan strength**: a hard target the decoder must hit (concatenative
   feel) or a bias the decoder may deviate from. Add an auxiliary f0-space loss
   through the frozen pitch decoder so the code CE is not the only pitch signal.
3. **Renderer size**: start ~40 M; the point is that ~100 h trains it, not that
   it can absorb more.
4. **Corpus mix**: dense 100 Hz `.f0` and `.spec` exist for genshin (106 k) and
   mlp (28 k), but not for expresso/vctk, which carry only `.cond` word anchors.
   `.cond` itself covers genshin 102,815, mlp 19,088 of 33,765 train items,
   expresso 6,182 and vctk 23,568 — and **mlp's val split has no `.cond` at
   all** (0 of 1,777), so it cannot be used for plan training or validation
   until `hints/build.py --words` is re-run on it. Restrict the first run to
   the two corpora with performance audio, or backfill the alignments.

### v22: speaker-conditioning ablations (FiLM / speaker classifier) -- small, not decisive

Three 16-epoch retrains on the same v21 corpus/recipe (`plans_ctc`,
genshin_full+mlp, 110,228 train / 400 val), with the new flags in
`renderer.py`:

* `speaker_film` -- zero-init scale+shift from the speaker vector after the
  input and output frame norms (start = v21 exactly);
* `speaker_aux` -- 8,192-way speaker classification on the mean-pooled hidden,
  weight 0.1;
* both.

Speaker metrics use WavLM x-vectors: closed-set top-1 over 89 character
centroids built from the original recordings (chance ~1 %); `xvec` is the mean
cosine to the same clip's original.

| decode / run | WER | xvec | top-1 | flat |
|---|---:|---:|---:|---:|
| mean v21 | 10.22 | 0.794 | 14.2 | 0.266 |
| mean aux | 10.17 | 0.794 | 13.3 | 0.262 |
| mean film | 11.14 | 0.796 | 12.5 | 0.264 |
| mean both | **9.66** | 0.785 | **15.8** | 0.269 |
| refine v21 | 11.55 | 0.815 | 19.2 | 0.202 |
| refine aux | 12.88 | 0.809 | 23.3 | 0.217 |
| refine film | **11.29** | 0.812 | **25.0** | 0.211 |
| refine both | 11.24 | 0.807 | 20.8 | 0.209 |
| full v21 | 11.39 | 0.811 | 18.3 | 0.210 |
| full aux | 11.60 | 0.821 | 23.3 | 0.212 |
| full film | 11.75 | 0.810 | 23.3 | 0.204 |
| full both | **10.99** | 0.809 | 23.3 | 0.207 |

Paired WER is not significant anywhere: refine film −0.18 pp
[−2.17, +1.85], refine both −1.31 pp [−4.79, +1.85], full both −0.94 pp
[−4.13, +2.08], mean both −1.02 pp [−3.78, +1.72]. Top-1 gains are also
suggestive but not significant: refine film +5.8 pp [−0.8, +13.3] (13 better /
6 worse), full both +5.0 pp [−1.7, +11.7]. Plan f0 is unchanged (mean 0.864 →
0.865–0.878; refine 0.921; full 0.922–0.926).

Interpretation: the renderer speaker vector was indeed weak (zeroing it
changed x-vector by ~0.024 only; the stage-1 decoder's `sid` dominates), and a
stronger path / auxiliary head buys ~5 pp top-1 in the masked decodes without
moving WER or prosody. The ceiling is still the codec: oracle top-1 is 39.2 %
vs 92.5 % original, while v21 mean is 14.2 %. So renderer speaker work is
**not** the main lever; keep `v22_spk_film` as an optional refine candidate
until a listening test, do not replace v21 on these numbers. The best content
numbers are noise-level better and the top-1 CIs cross zero.

Artifacts: `checkpoints/renderer_v22_spk_{aux,film,both}`,
`samples/v22_spk_*_{mean,refine,full}`, `logs/{train,eval}_v22_*`,
`scratch/eval_speaker_metrics.py` (reports WER/xvec/top-1/rank/flatness for
any saved run). `build_compare_page.py` now defaults to mean+refine+full and
includes the v22 runs.

### Masked-head sampling: the temperature was dead; fixed, now usable for refine

The audit that fixed `--mask-temperature` still left it as a binary
sample/argmax switch: `refine_codes` computed `probs = logits.softmax(-1)` and
then sampled, never dividing by the temperature. Every positive value was the
same distribution. Fixed to `(logits / temperature).softmax(-1)`; a check on a
random mask head now changes ~10 % of tokens at T=0.05 and ~84 % at T=1.0
relative to argmax.

Sweep on v21 + `plans_ctc_val`, 120 items, corrected sampler:

| decode | run | WER |
|---|---|---:|
| full argmax | v21_full | 11.39 |
| full | T=0.02 / 0.05 / 0.1 / 0.2 / 0.3 / 0.5 | 11.60 / 11.55 / 12.01 / 11.39 / **10.63** / 13.39 |
| full T=0.1, seeds 0/1/2 | | 12.01 / 11.70 / 11.65 |
| full T=0.3, seeds 0/1/2 | | **10.63 / 12.37 / 12.83** |
| refine argmax | v21_refine | 11.55 |
| refine | T=0.05 / 0.1 / 0.2 / 0.3 | **10.63** / 10.94 / 11.91 / 11.96 |
| refine T=0.05, seeds 0/1/2 | | 10.63 / 11.39 / 11.34 |
| refine T=0.1, seeds 0/1/2 | | 10.94 / 11.85 / 11.34 |

So sampling is **take-dependent**, not a uniform WER win. Full-mask T=0.3's
10.63 was a lucky seed (mean 11.94 over three seeds, worse than argmax 11.39).
Refine T=0.05 is the only stable candidate: mean 11.12 over three seeds vs
11.55 argmax, with all seeds within 0.8 pp. It is real diversity — mel L1
between different seeds is **2.5 dB** vs **0.4 dB** for the same codes decoded
twice (vocoder noise floor) — at a small speaker cost: x-vec 0.809 vs 0.815,
top-1 ~17.5 % vs 19.2 % over the seeds. Plan f0 stays ~0.917–0.921 (argmax
0.921).

Recommendation: keep `--mask-temperature 0` as the default; offer **refine
T=0.05** as an optional "alternate take" mode, not as the content path.
Full-mask sampling is not worth it (seed variance dominates). Page:
`/mask_temp_compare/` (all runs checked by default), rebuilt with
`scratch/build_compare_page.py --out samples/mask_temp_compare --match
'v21_(mean|full|refine)|v21_full_T|v21_refine_T' --default-all`.



### Missing CTC sidecars still poison eval; re-align them before trusting numbers

`Paimon_English__308659` was a 100 % WER item in every run. It had **no**
`.word_timing.json`, so `plans_ctc_val` kept the old Qwen alignment: 26 words
with starts `[0,16,20,22,22,58,58,...]` (six words at the same frame) and a plan
with several 1-frame words and one 56-frame word. The source audio matches the
text (ASR: "…if Zhang Li wins…"), so the failure was alignment, not a bad
reference. Re-running `realign_words.py --write --all` on the 390 val plans
without a sidecar wrote **236** new sidecars; 154 remain genuinely unalignable.
After rebuilding `plans_ctc_val`:

| v21 decode | old cache | repaired cache |
|---|---:|---:|
| mean | 10.22 | **9.25** |
| refine | 11.55 | **9.61** |
| full | 11.39 | **9.20** |
| oracle | 7.61 | **7.41** |

So ~1 pp of the 120-item WER was missing alignment, concentrated in a few long
items; the Paimon clip alone went 100 → 22.2 % (matching its oracle floor).
Always run `realign_words.py --only-missing` on the eval split before comparing
runs, and check that the plan's word starts are not collapsed.

### Why the mask head cannot smooth pitch discontinuities

The mask head is **per-frame**: a transformer over the 10 code tokens of one
frame, with frames independent. Its conditioning is `[h, zq_pred]`, and `h`
already contains the plan's pitch step. Refining tokens can make a frame's 10
codes jointly consistent; it has no temporal receptive field with which to
smooth a contour across frames. v17's temporal conv improved `val_mask_ce` and
made full-mask WER worse, and zero-shot disabling it also failed, so this is not
just a capacity issue.

Measured on Fischl `01814_...383429`: the plan jumps +7.4 st at the "fated"
word boundary and marks the unvoiced /t/ closure voiced. Decoding the same
`zq_pred` with **oracle pitch codes** gives a smooth 25.6 → 19.6 st contour;
with generated pitch codes it wobbles 24.8 → 24.3 → 24.6 → 21.7 → 21.5 → 19.5,
i.e. the error is in the predicted pitch tokens, not something the mask head can
remove. The fixes are plan-side: continuity across word boundaries, frame-level
voicing, and (for the chopped /t/) symbol-expanded timing.

### v24: temporal mask head -- better CE, no WER win

`MaskedCodeHead` now has an optional `--mask-temporal-attn`: a learned
attention pool over the 10 token embeddings of each frame (LayerNorm + learned
query/key/value, not a raw mean), then a 2-layer transformer over the frame
axis with frame positional encoding, added back to every token through a
zero-initialised projection. Trained 16 epochs on the same `plans_ctc` and
decoded on the repaired `plans_ctc_val`.

| decode | v21 | v24 temporal |
|---|---:|---:|
| mean | 9.25 | **8.48** |
| refine | **9.61** | 11.39 |
| full | **9.20** | 10.12 |

Paired: mean −0.39 pp [−2.19, +1.87]; refine **+2.69 pp [+0.65, +4.90]**;
full +0.59 pp [−2.27, +3.06]. `val_mask_ce` improved to 2.44 (v21 ~2.67), the
same CE/WER inversion as v17. Plan f0 correlation is slightly better (mean
0.865→0.872, refine 0.921→0.929, full 0.927→0.931), but the Fischl boundary
still jumps: refine goes 24.4→21.2 st at the token boundary and later
17.9→18.7, so the temporal context did not remove the plan-driven discontinuity.

Conclusion: global temporal context in a per-frame-parallel mask head is not
the lever. The mean gain is not attributable to the mask head (the mean path
does not use it) and is inside the paired CI; the masked decodes are clearly
worse. The next temporal test, if pursued, must change the **decode** to
blockwise/coarse-to-fine so filled frames can condition their neighbours, not
just add context to a still-parallel refill.

### TensorBoard audio for post-v21 runs

v22/v24 training used `--audio-every 0` to keep the ablation chain fast, so
their event files contain scalars only (v21 still has 6 audio / 8 image tags at
`logs/renderer_v21_repair`). Use `scratch/log_samples_tb.py` to backfill any
saved `samples/<run>` directory into `logs/samples_backfill/<run>` with the same
`audio/gen|orig`, `spec/gen|orig|diff` tags:

    python scratch/log_samples_tb.py samples/v24_temporal_refine --limit 8

The compare page now has **all on / all off** buttons; with all runs off it
still shows each item's original and oracle reference rows.

### WER regressions: character names vs ordinary words

`scratch/name_error_breakdown.py` tags character names in the eval refs (Genshin
speaker names present in the reference, plus `Traveler`/`Rex Lapis`; generic
role words excluded) and reports name vs non-name word errors with Wilson
intervals. On the 120-item set there are only **24 name tokens**, so this is a
caution flag, not a precise name WER:

| run | name errors | other errors |
|---|---:|---:|
| v21 mean | 19/24 = 79.2 % [59.5, 90.8] | 140/1933 = 7.2 % [6.2, 8.5] |
| v24 mean | 19/24 = 79.2 % [59.5, 90.8] | 128/1933 = 6.6 % [5.6, 7.8] |
| v21 refine | 19/24 = 79.2 % [59.5, 90.8] | 153/1933 = 7.9 % [6.8, 9.2] |
| v24 refine | 21/24 = 87.5 % [69.0, 95.7] | 177/1933 = 9.2 % [8.0, 10.5] |
| v21 full | 19/24 = 79.2 % [59.5, 90.8] | 144/1933 = 7.4 % [6.4, 8.7] |
| v24 full | 21/24 = 87.5 % [69.0, 95.7] | 154/1933 = 8.0 % [6.8, 9.3] |

Character-name error rate is ~11x ordinary-word rate and barely moves between
runs. The v24 refine regression is **+24 ordinary-word errors and +2 name
errors** (153→177 vs 19→21), so it is not a name regression; it is ordinary
substitutions/insertions in short or fast items. v24 mean's apparent gain is
also ordinary-word-only (name errors unchanged) and is not significant. The
name counts are too small to compare 19 vs 21; a name-balanced eval is needed.

The full val split has **1,378 items containing a character name** and ~1,800
name tokens, so a 200-item name-heavy probe is feasible. Until that exists, do
not promote a model on aggregate WER alone; require the name and non-name
breakdown, and treat ±2 name-token changes as noise.

### The plan contract: symbols in, 10 ms arrays out (2026-12-01)

The plan is the *interface* between a planner and the renderer, not a place to
store reference audio.  The rule that keeps it emittable by an autoregressive
planner:

> The plan stores per-word / per-token **symbols and a handful of numbers**.
> Anything at 10-40 ms (the `4T` pitch contour, the voicing mask, the token
> grid) must be a **deterministic expansion** of those, never stored
> information.

Field by field, what a planner must actually emit per word: `dur_frames`,
`register_st`, 1-3 `pitch_anchors_st` + `pos`, `word_db`, `intensity_rel`, and a
voicing class per token (~10-15 values/word, ordinary FastSpeech-style variance
prediction).  `phone_dur` is an even split, the contour is interpolation, the
10 ms voicing mask is a rasterisation -- all expansions.

Two fields are reference-derived and *not* lexical: `word_db` and
`register_st` / `intensity_rel`.  They are knobs (a predicted plan defaults them
to the speaker's mean), but every new reference-derived field has to pass the
same test: **would the win survive if a predictor supplied it instead?**
Otherwise the plan is smuggling the answer in.

`PLAN_VOICING` (`f0` | `lex` | `all`) and `PLAN_SMOOTH` (`1` | `0`) are the env
switches for the three derivations; `PLAN_CACHE_VERSION` is 4 and caches are
per-variant directories (`plans_v3lex`, `plans_v3nosm`, ...).  `lex` derives
voicing from the g2pen token strings themselves (the vocab decodes to ARPAbet,
e.g. `ĠAH0NDĠ` -> `AH0 N D`), splitting each token's subframes evenly over its
symbols -- the same coarse assumption the token grid already makes.  It is the
only version a planner can emit; `f0` is an upper bound on what the channel is
worth.

Two operational traps found the hard way:

* **A `PLAN_CACHE_VERSION` bump must not invalidate old caches.**  Bumping to 3
  made every existing cache (`plans_ctc` is v1, `plans_ctc_val` is v2) return
  `None`; eval then silently fell back to deriving plans from `.spec` (slow) and
  a degenerate clip raised `PlanError` mid-dataloader, killing the run under a
  debugger.  `load_plan_cache` now rejects only *newer* versions -- an old entry
  stores its own `voiced`/`pitch`, so it is internally consistent.
* **Training reads the val plans from the *same* `--cache-dir`.**  Building val
  into a separate dir gives `val_items 0`, no `best.ckpt` updates, and a
  `best.ckpt` frozen at epoch 1 (v29's first evaluation was a 20 % model because
  of this).  Build train **and** val into the training dir; use a separate dir
  only for the eval copy.

### v25-v29: three cheap arms, two falsified (2026-12-01)

Matched 120-item numbers on the repaired `plans_ctc_val`, all four decodes run
through one suite (v21's historical 9.25 % is *not* matched -- its matched
figures are below, and the 120-item set reads ~1.8 pp optimistic vs 400):

| decode | v21 | v25_pq | v26_subprog | v27_maskcons |
|---|---|---|---|---|
| mean (T=0.9 pitch) | 8.28 | 9.66 | **7.97** | 8.74 |
| mean_greedy | **7.97** | 9.15 | 8.84 | 8.69 |
| refine 4/0.8 | **9.56** | 10.02 | 10.73 | 12.93 |
| full 8/1.0 cos | 9.45 | 10.68 | **8.89** | 11.24 |

400 items, mean / greedy: v21 **10.13 / 10.08**, v26_subprog 10.34 / 10.30,
v25_pq - / 10.52.  So the 120-item subprog "win" was noise and both are small
regressions at the powered size.  Use 400 items for any +-1 pp claim.

* **v25 `pq_aux` (continuous pitch latent) is falsified as built.**  Probe first
  (`scratch/pitch_code_cost.py`): swapping generated pitch codes for the true
  ones costs **71 cents median (p90 150)** and lifts true-f0 corr 0.947 -> 0.996,
  so the pitch tokens *are* the residual f0 error.  But the L1 alone (weight
  2.0, target `E0[c0]+E1[c1]`) left book-0 exact accuracy unchanged
  (0.3361 vs 0.3363), f0 unchanged (0.915 vs 0.920 corr, 88 vs 86 cents) and WER
  significantly worse on full-mask (+1.66 pp [+0.10, +3.31]).  `pq_l1` reached
  0.087 vs 0.162 for predicting the corpus mean, so the head solved the task in
  a subspace the pitch heads never read -- the v2 phone-head / v15 `rem` failure.
  v28 adds the missing link (`--pq-quant-cond`, a zero-initialised hint from
  `pq_pred.detach()` into the pitch logits, the v10 recipe); without it the arm
  has no mechanism to move the codes.
* **v27 `--mask-consistent` is falsified.**  It trains the mask head in the
  regime `refine_codes` decodes in (50 % full mask, 50 % the least-confident
  8-9/10 books, unmasked context = the deterministic argmax with p=0.5).  Refine
  got **significantly worse** (+3.57 pp [+1.10, +6.38]) and full +1.57 ns.  The
  condition ablation explains it: at the fixed k=5 mask the head went from
  CE 3.029 / b0 0.220 (v21) to 3.379 / 0.157, and removing `zq` now costs 0.019
  nats instead of 0.18 -- self-conditioned context taught it to trust the prior
  and ignore the mean anchor.

**Why the mask head sounds better but scores worse** (measured, not inferred):
it is not more accurate per book -- v21's head at b0 is **0.220** vs the
deterministic head's ~0.225 -- but it is *jointly* consistent, which is what the
bands show (4-8/8-16/16-24 kHz ratios 0.93/0.94/0.96 for refine and full vs
0.62/0.87/0.83 for the L1 mean).  The mean is a blurry conditional mean; the
refiner samples a sharp point on the lattice, buying spectrum at the cost of
+17 substitutions and +6 deletions (v21 mean S111 D33 I18 -> full S128 D39 I18).
WER counts those; ears do not.  The train/decode regime gap was real but not the
cause, and the refiner's content loss is **not** concentrated in the coarse
books: freezing spec books 0-1 (`--refine-protect 2`) gives 10.68 vs 9.66 at
protect 0, and 4 books is 11.29.  Freezing the **pitch** books is the one thing
that helps (9.66 -> **9.25**), consistent with the 71-cent probe: the refiner's
pitch re-draws are a net content loss, its spec re-draws are not.  Per-frame
refinement has no headroom on content; a generative second pass has to move to
blockwise/coarse-to-fine over frames.

### v29: the plan was lying about voicing (first real win since v21)

`plan.py` set `voiced = True` over every 100 Hz subframe of every word with
anchors, so the 25 Hz `voiced_frac` frame feature was exactly `1 - is_silence`
in **383/400** val clips -- a dead input column -- and the plan asked the pitch
heads to voice stop closures.  v3 plans take `voiced` from the clip's dense
`.f0` and apply 2 passes of a 3-tap [1/4,1/2,1/4] smoothing over voiced
neighbours only (~20 ms), which turns the +7.4 st word-boundary step into a
slope without bridging unvoiced gaps.  Median 39 % of in-word frames now carry
some unvoiced subframes (was 0 %).

v29 = v21's recipe retrained on those plans (120 items; `last.ckpt`, because the
val dir bug above left `best.ckpt` at epoch 1).  **The 120-item sets differ
between `plans_ctc_val` and `plans_ctc_voice_val`** (only 21/120 tags overlap,
because 13 plans fail to build and `pick_indices` then picks differently), so a
v21-on-v2 number is *not* comparable item-for-item.  Paired on the same plans
and the same items:

| decode (greedy) | v21 trained on v2, eval on v3 | v29 trained on v3 |
|---|---|---|
| mean | 7.99 | **6.26** |
| paired per item | | **-3.46 pp [-6.19, -1.24]**, 35 better / 13 worse / 72 tie |

Corpus WER falls 7.99 -> 6.26 (-1.73 pp); the paired per-item mean falls 3.46 pp
because short items gain most.  For reference, v21 on its own v2 plans is 7.97
greedy / 10.08 on 400 items, so the corrected plans + retrain is a real gain of
order 1.5-3 pp, not a plan-only effect (v21 zero-shot on v3 is already as good
as on v2).

