# How the model works (current state, 2026-11-29)

A one-document summary of `26_guided_tts`: what goes in, what comes out, what is
trainable, and what is frozen. Numbers are from `plans_ctc_val` (4,857 plans) and
the audited 120-item eval unless stated. For the full experimental history see
`../AGENTS.md`.

---

## 1. One sentence

**Text → phones → a coarse, human-authored word-rate plan → a small non-autoregressive
renderer that emits stage-1 RVQ codes → the frozen stage-1 codec/vocoder → 48 kHz
audio.** Guidance is the plan; micro-prosody is the network's job.

```
 text ──g2pen──► phone ids (N,)
                    │
 plan ─────────────┤   per word: duration, register + pitch contour, level,
 (word rate)        │   pause, delivery slider, nonverbal token
                    ▼
             GuidedRenderer  (non-AR, one pass, ~33 M params)
                    │
        ┌───────────┴────────────┐
        ▼                        ▼
  spec codes (8, T)        pitch codes (2, T)      T = 25 Hz
        └───────────┬────────────┘
                    ▼
        frozen stage-1 Generator (NSF vocoder)
                    ▼
                48 kHz audio
```

Nothing is autoregressive at inference. Length is **computed from the plan**, not
sampled: `L = lead + Σ(word duration + pause)` in 40 ms code frames. There is no
EOS and no tail truncation by construction.

---

## 2. What is frozen, what is trained

| part | status | notes |
|---|---|---|
| stage-1 RVQ codec + NSF vocoder | **frozen** | reused from `25_transformer`, 33.7 M params, 8 spec + 2 pitch books, 64 codes/book, 48 kHz |
| phonemizer (`g2pen`) | frozen | phone ids, 1024-entry vocabulary, id 0 = padding |
| plan construction | no learning | deterministic derivation + dataset sidecars |
| `GuidedRenderer` | **trained here** | 32.8 M params at the current config (width 512, 4 phone / 6 frame conv blocks) |

The renderer predicts the stage-1 RVQ codes, not audio. The codec is never
fine-tuned, so the target is always on the codec's lattice.

---

## 3. The plan (the guidance surface)

A plan is a sequence of **word and silence segments** at 25 Hz, built from the
per-clip `.cond` plus an optional CTC sidecar (`<base>.word_timing.json`).
Fields per word:

| field | unit | meaning |
|---|---|---|
| `dur_frames` | 25 Hz frames | word length; the plan partitions the frame axis exactly |
| `phone_dur` | 100 Hz frames | per-token **even split** of the word (4× the code rate); a grid, not a duration model — see below |
| `register_st` | semitones re 100 Hz | absolute register (whole-line pitch height) |
| `pitch_anchors_st` / `pos` | st re clip median, [0,1] | coarse f0 contour inside the word |
| `word_db` | dB re clip median word | emphasis / level |
| `intensity_rel` | z-score | the subjective **Delivery / Energy** slider (0 = this speaker's usual) |
| `pause_after` | 25 Hz frames | explicit silence, from an energy VAD |

Two things matter structurally:

- **Register and contour are separate.** `register_st` sets the height and is
  *not* renormalised against the realised median; the anchors describe the shape
  relative to it. This is what stops a "raise it 2 st" instruction from erasing
  itself (the old AR model's `memory_norm: temporal` did exactly that).
- **Silence is explicit.** Lead/tail silence and inter-word gaps are split out
  by VAD, not left inside the neighbouring word's span. Word ends from CTC are
  *not* used as silence boundaries: they are systematically early, and marking
  the gap silent deletes real speech (33 % silence frames, only 4.6 dB down).
  A word span means "speech including its trailing transition".

The plan is chosen to be **coarse and human-settable**. Per-token durations are
only a starting grid; a small duration head in the renderer refines them so the
network supplies the micro-prosody.

### `phone_dur` is a uniform grid, not a duration model

`plan.py` splits `4 × word_dur` **100 Hz** frames evenly over the word's g2pen
tokens: `_allocate(4 * word_dur, np.ones(n_tokens))`, i.e. the integer split of
`total / n` — bins differ by at most one frame and every bin gets at least one.
It carries no phonetic knowledge at all:

- a space or `!` token gets the same share as a three-phone syllable
  (`SHAH0N`), and a vowel gets the same share as a plosive closure;
- the tokens are **BPE merges**, not phones (`REH2`, `AH0ND`, `DHIY1ZĠ`), so the
  grid is not a phone alignment either;
- the `4 ×` resolution exists only so that a 40 ms word holding 3–4 tokens can
  still give each of them a 100 Hz frame. A word that cannot (`4 × word_dur <
  n_tokens`) is rejected as a degenerate alignment (`PlanError`) rather than
  stretched.

It is consumed in three places:

| role | where | note |
|---|---|---|
| **hard tiling** (no `--duration-mix`) | `plan.phone_index_100()` → `renderer.expanded_phones` | each 100 Hz subframe gathers its one token's hidden; the 4 subframes of a code frame are then averaged |
| **log-prior** (`--duration-mix`, on in every current run) | `renderer.token_durations`: `logit = log(phone_dur.clamp_min(1)) + dur_head(...)` | the head predicts a *correction*, and the durations are renormalised within the word, so `Σ d == 4 × word_dur` exactly; a zero-init head reproduces this grid bit-for-bit |
| **diagnostic** | `train_renderer` → `dur_mae` | `abs(share - 1/n_tokens)` averaged over tokens: mean absolute deviation of the learned split from the even one |

Two consequences worth keeping straight:

- `val_dur_mae 0.07` means "the head moved 7 % of each word's frames away from
  the even split", **not** a duration error in milliseconds. At init it reads
  ~0.003, which is just the ±1-frame integer rounding.
- the physical timing law (vowels stretch, plosive closures stay ~50 ms,
  punctuation takes nothing) is *not* in the plan. It is what `dur_head` has to
  learn, and v16 vs v16b showed it is neutral for content — today it is a
  diversity knob (`--dur-jitter`), not an accuracy mechanism.

Changing the derivation itself (weighting by phone count, dropping
space/punctuation bins, conditioning on `word_dur`) changes every cached plan:
bump `PLAN_CACHE_VERSION` and rebuild `plans_ctc*`, or `load_plan_cache` will
reject the stale entries.

Plan sources, same interface: authored (sliders / per-word JSON), derived from a
reference recording (aligned, coarsely quantised prosody — **not** spectral
detail, so this is not voice conversion), or predicted inside the renderer and
overridden per field.

---

## 4. Timings: why CTC

Word starts originally came from `Qwen3-ForcedAligner-0.6B`, whose timestamps
sit on an **80 ms grid** (99.9 % of starts are even 25 Hz frames). That produced
collisions, `max(..,1)` one-frame slots, and 1.2 s "words" — the source of the
long-token drone on high-register speakers like Paimon.

The corpus is now aligned with **wav2vec2 CTC forced alignment**
(`torchaudio` `WAV2VEC2_ASR_BASE_960H`, 20 ms frames), written to sidecars, not
into `.cond`. Measured effects:

- no equal-start collisions, outlier word length 7.4× → 2.1×;
- zero-shot WER −1.5 pp on 400 items (deletions 468 → 301);
- **training on the CTC plans** is the large win: v18 19.44 % → v19 11.28 %
  (paired −10.94 pp, 95 % CI [−14.96, −7.27]).

Pitch anchors are **refitted to the new spans** (`register_st`,
`pitch_anchors_*` in the sidecar), otherwise the contour describes the old audio.
Plans are cached under `plans_ctc*` (gitignored); `PLAN_CACHE_VERSION` guards the
format.

---

## 5. The renderer

`GuidedRenderer` (`renderer.py`), current best config:

1. **Phone encoder** — embedding (1024) → 4 dilated conv blocks → 1 phone
   self-attention layer. Non-causal; this is sentence context, not an aligner.
2. **Expansion to frame rate** — each code frame is built from its phone via a
   hard gather at 25 Hz. With `--duration-mix` (on in all current runs) a small
   **duration head** predicts a positive duration per token inside each word,
   normalised so the word still occupies exactly `4 × word_dur` 100 Hz frames.
   At init it reproduces the plan's even split (the `phone_dur` grid, §3)
   exactly; at inference it tiles one token per frame. `--dur-jitter` perturbs
   these logits to get different takes.
3. **Per-frame conditioning** — add projected plan features (pitch contour,
   level, delivery, etc.), a speaker embedding, and sinusoidal position; then
   6 dilated conv frame blocks and 2 frame self-attention layers (non-causal).
   The conv stack alone reaches only ~2.9 s; the attention makes every frame see
   the whole plan.
4. **Output heads**
   - 8 parallel spec-code heads (64-way each), plus a **continuous `zq` head**
     (L1 to the sum of the target codebook embeddings, weight 5.0). `zq` is the
     main content/prosody objective; the code CE is needed for the discrete
     decode.
   - 2 **depth-AR pitch heads** (pitch book 1 sees book 0).
   - a **masked code head** (`MaskedCodeHead`): a 2-layer transformer over the
     10 code tokens (8 spec + 2 pitch) per frame, conditioned on
     `[hidden, zq_pred]`, trained with random token masking. It is used as a
     **deterministic joint refiner / full-mask generator** by default; refine at
     T=0.05 is an optional alternate-take mode (section 7). A v24 variant added
     a learned frame-summary + frame-axis transformer (`--mask-temporal-attn`);
     it improved val mask CE but made refine/full WER worse, so it is off.

Current run (v21) has **no** `phone_aux`, `f0_aux`, `spec_coarse_head`,
`zq_quant_cond`, `mask_residual`, or `mask_temporal`. Each was removed by a
retrained A/B, not by an in-model ablation:

- `phone_aux` removal was the single biggest early win (mean WER 31.7 → 24.0 %)
  because it supervised the plan's uniform token grid.
- learned durations are **neutral for content** but are the only working
  diversity knob.
- the mask head's temporal conv improved `val_mask_ce` and *worsened* full-mask
  WER; CE is not a proxy for decode quality.
- the RVQ residual conditioning (`rem`) was a reparameterisation of inputs the
  head already had.

---

## 6. Training objective

Per valid code frame:

```
loss = 1.0 · spec_CE(8 books)          # 64-way each, mean over books
     + 1.0 · pitch_CE(2 books)         # depth-AR for book 1
     + 5.0 · L1(zq_pred, zq_target)    # zq = Σ codebook embeddings
     + 0.5 · mask_CE(masked tokens)    # random token mask during training
```

The duration head has no explicit loss: it is shaped only through the code/`zq`
objective, and `dur_mae` is logged as a diagnostic of how far it has moved from
the plan's split.

`zq_target` is the sum of the frozen stage-1 codebook embeddings for the clip's
codes; the lattice is discrete, so generative work stays on-lattice. There is no
flow / diffusion / KL: every attempt to sample off-lattice `zq` left the
decoder's support (4.9× target std) and collapsed WER.

Training: bf16, AdamW, cosine schedule, warmup 1000, grad clip 1.0, batch 16,
16 epochs. Current corpus is genshin_full + mlp only (performance audio exists
for both), **110,228 train / 400 val** after the transcript repair. One epoch is
~6,889 batches; the full run is ~2.5 h on a 16 GB card at ~13 it/s.

Data is read from a plan cache (`plans_ctc/<corpus>/<clip>.npz`) because
deriving a plan needs the 0.5 MB stage-1 `.spec`; training must not stream 75 GB
of spectrograms per epoch. `--require-cache` skips clips whose alignment cannot
form a valid plan.

---

## 7. Inference / decode modes

Given a plan and a speaker id:

| mode | how | current WER (120 items) |
|---|---|---|
| **mean** (default) | continuous `zq_pred` straight into the frozen decoder; greedy pitch codes | v21 10.22 % |
| **refine** | deterministic codes, mask least-confident fraction, refill by confidence over steps | v21 11.55 % |
| **full-mask** | mask all 10 tokens, 8 steps cosine, argmax refill (a different take, not sampling) | v21 11.39 % |
| **refine, T=0.05** | sampled refill (proper temperature scaling; different seeds = different takes) | 10.63–11.39 %, mean 11.12 % |
| **`--dur-jitter`** | Gaussian noise on duration logits | +1.5–2.5 pp, and no perceptible timing change |

Sampling was previously reported as unusable because `refine_codes` never
applied the temperature: every positive value sampled from the same unscaled
softmax. After the fix, **refine at T=0.05** is a viable alternate-take mode:
three seeds gave 10.63 / 11.39 / 11.34 % WER vs 11.55 % argmax, with real
diversity (seed-to-seed mel L1 2.5 dB vs 0.4 dB vocoder noise floor) at a small
speaker-identity cost (top-1 ~17.5 % vs 19.2 %). Full-mask sampling is not
stable: T=0.3 seed 0 scored 10.63 %, but seeds 1 and 2 scored 12.37 / 12.83 %,
so that was a lucky draw. Keep T=0 as the default; use refine T=0.05 only when
a different take is wanted.

After codes are chosen, the frozen stage-1 Generator converts them to 48 kHz
audio. It is **stochastic** even for identical codes, so waveform equality is
not a valid test; judge by WER, f0, spectra and listening.

---

## 8. Current results

Model to build on: **v21** (`checkpoints/renderer_v21_repair`), trained on the
repaired transcript corpus. On the 120 audited items after the **CTC-sidecar
repair** (`plans_ctc_val`; see `AGENTS.md`, "Missing sidecars still poison
eval"):

| decode | WER | plan-vs-gen f0 corr |
|---|---:|---:|
| mean | **9.25 %** | 0.864 |
| refine | 9.61 % | 0.921 |
| full-mask argmax | **9.20 %** | 0.926 |
| codec floor (oracle) | 7.41 % | – |

Before the sidecar repair the same checkpoints scored 10.22 / 11.55 / 11.39 %
on the old cache, so alignment coverage is worth ~1 pp of measured WER on this
set. Earlier v19/v20 numbers in `AGENTS.md` were measured before the repair and
are not directly comparable. The remaining residual is mostly pitch/prosody on
expressive voices (Fischl) and plan/tokenization artifacts, not codebook
capacity.

---

## 9. Known caveats and traps

- **CE / L1 are not proxies for content.** Zeroing the phone input leaves
  `zq` L1 almost unchanged but takes WER from 22 % to 101 %. Judge content by
  **WER**, adherence by f0/level correlation, and spectrograms for band balance.
- **In-model ablations after training are invalid.** Zeroing a trained module
  puts the rest of the network out of distribution (the `--dur-ablate` and
  mask-conv artefacts). Only retrained A/Bs count.
- **The text must match the audio.** "Traveler" is Genshin's player-name
  stand-in and is only voiced in ~51 % of lines; speaker labels are never read.
  These were fixed at the listing source and the affected clips reprocessed, not
  masked in the loss. There is no `unspoken` mask in this model.
- **Plan failures are data, not speed.** Degenerate word runs (too few frames
  for the phones) are rejected, not stretched: ~4–5 % of the corpus. Clips
  without a CTC sidecar keep older timings and score much worse (28.9 % vs
  9.2 % on the 120-item split), so alignment coverage is a real lever.
- **`filelists_2/genshin_full_eng_text.txt` is a symlink** to the canonical
  listing; a stale copy there silently overrides every WER reference.

---

## 10. File map

| path | role |
|---|---|
| `plan.py` | plan construction, sidecar loading, anchors override, cache version |
| `dataset_plan.py` | `PlanDataset`, plan cache reader, collator |
| `renderer.py` | `GuidedRenderer`, `MaskedCodeHead`, duration head, `refine_codes` |
| `train_renderer.py` | training loop and flags |
| `eval_renderer.py` | WER, f0/level adherence, oracle, audio/spectrogram logging |
| `scratch/build_plan_cache.py` | build/refresh `plans*` |
| `scratch/realign_words.py` | wav2vec2 CTC aligner + sidecar writer |
| `scratch/recompute_anchors.py` | refit pitch anchors to CTC spans |
| `scratch/paired_wer.py` | paired per-item bootstrap between eval manifests |
| `scratch/build_compare_page.py` | `samples/compare/index.html` A/B page |
| `scratch/build_alignment_page.py` | `samples/align/index.html` degenerate-alignment page |
| `../AGENTS.md` | full experiment log and all measured numbers |
