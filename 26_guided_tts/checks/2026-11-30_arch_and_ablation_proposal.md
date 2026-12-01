# Architecture Evolution & Ablation Proposal (Post-`v21`/`v24`)

**Date:** 2026-11-30  
**Project:** `/mnt/data/Code/raraai/26_guided_tts`  
**Baseline Model:** `renderer_v21_repair` (32.8 M params, `plans_ctc` / `plans_ctc_val`)  
**Audited Codebase:** `renderer.py`, `plan.py`, `dataset_plan.py`, `train_renderer.py`, `eval_renderer.py`, `audio_utils.py`

---

## Executive Summary

With the CTC word-start realignment, refitted pitch anchors, transcript repair, and eval sidecar backfill in place, `v21` reaches **9.25 % mean WER / 9.20 % full-mask WER** against a **7.41 % codec oracle floor** on the 120-item audited validation set. At this point, the model has closed ~80 % of the intelligibility gap from the old autoregressive baseline (`15.75 %`), and global frame-axis tricks in the mask head (`v17` temporal conv, `v24` `TemporalContext`) have repeatedly shown a **CE vs. WER inversion** (better `val_mask_ce`, worse or neutral WER).

A code-level audit of `renderer.py` and `plan.py` reveals why recent backbone/mask tweaks plateaued and where the true remaining bottlenecks live:

1. **Five silent conditioning & representation bottlenecks** in the current `v21` forward path (100 Hz $\to$ 25 Hz feature pooling before expansion,prosody invisibility inside `dur_head`, non-Zero-Mean Identity in `duration_mix_phones` straight-through occupancy, absolute sinusoidal position leakage, and the 18.8 % non-name vs. 79.2 % character-name error split).
2. **Pitch discontinuity & micro-prosody bottlenecks** at word boundaries (`plan.py` builds piecewise-independent per-word pitch contours that mark unvoiced stops as `voiced=True` across the entire word span, and collapses 4 subframes of 100 Hz pitch into a single 25 Hz scalar in `frame_feats`).
3. **Mask-head train/inference mismatch** explain why `v17` and `v24` improved `val_mask_ce` (evaluated at fixed $k=5$ partial masking where neighbor frames have 50 % ground-truth tokens) while degrading `full-mask` / `refine` WER (where neighbor frames start 80–100 % masked or contain correlated model errors).

Below is a structured proposal of **architectural changes** and **clean, falsifiable ablations**, ordered by expected leverage and isolated so each arm tests exactly one mechanism.

---

## 1. Code-Level Findings & Structural Bottlenecks in `v21`

### 1.1 The 100 Hz Bottleneck is Thrown Away Before Prosody Enters (`renderer.py:533, 868–875`, `plan.py:681–708`)
The renderer expands phone representations at **100 Hz** (`4T` subframes) specifically so short words (e.g., 40–80 ms with 3–4 tokens) and sub-frame transitions are resolved. However:
1. `expanded_phones` / `duration_mix_phones` immediately pools the 100 Hz phone hidden states 4:1 down to 25 Hz via an unweighted `.reshape(B, T, 4, d).mean(dim=2)` (`renderer.py:533, 633`) **before** any prosody, positionWithin-phone progress, or convolutional mixing occurs.
   - *Consequence:* An unweighted mean over the 4 subframes of a 40 ms code frame is **permutation-invariant** within that frame. Whether a frame contains `[phone A, phone A, phone B, phone B]` or `[phone B, phone B, phone A, phone A]`, or `[closure, burst, vowel, vowel]`, `.mean(dim=2)` produces the exact same 25 Hz vector!
2. Simultaneously, `frame_feats` (`plan.py:691–697`) averages the 100 Hz `pitch_st` and `voiced` arrays down to 25 Hz scalars (`out[:, 0]` and `out[:, 1]`).
   - *Consequence:* Intra-frame pitch slope (40 ms is half a syllable in fast speech) and sub-frame voicing onsets/offsets are erased before `feat_proj` sees them.

### 1.2 `duration_mix_phones` Has a Non-Normalized Sum in Its Soft Gradient Path (`renderer.py:617–630`)
In `GuidedRenderer.duration_mix_phones`:
```python
soft = (torch.sigmoid((t - left.unsqueeze(-1)) / tau)
        - torch.sigmoid((t - right.unsqueeze(-1)) / tau))
hard = ((t >= left.unsqueeze(-1)) & (t < right.unsqueeze(-1))).to(phone_h.dtype)
occ = (hard + soft - soft.detach()) * phone_mask.unsqueeze(-1).to(phone_h.dtype)
```
While adjacent tokens within the same word telesope (`right[n-1] == left[n]`), so internal boundaries cancel in `sum_n soft[n, p]`, the **word edges** (`left[first_tok] = ws` and `right[last_tok] = ws + 4*word_dur`) do **not** cancel with silence or adjacent words (unless the next word starts immediately with no pause, and even then only across word boundaries without silence). More importantly, when a token duration approaches $d_n \lesssim \tau = 1.0$ (which happens in `<60 ms` slots and punctuation/whitespace tokens), $\sigma((t - l)/\tau) - \sigma((t - r)/\tau)$ shrinks in amplitude, and its derivative w.r.t. `dur` couples token duration to hidden vector *magnitude* rather than purely boundary shift.
- Furthermore, look at what `token_durations` (`renderer.py:567–568`) takes as input:
  ```python
  logit = logit + self.dur_head(torch.cat([phone_h, tok_ctx], dim=-1)).squeeze(-1)
  ```
  `dur_head` only sees `[phone_h, tok_ctx]`—it **never sees `word_dur`, `register_st`, `word_db`, or `speaker` (`sid`)**! How a word's duration is split between consonants and vowels physically depends on how long the word is (`word_dur`): when a word is stretched from 120 ms to 400 ms, **vowels stretch while plosive closures stay ~50 ms**. Without `log(word_dur)` and `speaker` as inputs to `dur_head`, the duration head can only predict a fixed static ratio per phone regardless of whether the word is spoken fast or drawn out!

### 1.3 Word-Level All-Voiced Assumption & Boundary Steps in `plan.py` (`plan.py:619–629`)
As noted in the Fischl `01814_...383429` diagnosis ("fated"), `plan.py:619–629` constructs `pitch` and `voiced` per word as:
```python
pitch[s4:s4 + n4] = _interp_anchor(st, pos, n_a, n4)
voiced[s4:s4 + n4] = True
```
Two structural defects live right here:
1. **Every 100 Hz subframe inside a voiced word is marked `voiced = True`**, even when the word starts or ends with unvoiced obstruents (`/f/`, `/t/`, `/s/`, `/k/`, `/p/`). The plan literally commands `voiced_frac = 1.0` during unvoiced stop closures and fricatives.
2. **Zero continuity across word boundaries:** `_interp_anchor` clamps constantly outside the word's first and last anchor (`pos` in `[0, 1]`), creating instantaneous step discontinuities (`+7.4 st` in a single frame at the word boundary) whenever two adjacent voiced words have different boundary anchors. In real acoustics (and in the stage-1 pitch codec, which uses an 8-frame / 80 ms downsample kernel), f0 transitions continuously across adjacent voiced words at a finite physiological rate ($\lesssim 1\text{ st per }10\text{ ms}$).

### 1.4 Sub-Word BPE Phoneme Chunks & Punctuation Tokens (`plan.py:608–611`)
`g2pen` (`phone_ids`) is a **BPE-merged phoneme+punctuation sequence**, not a sequence of individual ARPAbet phones:
- Multi-phone syllables are merged into single token IDs (`REH2`, `SHAH0N`, `AH0ND`, `DHEH1RĠ`).
- Space and punctuation tokens (`,`, `!`, `.`, `Ġ`) exist inside `phone_ids` with their own token positions in `phone_word_idx`.
- In `plan.py:611`, `_allocate(4 * int(word_dur[w]), np.ones(idx.size))` gives a trailing comma or space token the **exact same prior duration** `phone_dur` as a 3-phone merged syllable token!
- In `GuidedRenderer`, `dur_head` tries to drive whitespace/punctuation durations down, but `logit = torch.log(phone_dur.clamp_min(1.0)) + correction` starts with equal weight, and for any non-duration-mix path (or during early training / short slots where $4 \times \text{word\_dur} \approx N_{\text{tokens}}$), punctuation steals 100 Hz subframes from real phones.
- Even more importantly for **OOV / Character Names** (79.2 % error rate vs. 7.2 % on ordinary words): rare phoneme sequences in Genshin names (`Sigewinne`, `Wriothesley`, `Neuvillette`, `Tartaglia`, `Liyue`, `Qixing`) split into rare or unmerged single-phone BPE tokens while common English words use high-frequency multi-phone BPE merges (`SHAH0N`, `IH0NG`). Because `phone_emb` is a flat 1024-entry lookup table with no sub-token phoneme composition, rare BPE phone chunks have poorly trained embeddings and abnormal token-count-to-duration ratios.

### 1.5 Why `v17` and `v24` Improved `val_mask_ce` While Hurting `refine`/`full` WER
Both `v17` (`--mask-temporal`, depthwise $k=3$ conv) and `v24` (`--mask-temporal-attn`, 2-layer frame-axis transformer) added cross-frame communication inside `MaskedCodeHead`. Why did `val_mask_ce` drop from `2.74 -> 2.44` while `refine` WER degraded by `+1.8` to `+2.7 pp`?
- Look at `train_renderer.py:284–293`:
  ```python
  k = torch.randint(1, 11, (n, 1), device=h.device)
  ```
  During training, every frame $t$ independently draws $k_t \sim U\{1\dots 10\}$, so on average **neighboring frames $t-1$ and $t+1$ have 45 % of their ground-truth oracle codes unmasked**! In `evaluate()`, **every frame has the exact same 5 books `[1, 3, 5, 7, 9]` unmasked with ground-truth codes**.
- Therefore, a temporal conv or frame transformer inside `MaskedCodeHead` learns a trivial shortcut: **copy/interpolate from the ground-truth unmasked tokens of frames $t \pm 1$**!
- At inference (`refine` with `frac=0.8` or `full-mask` with `frac=1.0`), step 0 has **0 % (or only 20 %) unmasked tokens across ALL frames simultaneously**, and in steps $1\dots S$, the unmasked tokens at $t \pm 1$ are **model predictions**, not ground-truth oracle tokens. The temporal layer, trained to trust neighbor tokens as ground-truth anchors, propagates and locks in early-step errors across frame boundaries.

---

## 2. Proposed Architecture Changes

Each architectural change below directly targets one of the measured bottlenecks above, preserves the exact non-AR `plan -> renderer` contract, and requires **zero new external dependencies**.

### Proposal A: Sub-Frame Position-Aware 4:1 Downsampler (`SubframePool` + 100 Hz Plan Features)
**Problem:** `.reshape(B, T, 4, d).mean(dim=2)` in `expanded_phones` / `duration_mix_phones` is order-blind within every 40 ms code frame, and `frame_feats` averages 4 subframes of 100 Hz pitch/voicing down to a single 25 Hz scalar.

**Architecture Change:**
1. **100 Hz Prosody Injection before 4:1 pooling:** Instead of projecting 25 Hz `frame_feats (B, T, 6)` after pooling, construct `subframe_feats (B, 4T, 6)` directly at 100 Hz from `pitch_st (B, 4T)`, `voiced (B, 4T)`, plus repeated `word_db`, `register_st`, `intensity_rel`, `is_silence`.
2. **Order-Aware 4:1 Strided/Grouped Projection (`SubframePool`):** Replace `.reshape(B, T, 4, d).mean(dim=2)` with a zero-init residual strided combiner:
   $$h_{25}[t] = \frac{1}{4}\sum_{s=0}^{3} h_{100}[4t + s] + W_{\text{sub}} \text{LayerNorm}\Big(\text{Concat}_{s=0}^{3}\big(h_{100}[4t + s] + f_{100}[4t + s]\big)\Big)$$
   where $W_{\text{sub}} \in \mathbb{R}^{4d \times d}$ (or a depthwise `Conv1d(d, d, kernel_size=4, stride=4)` + linear mixer) is **zero-initialised** so the model starts at the exact `v21` unweighted mean.
3. **Intra-Phone Relative Progress Feature (`phone_pos` $\in [0, 1]$):** At each 100 Hz subframe $p \in [0, 4T)$, compute the relative progress within the active token:
   $$\text{prog}[p] = \frac{p - \text{left}[n]}{\max(\text{dur}[n], 1)} \in [0, 1]$$
   plus token duration `log(dur[n])`, projected by a 2-dim linear layer into $h_{100}[p]$. This tells the frame decoder whether a subframe is the **onset, nucleus, or coda** of a long token (directly preventing the plateau/drone on $>200\text{ ms}$ merged tokens).

---

### Proposal B: Duration-Aware & Phonetic-Prior `dur_head` (Stretch Vowels, Not Stops/Punctuation)
**Problem:** `dur_head` (`renderer.py:567`) only sees `[phone_h, tok_ctx]`. It does not know how long the word is (`word_dur`), nor does the prior `phone_dur` distinguish a 3-phone vowel-bearing BPE token (`SHAH0N`) from a silent punctuation/space token (`,`, `Ġ`).

**Architecture Change:**
1. **Phonetic-Count Prior in `plan.py` (or inside `token_durations`):** Weight the initial duration prior of each BPE token $n$ in word $w$ by its actual phonetic weight $w_n$ rather than `np.ones(idx.size)`:
   - Space / punctuation-only tokens (`Ġ`, `,`, `.`, `!`, `?`): min weight $\epsilon = 0.25$ (or 1 subframe max when word allows).
   - Consonant-only tokens (`TR`, `S`, `K`): $0.7 \times N_{\text{phones}}(n)$.
   - Vowel-bearing tokens (`AE1`, `SHAH0N`, `REH2`): $1.2 \times N_{\text{phones}}(n)$.
2. **Condition `dur_head` on Word Duration & Rate:** Feed `[phone_h, tok_ctx, log_word_dur, log_tok_count, register_st]` into `dur_head` (`Linear(2*d + 3, d) -> GELU -> Linear(d, 1)`). Now `dur_head` can learn the true physical law of speech timing: as `word_dur / tok_count` increases, allocate the excess frames to vowel tokens while keeping plosive/punctuation tokens short.
3. **Normalized Soft Occupancy in `duration_mix_phones`:** Normalize `soft` across tokens within each active word subframe (`soft = soft / soft.sum(dim=1, keepdim=True).clamp_min(1e-4)`) before applying the straight-through estimator `hard + soft - soft.detach()`. This guarantees $\sum_n \text{occ}_{n,p} \equiv 1$ everywhere inside a word, removing magnitude leakage from the duration gradient.

---

### Proposal C: Compositional ARPAbet Embedding for OOV & Character Names (`CompositionalPhoneEmb`)
**Problem:** Character names have a **79.2 % error rate vs. 7.2 % for ordinary words** (`scratch/name_error_breakdown.py`). Because `g2pen` uses a 1024-token BPE vocabulary over ARPAbet sequences, common English words use well-trained multi-phone BPE tokens while character names (`Sigewinne`, `Neuvillette`, `Tartaglia`, `Wriothesley`, `Keqing`) decompose into rare BPE token combinations that appear in only a handful of speakers/lines.

**Architecture Change:**
- Keep the existing `self.phone_emb = nn.Embedding(1024, d, padding_idx=0)`, and add a **frozen/lookup ARPAbet decomposition path**:
  - Every `g2pen` BPE token ID $v \in \{1\dots 1023\}$ decodes deterministically to $1\dots 6$ atomic ARPAbet symbols (40 base phones + 3 stress markers + space/punct $\approx 48$ atomic symbols).
  - Precompute a buffer `bpe_to_atoms (1024, max_atoms=6)` and `atom_lengths (1024,)`.
  - Define an atomic embedding `self.atom_emb = nn.Embedding(64, d_atom)` + small position-aware conv/linear projector `Linear(max_atoms * d_atom, d)` (zero-initialised at output):
    $$e_{\text{token}}(v) = e_{\text{BPE}}(v) + W_{\text{atom}}\big(\text{ Atoms}(v) \big)$$
- **Why this works:** Common BPE tokens keep their exact fine-tuned representation, while rare BPE tokens in OOV words and character names immediately share phonetic parameters with every occurrence of their constituent ARPAbet phonemes and stress markers across the entire 110k-clip corpus.

---

### Proposal D: Pitch Contour Boundary Smoothing & Obstruent Voicing Mask in `plan.py`
**Problem:** `plan.py` interpolates pitch anchors strictly within each word (`[0, 1]`) and sets `voiced[s4:s4+n4] = True` for every subframe in a voiced word. At word boundaries where two voiced words meet (or across a word beginning with an unvoiced consonant like "fated"), this creates a +7.4 st step discontinuity and asks the pitch head to voice an unvoiced `/f/` or `/t/` closure.

**Architecture Change:**
1. **Phone-Aware Voicing Prior (`plan_voicing_mask`):** Using the ARPAbet symbol table of `phone_ids`, mark 100 Hz subframes belonging to purely unvoiced tokens (`/P/`, `/T/`, `/K/`, `/F/`, `/TH/`, `/S/`, `/SH/`, `/CH/`, `/HH/`, plus punctuation) as `voiced = False` (or `voiced_prior = 0.0` in a separate feature column while interpolating f0 smoothly across them).
2. **Cross-Word Spline / Slew-Rate Limited Contour (`smooth_pitch_st`):** Instead of piecewise-independent `[0, 1]` clamping per word, connect all valid pitch anchors across contiguous voiced regions (bridging unvoiced gaps $\le 120\text{ ms}$) with PCHIP (monotone cubic Hermite) or linear interpolation across word boundaries, or apply a physiological slew-rate filter / Savitzky-Golay kernel ($\sigma \approx 20\text{ ms}$, 2 subframes at 100 Hz) at word boundaries so transitions cannot jump $>1.5\text{ st}$ per 10 ms subframe.

---

### Proposal E: Correlated Block/Frame Masking & Pitch-Decoder Auxiliary Loss for `MaskedCodeHead`
**Problem:**
1. When `MaskedCodeHead` is given temporal context (`v17` conv, `v24` attention), i.i.d. per-frame token masking ($k_t \sim U\{1\dots 10\}$) lets the head cheat by reading unmasked oracle tokens from $t \pm 1$, causing a train/test mismatch during full-mask or 80 %-refine inference.
2. In `GuidedRenderer`, `zq_head` supervises the sum of the **8 spec books** in $\mathbb{R}^{1024}$ (`L1 * 5.0`), which is why spec content is well-anchored. **The 2 pitch books have no continuous latent target `pq_pred`!** They are trained *only* with 128-way cross-entropy (`pitch_ce`), which is metric-blind (a 1-semitone wrong code and a 2-octave wrong code get the exact same CE penalty!).

**Architecture Change:**
1. **Continuous Pitch Latent Target (`pq_aux`, the Pitch Equivalent of `zq_aux`):**
   - Just as `zq_target` is the sum of the 8 frozen stage-1 spec codebook embeddings ($E^{\text{spec}}_b[c_b] \in \mathbb{R}^{1024}$), compute `pq_target` as the sum of the 2 frozen stage-1 pitch codebook embeddings ($E^{\text{pitch}}_0[p_0] + E^{\text{pitch}}_1[p_1] \in \mathbb{R}^{d_p}$), OR pass `pq_pred` through the frozen 350k-param stage-1 pitch decoder (`net_g.pitch_codec.decoder -> pitch_upsample -> pitch_out_proj`) to get a differentiable 100 Hz f0 prediction!
   - Add `self.pq_head = nn.Linear(d, pq_dim)` with L1 loss weight `2.0`, and condition `pitch_heads` and `MaskedCodeHead` on `[hidden, zq_pred, pq_pred]`.
   - **Why this is huge:** In `v3`, adding continuous `zq_l1` dropped spec WER from `99.5 % -> 45.0 %` because 64-way CE was metric-blind. The 2 pitch books (`2 x 128`) are STILL trained with metric-blind CE! Adding `pq_l1` (and feeding `pq_pred` into `MaskedCodeHead` alongside `zq_pred`) gives the pitch heads and mask head the exact continuous pitch-lattice target.
2. **Synchronized / Block Masking for Temporal Mask Heads:** If temporal context is used in `MaskedCodeHead`, draw the masking ratio $k \sim U\{1\dots 10\}$ **per utterance (or per 25-frame block)** for 50 % of training items so neighboring frames are simultaneously 80–100 % masked during training, matching the inference regime of `refine` and `full-mask`.

---

## 3. Concrete Ablation Matrix

In accordance with project findings (*"In-model ablations after training are invalid... Only retrained A/Bs count; judge on audited WER + name/non-name breakdown + plan f0/level adherence"*), all training ablations use the standard **16-epoch `v21` recipe** on `plans_ctc` (`genshin_full + mlp`, 110,228 train / 400 val, ~2.4 h per run on 1x 5060 Ti) and evaluate on the repaired `plans_ctc_val`.

### Tier 0: Zero-Retrain Diagnostic & Eval Infrastructure (Run Immediately, < 30 min)

| ID | Experiment | What it tests / builds | Success Metric |
| :--- | :--- | :--- | :--- |
| **E0.1** | **Name-Heavy 200-Item Eval Set (`val_names_200`)** | Build a deterministic 200-item subset from the 1,378 val clips containing character names (~250+ name tokens vs. 24 in the 120-item set) and run `v21` (`mean`, `refine`, `full`, `oracle`). | Establish tight Wilson CIs ($\pm 4\%$) on character-name WER and oracle floor on names before running new arms. |
| **E0.2** | **Guidance Adherence Sweep on `v21`** | Run `eval_renderer.py` on `v21` with `--register-shift {-4, -2, 0, +2, +4}`, `--level-shift {-6, -3, 0, +3, +6}`, and an `intensity_rel` ("Delivery") sweep `{-1.5, 0, +1.5}`. | Quantify monotonicity, slope, and cross-talk (does `intensity_rel` only move f0, or does it shift spectral tilt/energy independently of `register_st`?). |
| **E0.3** | **Boundary Pitch Smoothing (Zero-Shot on `v21`)** | Test cross-word boundary pitch smoothing ($\sigma = 2$ subframes at word junctions) on `plans_ctc_val` (`Fischl 01814` and full 120-item set) with frozen `v21`. | Check if smoothing the +7.4 st plan step removes the decoded pitch wobble without hurting `plan_vs_gen` f0 correlation. |

---

### Tier 1: High-Leverage Architecture Ablations (16 Epochs Each, Paired Bootstrap vs. `v21`)

Every arm below changes **one** factor from `v21` (`checkpoints/renderer_v21_repair`).

| Arm | Flag / Change vs. `v21` | Hypothesis | Primary Metrics to Watch |
| :--- | :--- | :--- | :--- |
| **`v25_pq`** | **`--pq-aux` (Continuous Pitch Latent `pq_l1` + `pq_pred` in Mask Cond)** | Just as `zq_l1` solved metric-blindness for the 8 spec books, regressing the stage-1 pitch codec's continuous latent $p_q = E^p_0[c_0] + E^p_1[c_1]$ (and passing `pq_pred.detach()` into `pitch_heads` & `MaskedCodeHead`) eliminates multi-semitone pitch-code outliers and word-boundary f0 wobbles. | `plan_vs_gen` f0 corr ($>0.93$), offset-removed cents error ($<80\text{ c}$), Paimon/Fischl WER. |
| **`v26_subframe`** | **`--subframe-pool` (100 Hz Features + Order-Aware 4:1 Pool + Intra-Token Progress)** | Preserving 100 Hz subframe order across the 4:1 pool and feeding 100 Hz pitch/voicing + intra-token progress `[0, 1]` fixes consonant transitions in short ($<60\text{ ms}$) slots and vowel drones in long ($>250\text{ ms}$) tokens. | Paired WER on $<60\text{ ms}$ slots and $\ge 4$-syllable words; `gt_vs_gen` f0 corr. |
| **`v27_atoms`** | **`--compositional-phones` (BPE + Atomic ARPAbet Embedding + Phonetic-Count Duration Prior)** | Sharing atomic ARPAbet phoneme + stress representations across rare and common BPE tokens and stopping punctuation tokens from getting equal duration priors reduces OOV / character-name substitutions. | Character-name WER on `E0.1` (`val_names_200`) and non-name WER on the 120-item set. |
| **`v28_durcond`** | **`--dur-prosody-cond` (Condition `dur_head` on `log_word_dur`, `register_st`, `sid` + Normalized Soft Occupancy)** | Giving `dur_head` the word's duration and speaker lets it stretch vowels in long words while keeping stops constant, and normalized soft occupancy removes magnitude leakage in the straight-through gradient. | Polysyllabic word WER, `val_dur_mae`, and `--dur-jitter` WER penalty. |

---

### Tier 2: Mask-Head & Temporal Decode Ablations (Only If Tier 1 Leaves a Gap Between `mean` and `refine`/`full`)

| Arm | Flag / Change vs. `v21` | Hypothesis | Primary Metrics to Watch |
| :--- | :--- | :--- | :--- |
| **`v29_syncmask`** | **`--mask-temporal` + Correlated Utterance-Level Mask Ratio $k$** | Tests whether `v17`/`v24`'s CE-vs-WER inversion was caused by i.i.d. per-frame masking during training (cheating from unmasked neighbors). Sampling one $k \sim U\{1\dots 10\}$ per clip for 50 % of batches forces temporal layers to operate when neighbors are equally masked. | `full-mask` and `refine` WER vs. `v17` (`27.95 %` pre-CTC) and `v21` (`9.20 %`). |
| **`v30_pitch_first`** | **Coarse-to-Fine / Pitch-First Unmasking Schedule (Eval-Only on `v21` & `v25`)** | In `refine_codes`, unconstrained confidence ranking can unmask fine spec books (books 5–7) before pitch books (0–1) or coarse vowel books (spec 0–1). Testing a structured schedule (step 0: unmask pitch 0–1 + spec 0–1; steps 1–3: unmask spec 2–7) requires **no retraining**. | `full-mask` and `refine` WER, f0 correlation, and seed stability at $T=0.05$. |

---

## 4. Recommended Execution Order

1. **Run Tier 0 (`E0.1` Name-Heavy Eval Subset + `E0.2` Guidance Sweep + `E0.3` Tier-0 Pitch-First Unmasking Schedule):**
   - Takes < 30 minutes total, requires no training, and gives `v21` a statistically powered character-name benchmark (`val_names_200`) plus quantitative adherence curves for the 3 guidance sliders (`register_st`, `word_db`, `intensity_rel`).
2. **Launch `v25_pq` (Continuous Pitch Latent `pq_aux`) and `v26_subframe` (Order-Aware 100 Hz $\to$ 25 Hz Pool + Intra-Token Progress):**
   - These two address the two clearest architectural asymmetries in `GuidedRenderer`:
     - Spec books have a continuous lattice target (`zq_pred`), while pitch books do not (`v25_pq`).
     - Phones and pitch exist at 100 Hz in the plan, but are averaged order-blindly to 25 Hz before the backbone (`v26_subframe`).
3. **Launch `v27_atoms` (Compositional ARPAbet Embeddings + Phonetic Duration Prior):**
   - Specifically targets the 79.2 % character-name error rate and punctuation duration theft, evaluated on both the standard 120-item set and the new 200-item name set.
4. **Combine Winning Arms into `v28`:**
   - Merge only the arms whose paired bootstrap 95 % CI on the 120-item set + 200-item name set is positive (or improves f0 adherence by $>15\text{ cents}$ at neutral WER).
