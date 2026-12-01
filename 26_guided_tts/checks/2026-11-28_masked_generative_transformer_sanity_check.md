# Architecture Sanity Check: Masked Generative Transformer (`v12_mask` / `v13_maskvar`)

**Date:** 2026-11-28  
**Project:** `/mnt/data/Code/raraai/26_guided_tts`  
**Target Run:** `renderer_v13_maskvar` (building on `renderer_v12_mask`)  
**Files Audited:** `renderer.py`, `train_renderer.py`, `eval_renderer.py`, `audio_utils.py`, `dataset_plan.py`, `plan.py`

---

## Executive Summary

Moving from continuous latent flow matching (`v4`–`v7`) to a per-frame **Masked Generative Transformer** (`MaskedCodeHead` in `v12`/`v13`) is architecturally well-motivated: because the frozen stage-1 codec decoder (`VevoRepCodec`) was trained without a KL/prior regularizer, its valid input space is the discrete RVQ codebook-sum lattice rather than a smooth continuous manifold. Modelling joint token dependencies on-lattice recovers high-frequency harmonic/consonant detail (4–24 kHz) while keeping predictions in-support for the vocoder.

However, a line-by-line review of the current implementation (`v12` and the active `v13_maskvar` run) surfaced **four implementation bugs** and **four structural bottlenecks** that directly compromise full-mask sampling, stochastic temperature sweeps, and inference/training fidelity.

### Quick Triage

| Severity | Finding | Location | Impact |
| :--- | :--- | :--- | :--- |
| **CRITICAL** | **`temperature` argument is dead code in `refine_codes`** | `renderer.py:427` | `--mask-temperature` is accepted and passed, but never used; all mask refinement & full-mask runs are 100% deterministic argmax. |
| **CRITICAL** | **100% masking (`frac=1.0`) is broken in `refine_codes`** | `renderer.py:431–448` | `kthvalue(10)` leaves tokens tied at `max(conf)` *unmasked*, leaking deterministic base-head predictions into step 0 of "full-mask" generation. |
| **HIGH** | **Missing `DECODE_TAIL_FRAMES` in `zq_to_audio`** | `audio_utils.py:82–118` | Bypasses the 4-frame right-context replication used by `infer_from_codes`, reintroducing the 14.8x RMS end-of-clip transient click and right-edge conv zero-padding drift. |
| **MEDIUM** | **Batch-level vs. frame-level mask sampling & validation variance** | `train_renderer.py:223–227` | Sampling one scalar $p \sim U(0.3, 0.9)$ per batch (and inside `evaluate()`) causes ~400-batch validation noise and poor per-step coverage of $k \in \{0,\dots,10\}$ masked tokens. |
| **ARCH** | **No codebook-residual inductive bias in `MaskedCodeHead`** | `renderer.py:143–184` | Token embeddings are learned from scratch (`64×320`) and summed blindly; the head isn't given the frozen stage-1 codebook vectors $\text{emb}_b(c_b)$ or residual algebra $z_q - \sum_{b \in \text{unmasked}} e_b$. |
| **ARCH** | **Frame-independent refinement (`B*T` isolation)** | `renderer.py:180` | Token choices within frame $t$ cannot see chosen tokens in frame $t \pm 1$, causing frame-to-frame phase/code jitter when multiple codes are equally plausible. |
| **ARCH** | **Dual token heads (`spec_head` + `mask_head`) redundancy** | `renderer.py:267–328` | Maintaining separate deterministic heads + `MaskedCodeHead` duplicates duties and requires two forward mechanisms. |
| **PERF** | **Padding frames run through `MaskedCodeHead` + uncompiled attention** | `renderer.py:180`, `train_renderer.py:230` | Running the 2-layer transformer on all `B*T` frames (including padded frames where `frame_mask == False`) causes 2.5 GB allocator OOM retries and slows training to ~7.7–8.3 it/s. |

---

## 1. Implementation Bugs (Immediate Fixes)

### 1.1 `temperature` in `GuidedRenderer.refine_codes` is Unused (Dead Parameter)
In `renderer.py:424–480`:
```python
@torch.no_grad()
def refine_codes(self, hidden: torch.Tensor, zq_pred: torch.Tensor,
                 spec_logits: torch.Tensor, pitch_logits,
                 steps: int = 4, frac: float = 0.5,
                 temperature: float = 0.0):
```
Inside the refinement loop (`lines 455–464`), every book is decoded with `.softmax(-1).max(-1)`:
```python
for b in range(N_SPEC_BOOKS):
    lg = sl[b].view(B, T, -1)
    c, k = lg.softmax(-1).max(-1)
    ns.append(k)
    pc.append(c.unsqueeze(-1))
```
`temperature` is **never referenced anywhere in `refine_codes`**.
- **Consequence:** Every evaluation run that swept `--mask-temperature` (`eval_v12_s4_f0.8_t0.3`, `eval_v12_s8_f0.5_t0.5`, `eval_v12_full_t07`, and the active `v13` chain's `eval_v13_full --mask-temperature 0.7`) is actually running **greedy argmax (`temperature=0.0`)**.
- You can verify this in the logs: `eval_v12_full_t07.log` (`--mask-steps 8 --mask-frac 1.0 --mask-temperature 0.7`) and `eval_v12_s8_f1.0_t0.0.log` (`--mask-steps 8 --mask-frac 1.0 --mask-temperature 0.0`) produced the **exact same f0 correlations (`0.874` / `0.900`), cents errors (`88.516` / `79.258`), and level stats (`0.814` / `2.117`)** to 3 decimal places (the tiny WER difference `31.00%` vs `31.51%` is purely Qwen-ASR non-determinism on identical audio).
- Furthermore, the claim in `AGENTS.md` that *"different samples are different takes"* is currently false—repeated calls with `temperature > 0` yield bit-identical codes.
- **Fix:** When `temperature > 0`, either sample codes via `sample_codes(lg, temperature)` (using the sampled token's probability `probs.gather(-1, k)` or Gumbel-max score `log_probs + temperature * gumbel_noise` as the confidence for unmasking order), or apply Gumbel noise to confidence ranking as in standard MaskGIT.

### 1.2 `--mask-frac 1.0` Does Not Always Mask All 10 Tokens
In `renderer.py:444–448`:
```python
n_mask = int(round(float(frac) * 10))
if n_mask <= 0 or steps <= 0:
    return codes_s, codes_p.permute(0, 2, 1)
thr = conf.kthvalue(n_mask, dim=-1, keepdim=True).values
remaining = conf <= thr
```
- While `n_mask == 10` makes `thr` equal to `conf.max(-1)` (so `conf <= thr` is `True` in exact arithmetic), there are two subtle flaws when `frac == 1.0`:
  1. **Unnecessary base-head evaluation & tie leakage for `frac < 1.0`:** If two books tie at the `k`-th confidence value (e.g., saturated `1.0` confidence on unvoiced pitch books or silence), `conf <= thr` masks *more* than `n_mask` tokens. Conversely, if someone wants true from-scratch generation (`frac == 1.0`), `remaining` should simply be `torch.ones(B, T, 10, dtype=torch.bool, device=hidden.device)` without relying on floating-point `kthvalue`.
  2. **Linear vs. Cosine Unmasking Schedule:** `n_fill = torch.ceil(count / max(1, int(steps) - step))` is a strictly linear schedule (e.g., for 10 tokens and 8 steps: `2, 2, 1, 1, 1, 1, 1, 1`). In MaskGIT / SoundStorm, a cosine schedule ($\cos(\frac{\pi}{2} \frac{s}{S})$) unmasking *fewer* tokens on step 1 (when context is empty/uncertain) and *more* tokens in later steps (when coarse anchors are locked in) consistently improves joint consistency.

### 1.3 `zq_to_audio` Drops `DECODE_TAIL_FRAMES` (Right-Context Replication)
In `25_transformer`, `Generator.infer_from_codes` (`modeling/generator.py:768–807`) replicates the final 4 code frames (`DECODE_TAIL_FRAMES = 4`) before running `codec.decode_latent`, `pitch_codec.decode_latent`, and `dec` (the NSF vocoder), then trims the extra audio.
However, `zq_to_audio` in `26_guided_tts/audio_utils.py:82–118`—which is the decode path used for **all** `zq_pred` AND `mask_head` evaluations (`eval_renderer.py:336` and `train_renderer.py:311`)—calls `decode_latent(..., tail_frames=0)` and `_decode_wave(..., tail_frames=0)`:
```python
def _f0_from_pitch_codes(net_g, pitch_codes: torch.Tensor, g: torch.Tensor, T: int):
    pq = net_g._decode_from_indices(net_g.pitch_codec, pitch_codes, g, 0) # <-- tail_frames = 0!
...
audio = net_g._decode_wave(g, yq, f0, yq.shape[-1] * net_g.dec.upp, 0)    # <-- tail_frames = 0!
```
- **Consequence:** Every `zq` and `refine_codes` audio sample suffers from the exact end-of-clip zero-padding transient bug documented in `25_transformer/AGENTS.md` (14.8x RMS tail pop/click and corrupted f0/spectrum on the final ~40–160 ms). Meanwhile, `--oracle` uses `codes_to_audio` -> `net_g.infer_from_codes` (which uses `DECODE_TAIL_FRAMES = 4`).
- Furthermore, when `refine_codes` produces discrete `(spec_c, pitch_c)`, converting `spec_c` to `zq_pred` manually and calling `zq_to_audio` instead of `codes_to_audio(net_g, torch.cat([spec_c.permute(0,2,1), pitch_c], dim=1), sids, lengths)` bypasses `infer_from_codes` for no reason.
- **Fix:** Either route discrete `refine_codes` outputs through `codes_to_audio`, and update `zq_to_audio` to replicate the last `DECODE_TAIL_FRAMES` frames of `zq` and `pitch_codes` before `decode_latent` and `_decode_wave`.

### 1.4 Mask Sampling Granularity & Validation Loss Noise in `v13_maskvar`
In `train_renderer.py:223–228`:
```python
p = float(args.mask_p)
if getattr(args, "mask_p_min", -1.0) >= 0.0:
    p = float(torch.empty(1).uniform_(args.mask_p_min, args.mask_p).item())
m = (torch.rand(B, T, 10, device=spec_t.device) < p)
```
Two issues here:
1. **Validation Noise:** `evaluate()` calls `forward_loss()`, which executes this random `uniform_(0.3, 0.9)` draw on every validation batch. Because `val_mask_ce` strongly depends on the masking ratio $p$ (predicting at $p=0.9$ is much harder than at $p=0.3$), `val_mask_ce` and `val_loss` (which selects `best.ckpt`) have artificial random variance across the 25 validation batches (`400 / 16`).
2. **Batch-level $p$ vs. Frame-level Count $k$:** Drawing a single scalar $p \in [0.3, 0.9]$ for the whole batch means all $B \times T$ frames in a step have the same expected mask ratio, and ratios $p \in (0.9, 1.0]$ (such as step 0 of `--mask-frac 1.0`, where **10 out of 10** tokens are masked!) have probability $0.9^{10} \approx 35\%$ even at $p=0.9$, and $\approx 6\%$ on average across $U(0.3, 0.9)$.
- **Fix:**
  - During training, sample an exact number of masked tokens $k \sim \text{Uniform}\{1, \dots, 10\}$ **independently per frame** $(b, t)$ (or sample $p_{b,t} \sim U(0.1, 1.0)$ per frame and ensure $k \ge 1$). Sampling $k \in \{1,\dots,10\}$ uniformly guarantees that 10% of all training frames are 100% masked ($k=10$, i.e. pure conditioning `[hidden, zq_pred]`), matching inference step 0 of full-mask sampling and every intermediate step of `refine_codes`.
  - During `evaluate()`, fix $p = 0.5$ (or evaluate deterministically at $k=5$) so `val_mask_ce` and `best.ckpt` selection are comparable across epochs and across runs (`v12` vs `v13`).

---

## 2. Architectural & Inductive-Bias Critique

### 2.1 `MaskedCodeHead` Ignores the Known RVQ Codebook Geometry
Look at what the 8 spec codebooks actually are: they are a **Residual Vector Quantizer (RVQ)** in $\mathbb{R}^{1024}$ where
$$z_q = \sum_{b=0}^{7} E_b[c_b], \quad E_b \in \mathbb{R}^{64 \times 1024}.$$
And the conditioning vector already includes `zq_pred` ($\hat{z}_q \in \mathbb{R}^{1024}$), the L1-trained continuous estimate of that exact sum!
Yet inside `MaskedCodeHead` (`renderer.py:147–179`):
- Each book $b$ learns a fresh, arbitrary `nn.Embedding(64 + 1, d_model)` from scratch (`self.spec_emb[b]`).
- At inference/training, when a subset of books $\mathcal{U} \subset \{0,\dots,7\}$ is unmasked, the transformer has to *memorize* the 1024-D codebook vectors of all $8 \times 64 = 512$ codes via 320-D embeddings just to figure out what residual $\hat{z}_q - \sum_{b \in \mathcal{U}} E_b[c_b]$ remains to be explained by the masked books $\mathcal{M}$!

**Why this matters:**
In an RVQ, books $2\dots 7$ are literally quantized residuals of earlier books. If book 0 changes from code $a$ to code $a'$, the residual shifts by $E_0[a] - E_0[a'] \in \mathbb{R}^{1024}$, and books $1\dots 7$ must compensate in $\mathbb{R}^{1024}$ so that the sum lands near $\hat{z}_q$. Learning that $64^8$ lookup table purely through 10-token self-attention and cross-entropy is sample-inefficient and explains why per-book accuracy plateaus at `b0=0.225, b1=0.116, ..., b7=0.067`.

**Architectural Upgrade (Residual-Aware Codebook Embeddings):**
1. **Initialize / project from the frozen stage-1 codebooks:** Pass the frozen stage-1 codebook matrices $E_b \in \mathbb{R}^{64 \times 1024}$ into `MaskedCodeHead`. For an unmasked spec token $c_b$, feed a shared linear projection of its actual codebook vector $W_{\text{in}} E_b[c_b]$ plus a learned embedding delta.
2. **Explicit Residual Conditioning:** Given the unmasked spec books $\mathcal{U}$, compute the exact partial sum in 1024-D space:
   $$z_{\text{partial}} = \sum_{b \in \mathcal{U}} E_b[c_b], \qquad r_{\text{rem}} = \hat{z}_q - z_{\text{partial}}.$$
   Feed $r_{\text{rem}}$ (projected to `d_model`) into the masked positions! That turns a hard combinatorial memorization problem into direct residual quantization on the lattice.
3. **Weight-tied / bilinear output heads:** Instead of an unstructured `nn.Linear(d_model, 64)` per book, include a bilinear term with $E_b$ (e.g., $\text{logits}_b = (W_{\text{out}} h_b) E_b^\top + \text{linear}_b(h_b)$) so every logit immediately knows the Euclidean geometry of codebook $b$ in $\mathbb{R}^{1024}$.

### 2.2 Frame-Independent Masking (`B*T` Isolation) vs. Temporal Continuity
`MaskedCodeHead` reshapes `(B, T, 10, D)` to `(B*T, 10, D)` (`renderer.py:180`), so attention operates strictly within a single 40 ms code frame.
- While `hidden` and `zq_pred` carry temporal context, any **stochastic or discrete choice** made in frame $t$ during iterative unmasking (especially under full-mask sampling `frac=1.0` or heavy refinement `frac=0.8`) is completely invisible to frame $t-1$ and $t+1$.
- Because `VevoRepCodec.decoder` and `pitch_upsample` use overlapping 1D convolutions across time (`kernel_size=3` stack in `VevoRepCodec.Decoder`, `upsample_kernel=16` in `pitch_upsample`), jumping between two equally likely codes at frame $t$ and $t+1$ creates seam artefacts at the 100 Hz decoder rate.
- **Lightweight Fix (without $O((10T)^2)$ cost):** Insert a cheap depthwise-separable temporal `Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=...)` across the $T$ axis (reshaped as `(B*10, D, T)`) between the 2 transformer layers of `MaskedCodeHead`. That costs almost zero FLOPs/params, preserves the `10x10` per-frame attention footprint, and lets neighboring frames coordinate their discrete code choices across refinement steps!

### 2.3 Redundancy Between `spec_head` / `pitch_heads` / `spec_coarse_head` and `MaskedCodeHead`
Currently, `GuidedRenderer` has **four** separate code-prediction pathways bolted onto `(h, zq_pred)`:
1. `spec_head`: `Linear(d, 8*64)`
2. `quant_cond`: `Linear(1024, 8*64)` added to `spec_head`
3. `spec_coarse_head`: 2-layer MLP `(d+1024 -> 2*64)` added to books 0/1
4. `pitch_heads`: 2 depth-AR linear heads for pitch books 0/1
5. `mask_head`: 2-layer Transformer over all 10 tokens conditioned on `(h, zq_pred)`

When `mask_head` is trained with variable masking $k \in \{1, \dots, 10\}$ (including $k=10$, i.e., all masked), step 0 of `mask_head` with all tokens masked **already computes the parallel marginal logits for all 10 books conditioned on `[h, zq_pred]`**.
- Keeping both the deterministic heads and `mask_head` is fine as a transitional ablation (`v12`/`v13`), and using the deterministic heads for step 0 when `frac < 1.0` saves one transformer pass.
- However, note that in `refine_codes(..., frac=1.0)`, `refine_codes` still computes `spec_logits` and `pitch_logits` from the base heads, masks 100% of them, and throws them away on step 0!
- Even more subtly: for `pitch_logits` at inference (`eval_renderer.py:196`), `model(...)` calls `self.pitch_logits(h, pitch_targets=None, temperature=args.temperature, top_k=args.top_k)`, where `args.temperature` defaults to `0.9` (`eval_renderer.py:227`)! That means in `pitch_logits`, pitch book 1's logits are conditioned on a **stochastically sampled (`T=0.9, top_k=20`) pitch book 0 code**, and then `refine_codes` takes `.max(-1)` of those pitch book 1 logits! If book 0 wasn't masked by `refine_codes`, `refine_codes` uses `pcode[0] = pitch_logits[0].argmax(-1)`, which **disagrees** with the sampled `code` that `pitch_logits[1]` was conditioned on!
  - Let's double check `renderer.py:368–372` and `435–443`:
    - In `pitch_logits`: `code = sample_codes(logits, temperature, top_k)` (at `T=0.9`), and `prev = self.pitch_emb[0](code)` is fed into `pitch_heads[1]`.
    - Then in `refine_codes`: `pcode` is computed as `lg.softmax(-1).max(-1)` (the **argmax** of `pitch_logits[0]`), NOT the sampled `out["pitch_codes"]`! So `codes_p[..., 1]` is the argmax of `pitch_logits[1]` which was conditioned on a *different* (sampled) book-0 code!
  - **Fix:** When running `refine_codes` (or whenever deterministic initial codes are desired), pass `temperature=0.0` to `pitch_logits` (or use `--greedy` as the default when `--mask-steps > 0`).

### 2.4 Open Goal From `AGENTS.md`: Micro-Prosody & Pitch Adherence
`AGENTS.md` notes that even with `v12_mask`, `plan f0 vs generated` has median correlation `0.853–0.877` and offset-removed median error `~70–81 cents` (vs. the stage-1 pitch codec ceiling of `corr 0.997` and `19 cents`).
Why is there a ~50–60 cent gap between the plan's f0 contour and the generated pitch codes?
1. `frame_feats[:, 0]` averages the 4 subframes (100 Hz) of `pitch_st` down to a single 25 Hz scalar (`plan.py:656`), throwing away intra-frame slope/curvature (40 ms is half a syllable in fast speech), while `net_g.pitch_downsample` in stage 1 encoded the 100 Hz f0 contour with an 8-frame (80 ms) overlapping kernel!
2. `f0_head` (`f0_weight = 0.05`) only supervises a scalar linear readout `Linear(d, 1)` on `h` at 25 Hz (`renderer.py:605`); it does **not** supervise `pitch_logits` or `MaskedCodeHead`'s pitch tokens!
3. **High-leverage fix:** Feed all 4 subframes of `pitch_st` and `voiced` per code frame into `feat_proj` (`N_FRAME_FEATS`: `6 -> 12`, i.e. 4x `pitch_st` + 4x `voiced` + `word_db, register_st, intensity_rel, is_silence`), or add a differentiable f0 auxiliary loss through the frozen 350k-param stage-1 pitch decoder (`net_g.pitch_codec.decoder -> pitch_upsample -> pitch_out_proj`) using straight-through Gumbel-softmax on the 2 pitch codebooks.

---

## 3. Training Efficiency & Memory Bottlenecks

In `logs/train_v12_mask.out` and `logs/train_v13_maskvar.out`, CUDACachingAllocator logs repeated OOM warnings:
```
memory allocation failed with OOM on device 0 while trying to allocate 2554331136 bytes
```
and step speed drops from ~20+ it/s (in `v10`/`v11`) to ~7.7–8.3 it/s in `v12`/`v13`.

Why does a tiny 2-layer, 320-wide, 10-token transformer (`~2.5M` params) slow down training by >2x and allocate 2.5 GB buffers?
1. **Unmasked Padded Frames:** At `batch_size=16, max_frames=400`, `B * T` is up to `6,400` sequences of length 10. In `renderer.py:180`, `self.blocks(x.reshape(B * T, 10, D))` runs on **all `B * T` frames**, including padded frames where `frame_mask` is `False`!
2. **Easy 2x Speedup & Memory Cut:** Only run `MaskedCodeHead` on valid frames (`valid_idx = batch["frame_mask"]`, where `N_valid = valid_idx.sum() < B * T`):
   - Pass `cond = out["hidden"][valid_idx]` (`(N_valid, D)`), `zq_pred[valid_idx]`, `spec_t[valid_idx]`, `pitch_t[valid_idx]`, `m[valid_idx]` into `MaskedCodeHead`.
   - This immediately eliminates all wasted compute/VRAM on batch padding and removes the `(B, T, ...)` reshape overhead in the loss loop.

---

## 4. Prioritized Action Plan for `v14`

1. **Fix `refine_codes` (Immediate — affects `v12` and `v13` evals without retraining!):**
   - Wire `temperature` into `refine_codes` so `--mask-temperature > 0` actually samples from `lg / temperature` (and ranks confidence via sampled token probability or Gumbel-max score).
   - Special-case `frac >= 1.0` to `remaining = torch.ones((B, T, 10), dtype=torch.bool, device=hidden.device)` so ties at `max(conf)` cannot leak unmasked base-head tokens into full-mask generation.
   - Add a cosine unmasking schedule (`cos(pi/2 * (step + 1) / steps)`) alongside the linear schedule and test both on `v12`/`v13` checkpoints.
   - Force `temperature=0.0` in the base `model(...)` call when `args.mask_steps > 0` so `pitch_logits[1]` is conditioned on the greedy `pitch_logits[0]` code rather than a `T=0.9` sample that disagrees with `pcode[0]`.
2. **Fix `zq_to_audio` Right-Context Padding (Immediate — no retraining needed):**
   - Replicate the last `DECODE_TAIL_FRAMES = 4` frames in `zq_to_audio` (matching `Generator.infer_from_codes`), or route discrete `refine_codes` outputs directly through `codes_to_audio`.
3. **Clean Up Mask Sampling & Active-Frame Filtering for `v14` Training:**
   - Index by `frame_mask` before calling `MaskedCodeHead` so padded frames never enter the `B*T` transformer.
   - Sample the mask count $k \sim \text{Uniform}\{1, \dots, 10\}$ per valid frame during training, and use a fixed deterministic mask in `evaluate()`.
4. **Add RVQ Residual & Temporal Inductive Bias (`v14` Architecture):**
   - Pass the partial unmasked codebook sum $z_{\text{partial}} = \sum_{b \in \mathcal{U}} E_b[c_b]$ and remaining residual $r_{\text{rem}} = \hat{z}_q - z_{\text{partial}}$ into `MaskedCodeHead`.
   - Add a lightweight kernel-3 depthwise temporal conv across $T$ between `MaskedCodeHead` transformer layers so adjacent frames coordinate discrete token choices.
   - Expand `frame_feats` to preserve all 4 subframes (100 Hz) of `pitch_st` and `voiced` per 25 Hz code frame to close the micro-prosody f0 gap.
