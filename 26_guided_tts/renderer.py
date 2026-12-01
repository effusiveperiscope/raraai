"""Non-autoregressive plan renderer: phones + plan -> stage-1 RVQ codes.

    phone ids ──encoder──┐
                          expand at 100 Hz (weighted phone mixture)
    phone durations ──────┘                    │
    per-frame plan features (pitch, level, …) ─┼─→ dilated conv decoder
    speaker id ────────────────────────────────┘        │
                                                       ├─ 8 parallel spec heads (64-way)
                                                       ├─ 2 depth-AR pitch heads (128-way)
                                                       └─ optional f0 regression head

No time-autoregression and no EOS: the output length **is** ``T``, the plan's
code-frame count.  The phone expansion runs at 100 Hz (four subframes per code
frame) and is pooled 4:1, so a 40 ms word with three phones still contributes
all three phones instead of yielding zero-length frames.

The codebook head split is measured, not assumed (see AGENTS.md §3): spec books
are close to independent within a frame (~0.4 bits of conditional saving each),
so they are parallel; the two pitch books save 1.23 of ~6 bits, so book 1 sees
book 0 through a small teacher-forced/sampled step.

This module is *model only*.  The training script owns the optimiser, schedule
and checkpointing; ``renderer_loss`` is shared so the val loop cannot drift.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

#: Matches the corpus: 8 spec books of 64, 2 pitch books of 128.
N_SPEC_BOOKS = 8
SPEC_SIZE = 64
N_PITCH_BOOKS = 2
PITCH_SIZE = 128
#: Per-code-frame plan feature vector (order matches ``plan.FRAME_FEATURES``).
N_FRAME_FEATS = 6


class ConvBlock(nn.Module):
    """Residual dilated conv + LayerNorm; mask is applied after the residual."""

    def __init__(self, channels: int, kernel: int = 5, dilation: int = 1,
                 dropout: float = 0.1):
        super().__init__()
        pad = dilation * (kernel // 2)
        self.conv = nn.Conv1d(channels, channels, kernel, padding=pad,
                              dilation=dilation)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        y = self.norm(x + self.drop(F.gelu(y)))
        return y * mask.unsqueeze(-1).to(y.dtype)


def _sinusoidal(length: int, dim: int, device) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32)
                    * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def sample_codes(logits: torch.Tensor, temperature: float = 1.0,
                 top_k: int = 0) -> torch.Tensor:
    """``(..., V)`` logits -> ``(...)`` codes; temperature 0 = argmax."""
    if temperature <= 0:
        return logits.argmax(-1)
    x = logits / float(temperature)
    if top_k and top_k < x.shape[-1]:
        kth = torch.topk(x, top_k, dim=-1).values[..., -1, None]
        x = x.masked_fill(x < kth, float("-inf"))
    flat = x.reshape(-1, x.shape[-1])
    return torch.multinomial(F.softmax(flat, -1), 1).view(x.shape[:-1])


def time_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Times in ``[0, 1]`` ``(...)`` -> Fourier features ``(..., dim)``."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0)
                      * torch.arange(half, device=t.device) / max(1, half))
    a = t.unsqueeze(-1) * freqs * (2.0 * math.pi)
    return torch.cat([a.sin(), a.cos()], dim=-1)


class ZQFlow(nn.Module):
    """Conditional flow matching from noise to the *residual* of ``zq``.

    The deterministic ``zq`` head is trained with L1, i.e. it predicts a
    conditional median, so its output has only ~0.35x the true per-dimension
    std and ~0.38x the frame-to-frame change (measured on v3).  That smoothed
    latent is why the vocoder sounds detailed-but-dull.  This head models
    ``p(zq - zq_pred | hidden, zq_pred)``: trained by flow matching on
    ``x_t = (1-t) eps + t r`` and sampled with a few Euler steps.  The residual
    is low-rank (top-8 PCs ~87 % of its variance), so a small head suffices.
    """

    def __init__(self, cond_dim: int, zq_dim: int = 1024,
                 width: int = 384, layers: int = 3, t_dim: int = 128):
        super().__init__()
        self.t_dim = int(t_dim)
        self.inp = nn.Linear(int(zq_dim) + int(cond_dim), int(width))
        self.t_mlp = nn.Sequential(
            nn.Linear(self.t_dim, width), nn.SiLU(), nn.Linear(width, 2 * width))
        self.convs = nn.ModuleList([
            nn.Conv1d(width, width, 3, padding=1) for _ in range(int(layers))])
        self.norms = nn.ModuleList([
            nn.LayerNorm(width) for _ in range(int(layers))])
        self.out = nn.Conv1d(width, int(zq_dim), 1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor,
                cond: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``(B,T,zq)`` sample, ``(B,T)`` times, ``(B,T,cond)`` -> velocity."""
        h = self.inp(torch.cat([x_t, cond], dim=-1))
        scale, shift = self.t_mlp(time_embed(t, self.t_dim)).chunk(2, dim=-1)
        h = h * (1.0 + scale) + shift
        for conv, norm in zip(self.convs, self.norms):
            y = conv(h.transpose(1, 2)).transpose(1, 2)
            h = norm(h + F.silu(y))
        v = self.out(h.transpose(1, 2)).transpose(1, 2)
        return v * mask.unsqueeze(-1).to(v.dtype)


def valid_frame_neighbors(frame_mask: torch.Tensor):
    """``(prev, next)`` row indices over the *valid-frame* flattening.

    ``frame_mask (B, T)``; the caller flattens ``(B*T)`` and keeps valid rows,
    so neighbour indices must stay inside one item (no cross-item mixing).
    """
    dev = frame_mask.device
    lengths = frame_mask.sum(1)
    n = int(lengths.sum())
    item = torch.repeat_interleave(torch.arange(frame_mask.shape[0],
                                                device=dev), lengths)
    ar = torch.arange(n, device=dev)
    same_prev = torch.zeros(n, dtype=torch.bool, device=dev)
    same_next = torch.zeros(n, dtype=torch.bool, device=dev)
    if n > 1:
        same_prev[1:] = item[1:] == item[:-1]
        same_next[:-1] = item[:-1] == item[1:]
    prev = torch.where(same_prev, (ar - 1).clamp_min(0), ar)
    nxt = torch.where(same_next, (ar + 1).clamp_max(n - 1), ar)
    return prev, nxt


def dense_frame_neighbors(lengths, T: int, device=None):
    """``(prev, next)`` row indices over a dense ``(B, T)`` flattening.

    Clamped to the item's own valid length, so the conv never sees padding or
    another item.
    """
    if torch.is_tensor(lengths):
        dev = lengths.device
        L = lengths.view(-1, 1)
        B = int(lengths.numel())
    else:
        dev = device or "cpu"
        L = torch.as_tensor(list(lengths)).view(-1, 1)
        B = int(L.numel())
    rows = torch.arange(B, device=dev).view(B, 1)
    cols = torch.arange(T, device=dev).view(1, T)
    flat = rows * T + cols
    L = L.to(dev)
    prev = torch.where((cols == 0) | (cols - 1 >= L), flat, flat - 1)
    nxt = torch.where(cols + 1 >= L, flat, flat + 1)
    nxt = torch.where(cols >= L, flat, nxt)
    return prev.reshape(-1), nxt.reshape(-1)


class TemporalContext(nn.Module):
    """Frame-level temporal context for the masked code head.

    The 10 code tokens are first pooled by a learned attention query (not a
    plain mean): book embeddings live in separate tables and have different
    norms, so an unweighted mean lets the shared condition dominate.  The
    pooled frame summaries then run through a small transformer over the frame
    axis and are added back to every token.  The output projection is
    zero-initialised, so the module starts exactly at the per-frame behaviour.
    """

    def __init__(self, d_model: int, layers: int = 2, nhead: int = 8):
        super().__init__()
        self.d_model = int(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.query = nn.Parameter(torch.randn(d_model) * 0.02)
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model, nhead, dim_feedforward=2 * d_model, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True),
            num_layers=int(layers), enable_nested_tensor=False)
        self.out = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor):
        """``x (N,10,d)`` for the valid frames, ``frame_mask (B,T)``."""
        if x.shape[0] != int(frame_mask.sum()):
            raise ValueError("temporal context needs frame_mask matching x")
        B, T = frame_mask.shape
        xn = self.norm(x)
        scores = (self.key(xn) @ self.query) / math.sqrt(self.d_model)
        weights = scores.softmax(dim=1)
        summary = (weights.unsqueeze(-1) * self.value(xn)).sum(dim=1)
        dense = x.new_zeros(B, T, self.d_model)
        dense[frame_mask] = summary
        dense = dense + _sinusoidal(T, self.d_model, dense.device)
        ctx = self.blocks(dense, src_key_padding_mask=~frame_mask)
        ctx = self.out(ctx) * frame_mask.unsqueeze(-1).to(x.dtype)
        return ctx[frame_mask]


class MaskedCodeHead(nn.Module):
    """Masked generative head over the 10 code tokens of one frame.

    Frames are independent here on purpose: the backbone hidden already carries
    temporal context, and 10 tokens/frame keeps the transformer tiny.  Each
    token has its own embedding and output head (spec 8x64, pitch 2x128); a
    shared type embedding marks which book it is.  Condition is
    ``[hidden, zq_pred]`` per frame (plus the RVQ partial-sum residual when
    ``mask_residual`` is set).  Trained with random masking + CE; at
    inference it refines the low-confidence deterministic codes by iteratively
    filling masked tokens (MaskGIT-style, all frames in parallel).
    """

    def __init__(self, cond_dim: int, d_model: int = 384, layers: int = 2,
                 nhead: int = 8, temporal: bool = False,
                 temporal_attn: bool = False):
        super().__init__()
        self.d_model = int(d_model)
        self.cond = nn.Linear(int(cond_dim), int(d_model))
        self.spec_emb = nn.ModuleList([
            nn.Embedding(SPEC_SIZE + 1, d_model) for _ in range(N_SPEC_BOOKS)])
        self.pitch_emb = nn.ModuleList([
            nn.Embedding(PITCH_SIZE + 1, d_model) for _ in range(N_PITCH_BOOKS)])
        self.type_emb = nn.Parameter(torch.zeros(
            N_SPEC_BOOKS + N_PITCH_BOOKS, d_model))
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model, nhead, dim_feedforward=2 * d_model, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True),
            num_layers=int(layers), enable_nested_tensor=False)
        # Depthwise temporal conv across frames between the transformer
        # layers: 3*d_model params, receptive field +2 frames per layer.  The
        # frame attention is diffuse (H/log N 0.928), so this adds the local
        # coordination it cannot.  Zero-init -> identity, i.e. the model
        # starts exactly at the non-temporal behaviour.
        self.temporal = bool(temporal)
        if self.temporal:
            self.conv_w = nn.Parameter(torch.zeros(3, d_model))
            self.conv_b = nn.Parameter(torch.zeros(d_model))
        # Global frame-axis context (v24).  Frames are otherwise independent;
        # this is the module that can actually smooth a contour.
        self.temporal_attn = (TemporalContext(d_model, layers=2, nhead=nhead)
                              if temporal_attn else None)
        self.out_norm = nn.LayerNorm(d_model)
        self.spec_out = nn.ModuleList([
            nn.Linear(d_model, SPEC_SIZE) for _ in range(N_SPEC_BOOKS)])
        self.pitch_out = nn.ModuleList([
            nn.Linear(d_model, PITCH_SIZE) for _ in range(N_PITCH_BOOKS)])

    def _temporal(self, x: torch.Tensor, prev: torch.Tensor,
                  nxt: torch.Tensor) -> torch.Tensor:
        """Depthwise k=3 conv over the frame axis for every token slot."""
        xp = x.index_select(0, prev)
        xn = x.index_select(0, nxt)
        return x + (xp * self.conv_w[0] + x * self.conv_w[1]
                    + xn * self.conv_w[2] + self.conv_b)

    def forward(self, cond: torch.Tensor, spec_codes: torch.Tensor,
                pitch_codes: torch.Tensor, mask: torch.Tensor,
                neighbors: tuple[torch.Tensor, torch.Tensor] | None = None,
                frame_mask: torch.Tensor | None = None):
        """``cond (N,C)``, codes ``(N,8)/(N,2)``, mask ``(N,10)``.

        ``neighbors`` = ``(prev_idx, next_idx)`` over the flattened frame rows;
        required for the temporal conv.  Flattened rows must not cross items,
        so callers build them from the item lengths / frame mask.
        """
        base = self.cond(cond)
        toks = []
        for b in range(N_SPEC_BOOKS):
            fill = torch.full_like(spec_codes[..., b], SPEC_SIZE)
            idx = torch.where(mask[..., b], fill, spec_codes[..., b])
            toks.append(self.spec_emb[b](idx) + base)
        for b in range(N_PITCH_BOOKS):
            fill = torch.full_like(pitch_codes[..., b], PITCH_SIZE)
            idx = torch.where(mask[..., N_SPEC_BOOKS + b], fill,
                              pitch_codes[..., b])
            toks.append(self.pitch_emb[b](idx) + base)
        x = torch.stack(toks, dim=1) + self.type_emb
        if self.temporal_attn is not None and frame_mask is not None:
            x = x + self.temporal_attn(x, frame_mask).unsqueeze(1)
        if self.temporal and neighbors is not None:
            prev, nxt = neighbors
            for layer in self.blocks.layers:
                x = layer(x)
                x = self._temporal(x, prev, nxt)
            if self.blocks.norm is not None:
                x = self.blocks.norm(x)
        else:
            x = self.blocks(x)
        x = self.out_norm(x)
        spec = [self.spec_out[b](x[:, b]) for b in range(N_SPEC_BOOKS)]
        pitch = [self.pitch_out[b](x[:, N_SPEC_BOOKS + b])
                 for b in range(N_PITCH_BOOKS)]
        return spec, pitch


class GuidedRenderer(nn.Module):
    """Phones + plan -> ``(8, T)`` spec codes, ``(2, T)`` pitch codes, f0.

    Args:
        vocab: phoneme vocabulary size (g2pen has 1024 ids, 0 = padding).
        num_speakers: rows in the stage-2 speaker embedding table.
        width: hidden channels (384-512 is ~10-18 M params with the default
            depths; 768 with 8+8 blocks is ~40 M).
        phone_layers / frame_layers: conv block counts.
        depth_ar_pitch: book 1 of the pitch codec sees book 0.  Set False for
            the parallel ablation.
        f0_aux: add the (cheap) f0 regression head, supervised to the true
            contour; it steers the hidden for guidance without changing the
            code output path.
    """

    #: The g2pen tokenizer has 1024 ids (max id 1023).
    def __init__(self, vocab: int = 1024, num_speakers: int = 8192,
                 width: int = 512, phone_layers: int = 4,
                 frame_layers: int = 6, kernel: int = 5,
                 dropout: float = 0.1, depth_ar_pitch: bool = True,
                 f0_aux: bool = True, phone_attn_layers: int = 0,
                 frame_attn_layers: int = 0, nhead: int = 8,
                 phone_aux: bool = False, zq_aux: bool = False,
                 zq_dim: int = 1024, flow_aux: bool = False,
                 flow_width: int = 384, flow_layers: int = 3,
                 flow_t_dim: int = 128, flow_target: str = "residual",
                 zq_codebook_sum: bool = False, zq_temp: float = 1.0,
                 zq_quant_cond: bool = False, spec_coarse_head: bool = False,
                 mask_aux: bool = False, mask_width: int = 384,
                 mask_layers: int = 2, mask_nhead: int = 8,
                 mask_residual: bool = False,
                 duration_mix: bool = False, dur_tau: float = 1.0,
                 subframe_progress: bool = False,
                 mask_temporal: bool = False,
                 mask_temporal_attn: bool = False,
                 speaker_film: bool = False,
                 speaker_aux: bool = False,
                 pq_aux: bool = False, pq_dim: int = 128,
                 pq_quant_cond: bool = False):
        super().__init__()
        d = int(width)
        self.depth_ar_pitch = bool(depth_ar_pitch)
        self.f0_aux = bool(f0_aux)
        if (phone_attn_layers or frame_attn_layers) and d % nhead:
            raise ValueError(f"width {d} must be divisible by nhead {nhead}")

        # -- phones -------------------------------------------------------- #
        self.phone_emb = nn.Embedding(vocab, d, padding_idx=0)
        self.phone_blocks = nn.ModuleList([
            ConvBlock(d, kernel, dilation=1 << (i % 3), dropout=dropout)
            for i in range(phone_layers)])
        self.phone_norm = nn.LayerNorm(d)
        # Global phone context: the conv RF is only ~33 phones, which is not a
        # sentence for a long line.  Non-causal, so every phone sees every
        # other phone; this is text context, not an alignment mechanism.
        self.phone_attn = None
        if phone_attn_layers:
            self.phone_attn = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d, nhead, dim_feedforward=4 * d, dropout=dropout,
                    activation="gelu", batch_first=True, norm_first=True),
                num_layers=int(phone_attn_layers),
                enable_nested_tensor=False)
        #: frames with no sounding phone (lead/pause)
        self.silence = nn.Parameter(torch.zeros(d))

        # -- intra-word timing (v16) --------------------------------------- #
        # The plan fixes *word* spans, but the token split inside a word was
        # uniform (`phone_dur = _allocate(4*word_dur, ones)`), which is the
        # measured content bottleneck: <60 ms token slots are 63-88 % WER with
        # a 4 % real-audio floor, and the masked refiner cannot repair it.
        # This head predicts a positive duration per token; the durations are
        # normalised within the word, so the word span stays exact while the
        # internal boundaries move.  Zero-init -> uniform, i.e. it starts at
        # the v14 behaviour and learns to deviate.
        self.duration_mix = bool(duration_mix)
        self.dur_tau = float(dur_tau)
        self.dur_head = None
        if self.duration_mix:
            self.dur_head = nn.Sequential(
                nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
            # Zero-init: logits == log(plan phone_dur), so the model starts
            # exactly at v14's alignment; only the correction learns.
            nn.init.zeros_(self.dur_head[-1].weight)
            nn.init.zeros_(self.dur_head[-1].bias)

        # -- intra-token progress at 100 Hz (v25) --------------------------- #
        # exp_phones pools the 4 subframes of a code frame 4:1 *after* they
        # are mixed, so a frame sees only the mean of its subframes.  A 200 ms+
        # merged token is then constant conditioning for ~5 frames, which the
        # L1 mean can only render as a plateau (the Paimon drone).  Add
        # ``[prog in 0..1, log dur]`` of the *occupant* token to the 100 Hz
        # hidden before the pool.  Zero-init -> bit-identical to the
        # ``duration_mix`` path at step 0.
        self.prog_proj = None
        if subframe_progress:
            if not self.duration_mix:
                raise ValueError("subframe_progress needs duration_mix")
            self.prog_proj = nn.Linear(2, d)
            nn.init.zeros_(self.prog_proj.weight)
            nn.init.zeros_(self.prog_proj.bias)

        # -- frame path ---------------------------------------------------- #
        self.feat_proj = nn.Sequential(
            nn.Linear(N_FRAME_FEATS, d), nn.GELU(), nn.Linear(d, d))
        self.speaker = nn.Embedding(num_speakers, d)
        # Speaker conditioning variants (v22 ablations).  The baseline adds a
        # single speaker vector before the frame norm; zeroing it barely moves
        # the generated timbre, so test a stronger, zero-init FiLM path and an
        # auxiliary speaker-classification objective on the pooled hidden.
        self.speaker_film = None
        if speaker_film:
            self.speaker_film = nn.Linear(d, 2 * d)
            nn.init.zeros_(self.speaker_film.weight)
            nn.init.zeros_(self.speaker_film.bias)
        self.speaker_aux_head = None
        if speaker_aux:
            self.speaker_aux_head = nn.Linear(d, num_speakers)
        self.in_norm = nn.LayerNorm(d)
        self.frame_blocks = nn.ModuleList([
            ConvBlock(d, kernel, dilation=1 << (i % 4), dropout=dropout)
            for i in range(frame_layers)])
        self.out_norm = nn.LayerNorm(d)
        # Global frame context: 73-code-frame conv RF = 2.9 s, so a long clip
        # cannot see its own plan as a whole.  Attention is O(T^2) with T<=400
        # in training; at CPU inference it is still cheaper than the convs.
        self.frame_attn = None
        if frame_attn_layers:
            self.frame_attn = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d, nhead, dim_feedforward=4 * d, dropout=dropout,
                    activation="gelu", batch_first=True, norm_first=True),
                num_layers=int(frame_attn_layers),
                enable_nested_tensor=False)

        # -- heads --------------------------------------------------------- #
        self.spec_head = nn.Linear(d, N_SPEC_BOOKS * SPEC_SIZE)
        # pitch: book 0 from the hidden; book k>0 also sees book k-1's chosen
        # code embedding.  The output length is unchanged (T in, T out).
        self.pitch_heads = nn.ModuleList([
            nn.Linear(d + (d if (depth_ar_pitch and k) else 0), PITCH_SIZE)
            for k in range(N_PITCH_BOOKS)])
        self.pitch_emb = nn.ModuleList([
            nn.Embedding(PITCH_SIZE, d) for _ in range(N_PITCH_BOOKS)])
        self.f0_head = nn.Linear(d, 1) if f0_aux else None
        # Continuous pitch target (v25): the analogue of ``zq_head`` for the 2
        # pitch books.  ``pitch_ce`` is a metric-blind 128-way CE over a
        # *semitones* variable; measured on v21, substituting the true pitch
        # codes costs 71 cents median (p90 150), so a wrong code is expensive.
        # Predict ``E0[c0] + E1[c1]`` under L1 instead.
        self.pq_aux = bool(pq_aux)
        self.pq_dim = int(pq_dim)
        self.pq_head = nn.Linear(d, self.pq_dim) if pq_aux else None
        # v28: feed the continuous pitch estimate back into the pitch logits
        # (the v10 `zq_quant_cond` recipe).  v25 showed the L1 alone is solved
        # in a subspace the pitch *heads* never read (b0 exact accuracy
        # unchanged at 0.336), so the hint is what converts it into codes.
        self.pq_quant_cond = bool(pq_quant_cond and pq_aux)
        self.pq_hint = (nn.Linear(self.pq_dim, N_PITCH_BOOKS * PITCH_SIZE)
                        if self.pq_quant_cond else None)
        if self.pq_hint is not None:
            nn.init.zeros_(self.pq_hint.weight)
            nn.init.zeros_(self.pq_hint.bias)
        self.register_buffer(
            "pitch_codebooks",
            torch.zeros(N_PITCH_BOOKS, PITCH_SIZE, self.pq_dim),
            persistent=False)
        # Content-forcing auxiliary: predict which phone each code frame is
        # rendering.  Without it the code head can ignore the phone path and
        # fit a speaker prior (measured on the first baseline).
        self.phone_aux_head = nn.Linear(d, vocab) if phone_aux else None
        # Continuous target: predict the codec decoder's input directly
        # (zq = sum of codebook embeddings).  The 64-way CE is metric-blind;
        # the vocoder is not (nearest-other code changes log-mel 1.37x less
        # than a random code, and 10% latent noise is nearly inaudible).
        self.zq_head = nn.Linear(d, int(zq_dim)) if zq_aux else None
        self.zq_dim = int(zq_dim)
        # On-manifold output: decode a code sum, never an off-lattice point.
        # The forward value is the hard argmax sum; L1 gradients flow through
        # the softmax (straight-through), so content training still works.
        self.zq_codebook_sum = bool(zq_codebook_sum)
        self.zq_temp = float(zq_temp)
        if self.zq_codebook_sum:
            self.register_buffer(
                "spec_codebooks",
                torch.zeros(N_SPEC_BOOKS, SPEC_SIZE, int(zq_dim)),
                persistent=True)
        # Mean-conditioned quantiser: the spec logits get a zero-initialised
        # hint from the continuous zq estimate, so the code head only has to
        # snap a good continuous answer onto the lattice (CE), not predict
        # 8x64 codes from the plan alone.
        self.quant_cond = None
        if zq_quant_cond:
            if not zq_aux:
                raise ValueError("zq_quant_cond requires zq_aux")
            self.quant_cond = nn.Linear(int(zq_dim),
                                        N_SPEC_BOOKS * SPEC_SIZE)
            nn.init.zeros_(self.quant_cond.weight)
            nn.init.zeros_(self.quant_cond.bias)
        # Books 0/1 carry vowel identity; the per-book diagnostic showed b0
        # alone recovers a quarter of the code-path WER gap.  A dedicated
        # mean-conditioned residual correction targets those two books without
        # changing the detail books (2-7), which are what make consonants crisp.
        self.spec_coarse_head = None
        if spec_coarse_head:
            if not zq_aux:
                raise ValueError("spec_coarse_head requires zq_aux")
            self.spec_coarse_head = nn.Sequential(
                nn.Linear(d + int(zq_dim), 2 * d), nn.GELU(),
                nn.Linear(2 * d, 2 * SPEC_SIZE))
            nn.init.zeros_(self.spec_coarse_head[-1].weight)
            nn.init.zeros_(self.spec_coarse_head[-1].bias)
        # Masked generative refinement over the 10 code tokens per frame.
        self.mask_head = None
        # v15: condition on the RVQ partial-sum residual as well as zq_pred.
        # Off by default so pre-v15 checkpoints (cond width d + zq_dim) load;
        # eval infers it from the checkpoint's mask_head.cond weight shape.
        self.mask_residual = bool(mask_residual)
        if mask_aux:
            if not zq_aux:
                raise ValueError("mask_aux requires zq_aux")
            # Frozen stage-1 spec codebooks, used to compute the exact partial
            # sum of the unmasked books and the remaining residual.  Not
            # persistent: eval/train install them from the loaded stage 1 so
            # old checkpoints stay loadable.
            self.register_buffer(
                "mask_codebooks",
                torch.zeros(N_SPEC_BOOKS, SPEC_SIZE, int(zq_dim)),
                persistent=False)
            self.mask_head = MaskedCodeHead(
                d + (2 if self.mask_residual else 1) * int(zq_dim),
                d_model=int(mask_width),
                layers=int(mask_layers), nhead=int(mask_nhead),
                temporal=bool(mask_temporal),
                temporal_attn=bool(mask_temporal_attn))
        if flow_target not in ("residual", "zq"):
            raise ValueError(f"flow_target {flow_target!r} not in residual|zq")
        self.flow_target = str(flow_target)
        # Generative second pass: flow-match the residual left by the L1 head
        # (default), or generate the whole zq directly ("zq", no mean anchor).
        cond_dim = d if self.flow_target == "zq" else d + int(zq_dim)
        self.flow = ZQFlow(cond_dim, zq_dim=int(zq_dim),
                           width=int(flow_width), layers=int(flow_layers),
                           t_dim=int(flow_t_dim)) if flow_aux else None

    # ------------------------------------------------------------------ #

    def expanded_phones(self, phone_h: torch.Tensor,
                        phone_index: torch.Tensor) -> torch.Tensor:
        """``(B, 4T)`` index (-1 = silence) -> ``(B, T, D)`` weighted mixture."""
        B, P = phone_index.shape
        safe = phone_index.clamp_min(0)
        emb = phone_h.gather(1, safe.unsqueeze(-1).expand(-1, -1, phone_h.shape[-1]))
        sil = self.silence.view(1, 1, -1).expand_as(emb)
        emb = torch.where((phone_index >= 0).unsqueeze(-1), emb, sil)
        return emb.reshape(B, P // 4, 4, phone_h.shape[-1]).mean(dim=2)

    # ------------------------------------------------------------------ #
    # intra-word timing (v16)

    def token_durations(self, phone_h: torch.Tensor, phone_mask: torch.Tensor,
                        phone_word: torch.Tensor, word_start: torch.Tensor,
                        word_dur: torch.Tensor, phone_dur: torch.Tensor,
                        jitter: float = 0.0, zero: bool = False) -> torch.Tensor:
        """``(B, N)`` token durations in 100 Hz frames, summing to each word.

        Positive by construction (softplus), normalised *within the word*, so
        ``sum_n d[n] == 4*word_dur[w]`` exactly: the word span stays the hard
        control and only the internal splits move.  Zero-initialised head ->
        uniform durations, i.e. the v14 alignment.
        """
        B, N, d = phone_h.shape
        W = int(word_start.shape[1])
        if phone_dur is None:
            phone_dur = torch.ones_like(phone_word, dtype=phone_h.dtype)
        valid = phone_mask.to(phone_h.dtype)
        pw = phone_word.clamp_min(0)
        cnt = torch.zeros(B, W, dtype=phone_h.dtype, device=phone_h.device)
        cnt = cnt.scatter_add_(1, pw, valid)
        ctx = torch.zeros(B, W, d, dtype=phone_h.dtype, device=phone_h.device)
        ctx = ctx.scatter_add_(
            1, pw.unsqueeze(-1).expand(-1, -1, d),
            phone_h * valid.unsqueeze(-1))
        ctx = ctx / cnt.clamp_min(1.0).unsqueeze(-1)
        tok_ctx = ctx.gather(1, pw.unsqueeze(-1).expand(-1, -1, d))
        # The plan's uniform split is the prior: log(phone_dur) + correction.
        # Zero-init -> exactly the plan's durations, i.e. v14's alignment.
        logit = torch.log(phone_dur.to(phone_h.dtype).clamp_min(1.0))
        if not zero:
            logit = logit + self.dur_head(
                torch.cat([phone_h, tok_ctx], dim=-1)).squeeze(-1)
        if jitter and not self.training:
            logit = logit + float(jitter) * torch.randn_like(logit)
        raw = torch.exp(logit.clamp(-10.0, 10.0)) * valid
        wsum = torch.zeros(B, W, dtype=phone_h.dtype, device=phone_h.device)
        wsum = wsum.scatter_add_(1, pw, raw)
        frac = raw / wsum.gather(1, pw).clamp_min(1e-6)
        span = (word_dur.to(phone_h.dtype) * 4.0).gather(1, pw)
        return frac * span

    def duration_mix_phones(self, phone_h: torch.Tensor,
                            phone_mask: torch.Tensor,
                            phone_word: torch.Tensor,
                            word_start: torch.Tensor,
                            word_dur: torch.Tensor,
                            phone_index: torch.Tensor,
                            phone_dur: torch.Tensor | None = None,
                            jitter: float = 0.0,
                            zero: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """``(B, N, D)`` tokens -> ``(B, T, D)`` monotone mixture at the code rate.

        Builds a soft, monotone occupancy over the 100 Hz axis from the
        predicted token durations (a smooth step at every token boundary),
        mixes the token embeddings with it, pools 4:1, and substitutes the
        learned silence vector on frames the plan calls silence.  Because the
        boundaries are cumulative, no token can be skipped or reordered.
        """
        B, N, d = phone_h.shape
        P = phone_index.shape[1]
        T = P // 4
        pw = phone_word.clamp_min(0)
        dur = self.token_durations(phone_h, phone_mask, phone_word,
                                   word_start, word_dur, phone_dur,
                                   jitter=jitter, zero=zero)
        idx = torch.arange(N, device=phone_h.device).expand(B, N)
        first = torch.full((B, int(word_start.shape[1])), N,
                           dtype=torch.long, device=phone_h.device)
        first = first.scatter_reduce_(1, pw, idx, reduce="amin",
                                      include_self=True).clamp_max(N - 1)
        cum = torch.cumsum(dur, dim=1)
        first_tok = first.gather(1, pw)
        # cum[first] already includes the word's first token, so subtract
        # cum[first-1] = cum[first] - dur[first] to make ``within`` start at
        # this token's own duration rather than zero.
        base = cum.gather(1, first_tok) - dur.gather(1, first_tok)
        within = cum - base
        ws = (word_start.to(phone_h.dtype) * 4.0).gather(1, pw)
        right = ws + within
        left = right - dur
        t = torch.arange(P, device=phone_h.device, dtype=phone_h.dtype) + 0.5
        tau = self.dur_tau
        soft = (torch.sigmoid((t - left.unsqueeze(-1)) / tau)
                - torch.sigmoid((t - right.unsqueeze(-1)) / tau))
        # Straight-through: the forward pass is the hard monotone tiling (so
        # at init it reproduces the plan's assignment exactly), while the soft
        # step -- broad, tau = 1 frame -- carries the gradient to the duration
        # head.  Inference therefore always renders one token per frame.
        hard = ((t >= left.unsqueeze(-1)) & (t < right.unsqueeze(-1))
                ).to(phone_h.dtype)
        occ = (hard + soft - soft.detach()) * phone_mask.unsqueeze(-1).to(
            phone_h.dtype)
        h = torch.einsum("bnp,bnd->bpd", occ, phone_h)
        if self.prog_proj is not None:
            # Occupant token per 100 Hz subframe (the forward value of ``occ``
            # is a one-hot tiling, so argmax is exact); gather its span and
            # duration, and inject a relative-progress code.
            nt = occ.detach().argmax(dim=1)                 # (B, P)
            ln = left.gather(1, nt)
            dn = dur.gather(1, nt).clamp_min(1.0)
            pos = ((t.view(1, -1) - ln) / dn).clamp(0.0, 1.0)
            pf = torch.stack([pos, torch.log(dn) / 5.0], dim=-1)
            h = h + self.prog_proj(pf)
        in_word = phone_index >= 0
        h = torch.where(in_word.unsqueeze(-1), h,
                        self.silence.view(1, 1, -1).to(h.dtype))
        return h.reshape(B, T, 4, d).mean(dim=2), dur

    def pitch_logits(self, h: torch.Tensor,
                     targets: torch.Tensor | None = None,
                     temperature: float = 1.0, top_k: int = 0,
                     bias: torch.Tensor | None = None
                     ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Depth-AR over the 2 pitch books; all frames in parallel.

        Returns ``(logits_per_book, chosen_codes_per_book)``.  With ``targets``
        the codes are the teacher-forcing targets; without them they are the
        sampled codes, which the eval path needs to build the code tensor.
        ``bias`` is an optional ``(B, T, n_books * PITCH_SIZE)`` additive hint
        on the logits (the ``pq_quant_cond`` path).
        """
        out, codes, prev = [], [], None
        for k, head in enumerate(self.pitch_heads):
            use_prev = self.depth_ar_pitch and k > 0
            inp = torch.cat([h, prev], dim=-1) if use_prev else h
            logits = head(inp)
            if bias is not None:
                logits = logits + bias[..., k * PITCH_SIZE:(k + 1) * PITCH_SIZE]
            out.append(logits)
            # targets are (B, n_pitch_books, T), like the stored pitch codes
            code = targets[:, k] if targets is not None else \
                sample_codes(logits, temperature, top_k)
            codes.append(code)
            if self.depth_ar_pitch:
                prev = self.pitch_emb[k](code)
        return out, codes

    @torch.no_grad()
    def set_spec_codebooks(self, codebooks) -> None:
        """Install the frozen stage-1 spec codebooks for lattice/residual use."""
        stacked = torch.stack([c.detach().float() for c in codebooks])
        if getattr(self, "spec_codebooks", None) is not None:
            self.spec_codebooks.copy_(stacked)
        mc = getattr(self, "mask_codebooks", None)
        if mc is not None:
            mc.copy_(stacked)

    def set_pitch_codebooks(self, codebooks) -> None:
        """Install the frozen stage-1 pitch codebooks (``pq_aux`` target)."""
        if not self.pq_aux:
            return
        stacked = torch.stack([c.detach().float() for c in codebooks])
        self.pitch_codebooks.copy_(stacked)

    def flow_velocity(self, x_t: torch.Tensor, t: torch.Tensor,
                      hidden: torch.Tensor, zq_pred: torch.Tensor | None = None,
                      frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Velocity field (``t`` in ``[0, 1]``).

        ``residual`` mode conditions on ``[hidden, zq_pred]``; ``zq`` mode
        conditions on ``hidden`` only and generates ``zq`` from noise.
        """
        if frame_mask is None:
            frame_mask = torch.ones(x_t.shape[:2], dtype=torch.bool,
                                    device=x_t.device)
        cond = hidden if self.flow_target == "zq" else \
            torch.cat([hidden, zq_pred], dim=-1)
        return self.flow(x_t, t, cond, frame_mask)

    @torch.no_grad()
    def sample_zq_flow(self, hidden: torch.Tensor,
                       zq_pred: torch.Tensor | None = None, steps: int = 8,
                       frame_mask: torch.Tensor | None = None,
                       generator: torch.Generator | None = None
                       ) -> torch.Tensor:
        """Euler-integrate noise to a residual (or a full ``zq``) sample."""
        ref = zq_pred if zq_pred is not None else hidden
        if frame_mask is None:
            frame_mask = torch.ones(ref.shape[:2], dtype=torch.bool,
                                    device=ref.device)
        shape = (ref.shape[0], ref.shape[1], self.zq_dim)
        x = torch.randn(shape, generator=generator, device=ref.device,
                        dtype=ref.dtype)
        steps = max(1, int(steps))
        for i in range(steps):
            t = torch.full(ref.shape[:2], i / steps, device=ref.device,
                           dtype=ref.dtype)
            x = x + self.flow_velocity(x, t, hidden, zq_pred, frame_mask) / steps
        return x * frame_mask.unsqueeze(-1).to(x.dtype)

    def mask_logits(self, hidden: torch.Tensor, zq_pred: torch.Tensor,
                    spec_codes: torch.Tensor, pitch_codes: torch.Tensor,
                    mask: torch.Tensor,
                    neighbors: tuple[torch.Tensor, torch.Tensor] | None = None,
                    frame_mask: torch.Tensor | None = None):
        dense = hidden.dim() == 3 and frame_mask is not None
        lead = hidden.shape[:-1]
        if dense:
            # Training passes the valid-frame flattening; refine passes the
            # padded (B,T) grid.  Select valid rows for the head, then scatter
            # its logits back to (B,T,...).
            B, T = frame_mask.shape
            valid = frame_mask.reshape(-1)
            h = hidden.reshape(-1, hidden.shape[-1])[valid]
            zq = zq_pred.reshape(-1, zq_pred.shape[-1])[valid]
            sc = spec_codes.reshape(-1, spec_codes.shape[-1])[valid]
            pc = pitch_codes.reshape(-1, pitch_codes.shape[-1])[valid]
            m = mask.reshape(-1, mask.shape[-1])[valid]
        else:
            h = hidden.reshape(-1, hidden.shape[-1])
            zq = zq_pred.reshape(-1, zq_pred.shape[-1])
            sc = spec_codes.reshape(-1, spec_codes.shape[-1])
            pc = pitch_codes.reshape(-1, pitch_codes.shape[-1])
            m = mask.reshape(-1, mask.shape[-1])
        mc = getattr(self, "mask_codebooks", None)
        if mc is not None and self.mask_residual:
            partial = torch.zeros_like(zq)
            for b in range(N_SPEC_BOOKS):
                e = mc[b][sc[:, b]].to(zq.dtype)
                keep = (~m[:, b]).to(zq.dtype).unsqueeze(-1)
                partial = partial + e * keep
            rem = zq - partial
            cond = torch.cat([h, zq.detach(), rem.detach()], dim=-1)
        else:
            cond = torch.cat([h, zq.detach()], dim=-1)
        sl, pl = self.mask_head(cond, sc, pc, m, neighbors=neighbors,
                                frame_mask=frame_mask)
        if dense:
            def scatter(x):
                y = x.new_zeros(B * T, x.shape[-1])
                y[valid] = x
                return y.view(B, T, -1)
            return [scatter(x) for x in sl], [scatter(x) for x in pl]
        return ([x.view(*lead, -1) for x in sl],
                [x.view(*lead, -1) for x in pl])

    @torch.no_grad()
    def refine_codes(self, hidden: torch.Tensor, zq_pred: torch.Tensor,
                     spec_logits: torch.Tensor, pitch_logits,
                     steps: int = 4, frac: float = 0.5,
                     temperature: float = 0.0, schedule: str = "linear",
                     lengths=None, protect: int = 0,
                     protect_pitch: bool = False):
        """Mask the least-confident deterministic codes, refill by confidence.

        ``temperature > 0`` samples the refilled codes (different seeds give
        different takes) and ranks confidence by the sampled token probability.
        ``frac >= 1`` means no deterministic anchor at all.  ``schedule`` is
        ``linear`` or ``cosine`` (cosine fills fewer tokens early).
        Returns ``spec_codes (B,T,8)`` and ``pitch_codes (B,2,T)``.
        """
        B, T = hidden.shape[:2]
        neighbors = None
        if (self.mask_head is not None and self.mask_head.temporal
                and lengths is not None):
            neighbors = dense_frame_neighbors(lengths, T, device=hidden.device)
        sp = spec_logits.softmax(-1)
        sconf, scode = sp.max(-1)                    # (B,T,8)
        pconf, pcode = [], []
        for lg in pitch_logits:
            pp = lg.softmax(-1)
            c, k = pp.max(-1)
            pconf.append(c.unsqueeze(-1))
            pcode.append(k)
        conf = torch.cat([sconf] + pconf, dim=-1)    # (B,T,10)
        codes_s = scode.clone()                      # (B,T,8)
        codes_p = torch.stack(pcode, dim=-1)         # (B,T,2)
        if steps <= 0:
            return codes_s, codes_p.permute(0, 2, 1)
        if float(frac) >= 1.0:
            remaining = torch.ones(B, T, 10, dtype=torch.bool,
                                   device=hidden.device)
        else:
            n_mask = int(round(float(frac) * 10))
            if n_mask <= 0:
                return codes_s, codes_p.permute(0, 2, 1)
            thr = conf.kthvalue(n_mask, dim=-1, keepdim=True).values
            remaining = conf <= thr
        # Protect the low books (coarse identity) from the refiner: keep them at
        # the deterministic argmax and never re-fill them.  The mask head is not
        # more accurate than the code head on book 0 (0.220 vs 0.225), so every
        # re-filled coarse token is a content gamble; books 2-7 carry the
        # fine-band detail the refiner is good at.
        if protect > 0:
            remaining[..., :min(int(protect), N_SPEC_BOOKS)] = False
        if protect_pitch:
            remaining[..., N_SPEC_BOOKS:] = False
        total_masked = remaining.sum(-1, keepdim=True).float()
        frame_mask = None
        if lengths is not None and self.mask_head.temporal_attn is not None:
            frame_mask = (torch.arange(T, device=hidden.device).view(1, T)
                          < torch.as_tensor(lengths, device=hidden.device).view(-1, 1))

        def pick(lg):
            probs = (lg / float(temperature)).softmax(-1) \
                if temperature and temperature > 0 else lg.softmax(-1)
            if temperature and temperature > 0:
                code = torch.multinomial(
                    probs.reshape(-1, probs.shape[-1]), 1,
                ).view(probs.shape[:-1])
                c = probs.gather(-1, code.unsqueeze(-1)).squeeze(-1)
            else:
                c, code = probs.max(-1)
            return c, code

        for step in range(int(steps)):
            if not bool(remaining.any()):
                break
            sl, pl = self.mask_logits(hidden, zq_pred, codes_s, codes_p,
                                      remaining, neighbors=neighbors,
                                      frame_mask=frame_mask)
            ns, npc, pc = [], [], []
            for b in range(N_SPEC_BOOKS):
                c, k = pick(sl[b])
                ns.append(k)
                pc.append(c.unsqueeze(-1))
            for b in range(N_PITCH_BOOKS):
                c, k = pick(pl[b])
                npc.append(k)
                pc.append(c.unsqueeze(-1))
            new_s = torch.stack(ns, dim=-1)          # (B,T,8)
            new_p = torch.stack(npc, dim=-1)         # (B,T,2)
            pconf_all = torch.cat(pc, dim=-1)        # (B,T,10)
            pconf_all = pconf_all.masked_fill(~remaining, float("-inf"))
            ratio = (step + 1) / int(steps)
            if schedule == "cosine":
                ratio = 1.0 - math.cos(0.5 * math.pi * ratio)
            target = torch.ceil(total_masked * ratio).long()
            done = total_masked - remaining.sum(-1, keepdim=True).float()
            n_fill = (target - done).clamp_min(0).long().clamp(0, 10)
            _, order = pconf_all.sort(-1, descending=True)
            rank = torch.arange(10, device=hidden.device).view(1, 1, 10)
            take = (rank < n_fill).expand_as(order)
            fill = torch.zeros_like(remaining).scatter_(-1, order, take)
            fill = fill & remaining
            codes_s = torch.where(fill[..., :N_SPEC_BOOKS], new_s, codes_s)
            codes_p = torch.where(fill[..., N_SPEC_BOOKS:], new_p, codes_p)
            remaining = remaining & ~fill
        return codes_s, codes_p.permute(0, 2, 1)

    def forward(self, *, phone_ids: torch.Tensor, phone_mask: torch.Tensor,
                phone_index: torch.Tensor, frame_feats: torch.Tensor,
                sid: torch.Tensor, frame_mask: torch.Tensor,
                phone_word: torch.Tensor | None = None,
                word_start: torch.Tensor | None = None,
                word_dur: torch.Tensor | None = None,
                phone_dur: torch.Tensor | None = None,
                pitch_targets: torch.Tensor | None = None,
                temperature: float = 1.0,
                top_k: int = 0,
                dur_jitter: float = 0.0,
                dur_zero: bool = False) -> dict:
        B, T = frame_mask.shape
        ph = self.phone_emb(phone_ids) * phone_mask.unsqueeze(-1).to(
            self.phone_emb.weight.dtype)
        for blk in self.phone_blocks:
            ph = blk(ph, phone_mask)
        ph = self.phone_norm(ph)
        if self.phone_attn is not None:
            ph = self.phone_attn(ph, src_key_padding_mask=~phone_mask)
        ph = ph * phone_mask.unsqueeze(-1)

        token_dur = None
        if not self.duration_mix:
            h = self.expanded_phones(ph, phone_index)
        else:
            h, token_dur = self.duration_mix_phones(
                ph, phone_mask, phone_word, word_start, word_dur,
                phone_index, phone_dur=phone_dur, jitter=dur_jitter,
                zero=dur_zero)
        h = h + self.feat_proj(frame_feats)
        spk = self.speaker(sid)
        h = h + spk.unsqueeze(1)
        h = h + _sinusoidal(T, h.shape[-1], h.device).unsqueeze(0).to(h.dtype)
        h = self.in_norm(h)
        h = h * frame_mask.unsqueeze(-1).to(h.dtype)
        if self.speaker_film is not None:
            gamma, beta = self.speaker_film(spk).chunk(2, dim=-1)
            h = h * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
            h = h * frame_mask.unsqueeze(-1).to(h.dtype)
        for blk in self.frame_blocks:
            h = blk(h, frame_mask)
        if self.frame_attn is not None:
            # positions again, after the convs have mixed the first copy
            h = h + _sinusoidal(T, h.shape[-1], h.device).unsqueeze(0).to(h.dtype)
            h = self.frame_attn(h, src_key_padding_mask=~frame_mask)
            h = h * frame_mask.unsqueeze(-1).to(h.dtype)
        h = self.out_norm(h) * frame_mask.unsqueeze(-1).to(h.dtype)
        if self.speaker_film is not None:
            gamma, beta = self.speaker_film(spk).chunk(2, dim=-1)
            h = h * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
            h = h * frame_mask.unsqueeze(-1).to(h.dtype)

        spec = self.spec_head(h)
        zq_mean = self.zq_head(h) if self.zq_head is not None else None
        pq_pred = self.pq_head(h) if self.pq_head is not None else None
        if self.quant_cond is not None and zq_mean is not None:
            spec = spec + self.quant_cond(zq_mean.detach())
        spec = spec.view(B, T, N_SPEC_BOOKS, SPEC_SIZE)
        if self.spec_coarse_head is not None and zq_mean is not None:
            corr = self.spec_coarse_head(
                torch.cat([h, zq_mean.detach()], dim=-1))
            corr = corr.view(B, T, 2, SPEC_SIZE)
            spec = torch.cat([spec[:, :, :2] + corr, spec[:, :, 2:]],
                             dim=2)
        pitch, pitch_codes = self.pitch_logits(
            h, pitch_targets, temperature, top_k,
            bias=(self.pq_hint(pq_pred.detach())
                  if self.pq_hint is not None and pq_pred is not None
                  else None))
        out = {"spec_logits": spec, "pitch_logits": pitch, "hidden": h}
        if token_dur is not None:
            out["token_dur"] = token_dur
        if self.pq_head is not None:
            out["pq_pred"] = pq_pred
        if pitch_targets is None:
            out["pitch_codes"] = torch.stack(pitch_codes, dim=1)  # (B,2,T)
        if self.f0_head is not None:
            out["f0_pred"] = self.f0_head(h).squeeze(-1)
        if self.phone_aux_head is not None:
            out["phone_logits"] = self.phone_aux_head(h)
        if self.zq_head is not None:
            if self.zq_codebook_sum:
                probs = F.softmax(spec / self.zq_temp, dim=-1)
                idx = spec.argmax(-1)                # (B,T,8)
                hard = soft = None
                for b in range(N_SPEC_BOOKS):
                    emb = self.spec_codebooks[b]     # (64,zq_dim)
                    hb = emb[idx[..., b]]
                    sb = probs[..., b, :] @ emb
                    hard = hb if hard is None else hard + hb
                    soft = sb if soft is None else soft + sb
                out["zq_pred"] = soft + (hard - soft).detach()
            else:
                out["zq_pred"] = zq_mean
        if self.speaker_aux_head is not None:
            m = frame_mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
            out["speaker_logits"] = self.speaker_aux_head(pooled)
        return out


# --------------------------------------------------------------------------- #
# loss (shared by train/val)
# --------------------------------------------------------------------------- #

def _masked_ce(logits: torch.Tensor, target: torch.Tensor,
               mask: torch.Tensor) -> torch.Tensor:
    """``logits (B,T,V)``, ``target (B,T)``, ``mask (B,T)`` -> scalar CE."""
    return F.cross_entropy(logits[mask], target[mask])


def renderer_loss(out: dict, batch: dict, *,
                  spec_weight: float = 1.0,
                  pitch_weight: float = 1.0,
                  f0_weight: float = 0.05,
                  phone_weight: float = 0.0,
                  zq_target: torch.Tensor | None = None,
                  zq_weight: float = 0.0,
                  pq_target: torch.Tensor | None = None,
                  pq_weight: float = 0.0,
                  speaker_weight: float = 0.0) -> dict:
    """Masked code CE + optional f0 L1.

    ``spec_weight``/``pitch_weight`` are per-codebook means, not sums, so the
    two terms have comparable gradients across 8 vs 2 books.
    """
    mask = batch["frame_mask"]
    B, T = mask.shape
    spec = out["spec_logits"].reshape(B, T, N_SPEC_BOOKS, SPEC_SIZE)
    target = batch["spec_codes"].permute(0, 2, 1)          # (B,T,8)
    per = F.cross_entropy(spec.reshape(-1, SPEC_SIZE),
                          target.reshape(-1), reduction="none")
    spec_ce = per.view(B, T, N_SPEC_BOOKS)[mask].mean()

    pitch_ce = spec.new_zeros(())
    for k, logits in enumerate(out["pitch_logits"]):
        pitch_ce = pitch_ce + _masked_ce(logits, batch["pitch_codes"][:, k], mask)
    pitch_ce = pitch_ce / N_PITCH_BOOKS

    losses = {"spec_ce": spec_ce, "pitch_ce": pitch_ce,
              "loss": spec_weight * spec_ce + pitch_weight * pitch_ce}
    if ("zq_pred" in out and zq_target is not None and zq_weight > 0):
        zq_l1 = (out["zq_pred"] - zq_target).abs().mean(-1)[mask].mean()
        losses["zq_l1"] = zq_l1
        losses["loss"] = losses["loss"] + zq_weight * zq_l1
    if ("pq_pred" in out and pq_target is not None and pq_weight > 0):
        pq_l1 = (out["pq_pred"] - pq_target).abs().mean(-1)[mask].mean()
        losses["pq_l1"] = pq_l1
        losses["loss"] = losses["loss"] + pq_weight * pq_l1
    if ("phone_logits" in out and batch.get("frame_phone") is not None
            and phone_weight > 0):
        tgt = batch["frame_phone"]
        m = tgt >= 0
        if bool(m.any()):
            phone_ce = F.cross_entropy(out["phone_logits"][m], tgt[m])
            losses["phone_ce"] = phone_ce
            losses["loss"] = losses["loss"] + phone_weight * phone_ce
    if "f0_pred" in out and batch.get("f0_valid") is not None:
        f0 = batch["f0"].reshape(B, T, 4)
        ok = batch["f0_valid"].reshape(B, T, 4) & mask.unsqueeze(-1)
        st = 12.0 * torch.log2(f0.clamp_min(1e-3) / 100.0)
        valid = ok.any(-1)
        if valid.any():
            target_st = (st * ok).sum(-1) / ok.sum(-1).clamp_min(1)
            l1 = (out["f0_pred"] - target_st).abs()[valid].mean()
            losses["f0_l1"] = l1
            losses["loss"] = losses["loss"] + f0_weight * l1
    if ("speaker_logits" in out and batch.get("sid") is not None
            and speaker_weight > 0):
        spk_ce = F.cross_entropy(out["speaker_logits"], batch["sid"].long())
        losses["speaker_ce"] = spk_ce
        losses["loss"] = losses["loss"] + speaker_weight * spk_ce
        with torch.no_grad():
            losses["speaker_acc"] = (out["speaker_logits"].argmax(-1)
                                     == batch["sid"]).float().mean()
    return losses


__all__ = [
    "GuidedRenderer", "renderer_loss", "sample_codes", "ConvBlock", "ZQFlow",
    "time_embed", "N_SPEC_BOOKS", "SPEC_SIZE", "N_PITCH_BOOKS", "PITCH_SIZE",
]
