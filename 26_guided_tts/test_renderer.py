"""CPU guard for ``renderer.py``: shapes, length exactness, backward, both
pitch-head modes.  Run ``python test_renderer.py``.
"""

from __future__ import annotations

import torch

from renderer import (GuidedRenderer, renderer_loss, valid_frame_neighbors,
                     dense_frame_neighbors)


def _batch(B=2, T=12, N=6):
    torch.manual_seed(0)
    P = 4 * T
    phone_ids = torch.randint(1, 32, (B, N))
    phone_mask = torch.ones(B, N, dtype=torch.bool)
    if B > 1:
        phone_mask[1, -1] = False
        phone_ids[1, -1] = 0
    # each code frame gets four subframes; use -1 on the tail of item 1
    phone_index = torch.full((B, P), -1, dtype=torch.long)
    for b in range(B):
        n = N if b == 0 else N - 1
        idx = torch.arange(n).repeat_interleave(P // n)[:P]
        phone_index[b, :idx.numel()] = idx
    feats = torch.randn(B, T, 6)
    sid = (torch.arange(B) % 8).long()
    frame_mask = torch.ones(B, T, dtype=torch.bool)
    if B > 1:
        frame_mask[1, 8:] = False
    spec = torch.randint(0, 64, (B, 8, T))
    pitch = torch.randint(0, 128, (B, 2, T))
    frame_phone = torch.randint(1, 32, (B, T))
    frame_phone[~frame_mask] = -1
    f0 = torch.zeros(B, P)
    f0_valid = torch.zeros(B, P, dtype=torch.bool)
    for b in range(B):
        n = int(frame_mask[b].sum())
        f0[b, :4 * n] = 120.0 + 20 * torch.rand(4 * n)
        f0_valid[b, :4 * n] = True
    return {
        "phone_ids": phone_ids, "phone_mask": phone_mask,
        "phone_index": phone_index, "frame_feats": feats,
        "sid": sid, "frame_mask": frame_mask,
        "spec_codes": spec, "pitch_codes": pitch,
        "f0": f0, "f0_valid": f0_valid,
        "frame_phone": frame_phone,
    }


KEYS = ("phone_ids", "phone_mask", "phone_index", "frame_feats", "sid",
        "frame_mask")


def _inputs(batch):
    return {k: batch[k] for k in KEYS}


def test_shapes_and_backward():
    batch = _batch()
    model = GuidedRenderer(vocab=32, num_speakers=8, width=64,
                           phone_layers=2, frame_layers=3, dropout=0.0,
                           phone_attn_layers=1, frame_attn_layers=2, nhead=4,
                           phone_aux=True)
    out = model(**_inputs(batch), pitch_targets=batch["pitch_codes"])
    B, T = batch["frame_mask"].shape
    assert out["spec_logits"].shape == (B, T, 8, 64), out["spec_logits"].shape
    assert len(out["pitch_logits"]) == 2
    assert out["pitch_logits"][0].shape == (B, T, 128)
    assert out["pitch_logits"][1].shape == (B, T, 128)
    assert out["f0_pred"].shape == (B, T)
    assert out["phone_logits"].shape == (B, T, 32)

    losses = renderer_loss(out, batch, phone_weight=0.5)
    assert torch.isfinite(losses["loss"]), losses
    assert "phone_ce" in losses and torch.isfinite(losses["phone_ce"])
    losses["loss"].backward()
    assert any(p.grad is not None for p in model.parameters())
    return B, T


def test_zq_head():
    batch = _batch()
    model = GuidedRenderer(vocab=32, num_speakers=8, width=64,
                           phone_layers=1, frame_layers=2, dropout=0.0,
                           phone_attn_layers=1, frame_attn_layers=1, nhead=4,
                           zq_aux=True, zq_dim=256)
    out = model(**_inputs(batch), pitch_targets=batch["pitch_codes"])
    B, T = batch["frame_mask"].shape
    assert out["zq_pred"].shape == (B, T, 256)
    zqt = torch.randn(B, T, 256)
    losses = renderer_loss(out, batch, zq_target=zqt, zq_weight=1.0)
    assert "zq_l1" in losses and torch.isfinite(losses["zq_l1"])
    losses["loss"].backward()


def test_inference_and_parallel_ablation():
    batch = _batch()
    model = GuidedRenderer(vocab=32, num_speakers=8, width=64,
                           phone_layers=1, frame_layers=2, dropout=0.0,
                           phone_attn_layers=1, frame_attn_layers=1, nhead=4)
    with torch.no_grad():
        out = model(**_inputs(batch), pitch_targets=None, temperature=0.0)
    assert out["pitch_logits"][0].shape == (2, 12, 128)
    assert out["pitch_codes"].shape == (2, 2, 12)

    abl = GuidedRenderer(vocab=32, num_speakers=8, width=64,
                         phone_layers=1, frame_layers=2, dropout=0.0,
                         depth_ar_pitch=False)
    with torch.no_grad():
        out2 = abl(**_inputs(batch), pitch_targets=None, temperature=1.0, top_k=8)
    assert len(out2["pitch_logits"]) == 2
    assert out2["pitch_logits"][0].shape == (2, 12, 128)


def test_length_is_exact():
    """The output covers exactly T frames; padding is masked, never appended."""
    batch = _batch(B=1, T=17, N=5)
    model = GuidedRenderer(vocab=32, num_speakers=8, width=32,
                           phone_layers=1, frame_layers=1, dropout=0.0,
                           phone_attn_layers=1, frame_attn_layers=1, nhead=4)
    with torch.no_grad():
        out = model(**_inputs(batch), pitch_targets=None)
    assert out["spec_logits"].shape[1] == 17
    assert out["f0_pred"].shape[1] == 17


def test_flow_head():
    """Conditional residual flow: velocity shape, backward, sampling."""
    batch = _batch()
    model = GuidedRenderer(vocab=32, num_speakers=8, width=64,
                           phone_layers=1, frame_layers=2, dropout=0.0,
                           phone_attn_layers=1, frame_attn_layers=1, nhead=4,
                           zq_aux=True, zq_dim=64, flow_aux=True,
                           flow_width=32, flow_layers=2, flow_t_dim=16)
    out = model(**_inputs(batch), pitch_targets=batch["pitch_codes"])
    B, T = batch["frame_mask"].shape
    mean = out["zq_pred"].detach()
    r = torch.randn(B, T, 64)
    eps = torch.randn_like(r)
    t = torch.rand(B, T)
    x_t = (1 - t).unsqueeze(-1) * eps + t.unsqueeze(-1) * r
    v = model.flow_velocity(x_t, t, out["hidden"], mean, batch["frame_mask"])
    assert v.shape == (B, T, 64), v.shape
    ((v - (r - eps)) ** 2).mean().backward()
    assert any(p.grad is not None for p in model.flow.parameters())
    with torch.no_grad():
        res = model.sample_zq_flow(out["hidden"], mean, steps=2,
                                   frame_mask=batch["frame_mask"])
    assert res.shape == (B, T, 64) and torch.isfinite(res).all()
    assert float(res[~batch["frame_mask"]].abs().sum()) == 0.0

    # full-CFM mode: no mean condition, output is the latent itself
    full = GuidedRenderer(vocab=32, num_speakers=8, width=64,
                          phone_layers=1, frame_layers=2, dropout=0.0,
                          zq_aux=False, zq_dim=64, flow_aux=True,
                          flow_width=32, flow_layers=2, flow_t_dim=16,
                          flow_target="zq")
    assert full.flow_target == "zq"
    out2 = full(**_inputs(batch), pitch_targets=None)
    assert "zq_pred" not in out2
    with torch.no_grad():
        zq = full.sample_zq_flow(out2["hidden"], None, steps=2,
                                 frame_mask=batch["frame_mask"])
    assert zq.shape == (B, T, 64) and torch.isfinite(zq).all()


def test_zq_codebook_sum():
    """On-lattice zq: forward is exactly the argmax code sum, L1 still trains."""
    batch = _batch()
    model = GuidedRenderer(vocab=32, num_speakers=8, width=64,
                           phone_layers=1, frame_layers=2, dropout=0.0,
                           zq_aux=True, zq_dim=64, zq_codebook_sum=True)
    cbs = [torch.randn(64, 64) for _ in range(8)]
    model.set_spec_codebooks(cbs)
    out = model(**_inputs(batch), pitch_targets=batch["pitch_codes"])
    B, T = batch["frame_mask"].shape
    assert out["zq_pred"].shape == (B, T, 64)
    idx = out["spec_logits"].argmax(-1)
    hard = sum(cbs[b][idx[..., b]] for b in range(8))
    assert torch.allclose(out["zq_pred"].detach(), hard, atol=1e-5)
    losses = renderer_loss(out, batch, zq_target=torch.randn(B, T, 64),
                           zq_weight=1.0)
    assert "zq_l1" in losses and torch.isfinite(losses["zq_l1"])
    losses["loss"].backward()
    assert model.spec_head.weight.grad is not None


def test_zq_quant_cond():
    """Mean-conditioned quantiser: zero-init hint, CE gradient reaches it."""
    batch = _batch()
    model = GuidedRenderer(vocab=32, num_speakers=8, width=64,
                           phone_layers=1, frame_layers=2, dropout=0.0,
                           zq_aux=True, zq_dim=64, zq_quant_cond=True)
    assert float(model.quant_cond.weight.abs().sum()) == 0.0
    assert float(model.quant_cond.bias.abs().sum()) == 0.0
    out = model(**_inputs(batch), pitch_targets=batch["pitch_codes"])
    B, T = batch["frame_mask"].shape
    assert out["zq_pred"].shape == (B, T, 64)
    losses = renderer_loss(out, batch, spec_weight=1.0,
                           zq_target=torch.randn(B, T, 64), zq_weight=1.0)
    losses["loss"].backward()
    assert model.quant_cond.weight.grad is not None
    assert float(model.quant_cond.weight.grad.abs().sum()) > 0


def test_spec_coarse_head():
    """Books 0/1 residual head: zero-init, shapes, CE gradient reaches it."""
    batch = _batch()
    model = GuidedRenderer(vocab=32, num_speakers=8, width=64,
                           phone_layers=1, frame_layers=2, dropout=0.0,
                           zq_aux=True, zq_dim=64, spec_coarse_head=True)
    last = model.spec_coarse_head[-1]
    assert float(last.weight.abs().sum()) == 0.0
    assert float(last.bias.abs().sum()) == 0.0
    out = model(**_inputs(batch), pitch_targets=batch["pitch_codes"])
    B, T = batch["frame_mask"].shape
    assert out["spec_logits"].shape == (B, T, 8, 64)
    losses = renderer_loss(out, batch, spec_weight=1.0,
                           zq_target=torch.randn(B, T, 64), zq_weight=1.0)
    losses["loss"].backward()
    assert float(last.weight.grad.abs().sum()) > 0


def test_mask_head():
    """Masked head: conditional CE, gradient, and refinement shapes."""
    import torch.nn.functional as F
    batch = _batch()
    model = GuidedRenderer(vocab=32, num_speakers=8, width=64,
                           phone_layers=1, frame_layers=2, dropout=0.0,
                           zq_aux=True, zq_dim=64, mask_aux=True,
                           mask_width=32, mask_layers=1, mask_nhead=4,
                           mask_residual=True)
    model.set_spec_codebooks([torch.randn(64, 64) for _ in range(8)])
    assert float(model.mask_codebooks.abs().sum()) > 0
    assert model.mask_head.cond.weight.shape[1] == 64 + 2 * 64
    out = model(**_inputs(batch), pitch_targets=batch["pitch_codes"])
    B, T = batch["frame_mask"].shape
    spec_t = batch["spec_codes"].permute(0, 2, 1)
    pitch_t = batch["pitch_codes"].permute(0, 2, 1)
    m = torch.zeros(B, T, 10, dtype=torch.bool)
    m[..., 0] = True
    m[..., 8] = True
    sl, pl = model.mask_logits(out["hidden"], out["zq_pred"], spec_t,
                               pitch_t, m)
    assert sl[0].shape == (B, T, 64)
    assert pl[0].shape == (B, T, 128)
    loss = (F.cross_entropy(sl[0].view(B, T, -1)[m[..., 0]],
                            spec_t[..., 0][m[..., 0]])
            + F.cross_entropy(pl[0].view(B, T, -1)[m[..., 8]],
                              pitch_t[..., 0][m[..., 8]]))
    loss.backward()
    assert any(p.grad is not None for p in model.mask_head.parameters())
    with torch.no_grad():
        sc, pc = model.refine_codes(out["hidden"], out["zq_pred"],
                                    out["spec_logits"], out["pitch_logits"],
                                    steps=2, frac=0.5)
    assert sc.shape == (B, T, 8) and pc.shape == (B, 2, T)
    # temperature must actually sample (regression guard: it used to be dead)
    with torch.no_grad():
        torch.manual_seed(0)
        g1, _ = model.refine_codes(out["hidden"], out["zq_pred"],
                                   out["spec_logits"], out["pitch_logits"],
                                   steps=4, frac=1.0, temperature=2.0)
        torch.manual_seed(1)
        g2, _ = model.refine_codes(out["hidden"], out["zq_pred"],
                                   out["spec_logits"], out["pitch_logits"],
                                   steps=4, frac=1.0, temperature=2.0)
        torch.manual_seed(0)
        d1, _ = model.refine_codes(out["hidden"], out["zq_pred"],
                                   out["spec_logits"], out["pitch_logits"],
                                   steps=4, frac=1.0, temperature=0.0)
        torch.manual_seed(1)
        d2, _ = model.refine_codes(out["hidden"], out["zq_pred"],
                                   out["spec_logits"], out["pitch_logits"],
                                   steps=4, frac=1.0, temperature=0.0)
    assert torch.equal(d1, d2)
    assert not torch.equal(g1, g2)


def test_frame_neighbors():
    """Temporal-conv neighbours stay inside an item (no cross-item mixing)."""
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    prev, nxt = valid_frame_neighbors(mask)
    assert prev.tolist() == [0, 0, 1, 3, 3], prev
    assert nxt.tolist() == [1, 2, 2, 4, 4], nxt
    dp, dn = dense_frame_neighbors([3, 2], 4)
    # item 0: rows 0..3, item 1: rows 4..7; row 3 and 6/7 are padding
    assert dp[:3].tolist() == [0, 0, 1]
    assert dn[:3].tolist() == [1, 2, 2]
    assert dp[4:6].tolist() == [4, 4]
    assert dn[4:6].tolist() == [5, 5]
    assert dn[3].item() == 3 and dp[7].item() == 7


def test_mask_temporal():
    """Zero-init temporal conv is an identity; gradients reach its taps."""
    batch = _batch()
    common = dict(vocab=32, num_speakers=8, width=64, phone_layers=1,
                  frame_layers=1, dropout=0.0, zq_aux=True, zq_dim=64,
                  mask_aux=True, mask_width=32, mask_layers=2, mask_nhead=4)
    base = GuidedRenderer(**common, mask_temporal=False)
    temp = GuidedRenderer(**common, mask_temporal=True)
    missing = temp.load_state_dict(base.state_dict(), strict=False)
    assert set(missing.missing_keys) == {"mask_head.conv_w", "mask_head.conv_b"}
    base.set_spec_codebooks([torch.randn(64, 64) for _ in range(8)])
    temp.set_spec_codebooks([torch.randn(64, 64) for _ in range(8)])
    # share the codebooks too, so only the conv differs
    temp.mask_codebooks.copy_(base.mask_codebooks)
    B, T = batch["frame_mask"].shape
    spec_t = batch["spec_codes"].permute(0, 2, 1)
    pitch_t = batch["pitch_codes"].permute(0, 2, 1)
    m = torch.zeros(B, T, 10, dtype=torch.bool)
    m[..., [0, 2, 4, 6, 8]] = True
    nb = dense_frame_neighbors([T, T], T)
    hz = torch.zeros(B, T, 64)
    with torch.no_grad():
        a, _ = base.mask_logits(hz, torch.zeros(B, T, 64), spec_t, pitch_t, m)
    b, _ = temp.mask_logits(hz, torch.zeros(B, T, 64), spec_t, pitch_t, m,
                            neighbors=nb)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-5)
    b[0].sum().backward()
    assert temp.mask_head.conv_w.grad is not None
    assert float(temp.mask_head.conv_w.grad.abs().sum()) > 0


def test_duration_mix():
    """v16: learned intra-word durations are monotone and partition the word."""
    batch = _batch()
    B, T = batch["frame_mask"].shape
    N = batch["phone_ids"].shape[1]
    word_start = torch.zeros(B, 1, dtype=torch.long)
    word_dur = torch.full((B, 1), T, dtype=torch.long)
    phone_word = torch.zeros(B, N, dtype=torch.long)
    model = GuidedRenderer(vocab=32, num_speakers=8, width=64,
                           phone_layers=1, frame_layers=1, dropout=0.0,
                           zq_aux=True, zq_dim=64, duration_mix=True)
    ph = torch.randn(B, N, 64)
    span = 4.0 * word_dur[:, 0].float()
    phone_dur = torch.zeros(B, N)
    for b in range(B):
        n = int(batch["phone_mask"][b].sum())
        phone_dur[b, :n] = span[b] / n
    dur = model.token_durations(ph, batch["phone_mask"], phone_word,
                                word_start, word_dur, phone_dur)
    assert torch.allclose(dur.sum(1), span, atol=1e-4), dur
    # zero-init correction -> exactly the plan's durations
    assert torch.allclose(dur, phone_dur, atol=1e-4)

    out = model(**{k: batch[k] for k in KEYS},
                phone_word=phone_word, word_start=word_start,
                word_dur=word_dur, phone_dur=phone_dur,
                pitch_targets=batch["pitch_codes"])
    assert out["zq_pred"].shape == (B, T, 64)
    out["zq_pred"].sum().backward()
    g = model.dur_head[-1].weight.grad
    assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0


if __name__ == "__main__":
    test_frame_neighbors()
    print("ok  test_frame_neighbors")
    test_mask_temporal()
    print("ok  test_mask_temporal")
    test_duration_mix()
    print("ok  test_duration_mix")
    test_shapes_and_backward()
    print("ok  test_shapes_and_backward")
    test_zq_head()
    print("ok  test_zq_head")
    test_flow_head()
    print("ok  test_flow_head")
    test_zq_codebook_sum()
    print("ok  test_zq_codebook_sum")
    test_zq_quant_cond()
    print("ok  test_zq_quant_cond")
    test_spec_coarse_head()
    print("ok  test_spec_coarse_head")
    test_mask_head()
    print("ok  test_mask_head")
    test_inference_and_parallel_ablation()
    print("ok  test_inference_and_parallel_ablation")
    test_length_is_exact()
    print("ok  test_length_is_exact")
    m = GuidedRenderer(vocab=1024, num_speakers=8192, width=512,
                       phone_layers=4, frame_layers=6,
                       phone_attn_layers=1, frame_attn_layers=2)
    n = sum(p.numel() for p in m.parameters())
    print(f"default 512/4+6 + attn 1/2 renderer: {n / 1e6:.1f} M params")
    m = GuidedRenderer(vocab=1024, num_speakers=8192, width=768,
                       phone_layers=8, frame_layers=8)
    n = sum(p.numel() for p in m.parameters())
    print(f"       768/8+8 renderer: {n / 1e6:.1f} M params")
    print("renderer tests passed")
