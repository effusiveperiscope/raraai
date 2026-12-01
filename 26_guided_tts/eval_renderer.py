"""Decode a trained renderer and measure WER + plan adherence.

This is the only script that can answer the project's actual question.  Code CE
is reported by training but cannot see prosody; here we synthesise audio through
the frozen stage-1 Generator and compare:

* **intelligibility** -- ASR WER against the source transcript, plus an oracle
  decode of the ground-truth codes through the same vocoder (the codec floor);
* **pitch adherence** -- generated f0 vs the plan's contour (correlation and
  cents), and vs the original ``.f0`` (how much micro-prosody was recovered);
* **level adherence** -- generated per-word RMS vs the plan's ``word_db``;
* **duration** -- exact by construction (``len(codes) = plan n_frames``); the
  code tensor is never lengthened or shortened here.

``--register-shift`` and ``--level-shift`` perturb the plan at inference without
changing timing; sweeping them later is the guidance test (a channel that does
not move f0/energy is decoration).

Usage::

    python eval_renderer.py --checkpoint checkpoints/renderer_v1/best.ckpt \
        --num-items 120 --device cuda:0
    # fast check without ASR
    python eval_renderer.py --checkpoint ... --num-items 12 --no-asr
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import shared  # noqa: E402  (adds ../25_transformer to sys.path)
from dataset_plan import PlanDataset, collate_plans  # noqa: E402
from renderer import GuidedRenderer, sample_codes  # noqa: E402
from audio_utils import (codes_to_audio, original_wave, spec_figure,
                         zq_to_audio)  # noqa: E402
from plan import F0_REF_HZ  # noqa: E402
from stage2_wer import (  # noqa: E402
    Asr, apply_wer_reference_audit, code_frame_samples, item_basename,
    load_references, load_sid_map, map_sids, pick_indices,
    resolve_source_filelists, to_16k, wer_diagnostics, wer_summary,
)

MODEL_KEYS = ("phone_ids", "phone_mask", "phone_index", "frame_feats", "sid",
              "frame_mask", "phone_word", "word_start", "word_dur",
              "phone_dur")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def load_model(path: str, device: str) -> tuple[GuidedRenderer, int]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck.get("args", {}) or {}
    # v15 changed the mask-head condition from [hidden, zq] to
    # [hidden, zq, residual]; infer the layout from the saved weight so both
    # generations of checkpoint load.
    w = (ck.get("model") or {}).get("mask_head.cond.weight")
    residual = bool(a.get("mask_residual", False))
    if w is not None:
        residual = int(w.shape[1]) == int(a.get("width", 512)) + 2 * int(
            a.get("zq_dim", 1024))
    model = GuidedRenderer(
        num_speakers=8192,
        width=int(a.get("width", 512)),
        phone_layers=int(a.get("phone_layers", 4)),
        frame_layers=int(a.get("frame_layers", 6)),
        dropout=float(a.get("dropout", 0.1)),
        depth_ar_pitch=bool(a.get("depth_ar_pitch", True)),
        f0_aux=bool(a.get("f0_aux", True)),
        phone_attn_layers=int(a.get("phone_attn_layers", 0)),
        frame_attn_layers=int(a.get("frame_attn_layers", 0)),
        nhead=int(a.get("nhead", 8)),
        phone_aux=bool(a.get("phone_aux", False)),
        zq_aux=bool(a.get("zq_aux", False)),
        zq_dim=int(a.get("zq_dim", 1024)),
        flow_aux=bool(a.get("flow_aux", False)),
        flow_width=int(a.get("flow_width", 384)),
        flow_layers=int(a.get("flow_layers", 3)),
        flow_t_dim=int(a.get("flow_t_dim", 128)),
        flow_target=str(a.get("flow_target", "residual")),
        zq_codebook_sum=bool(a.get("zq_codebook_sum", False)),
        zq_temp=float(a.get("zq_temp", 1.0)),
        zq_quant_cond=bool(a.get("zq_quant_cond", False)),
        spec_coarse_head=bool(a.get("spec_coarse_head", False)),
        mask_aux=bool(a.get("mask_aux", False)),
        mask_width=int(a.get("mask_width", 384)),
        mask_layers=int(a.get("mask_layers", 2)),
        mask_nhead=int(a.get("mask_nhead", 8)),
        mask_residual=residual,
        duration_mix=bool(a.get("duration_mix", False)),
        dur_tau=float(a.get("dur_tau", 1.0)),
        subframe_progress=bool(a.get("subframe_progress", False)),
        mask_temporal=bool(a.get("mask_temporal", False)),
        mask_temporal_attn=bool(a.get("mask_temporal_attn", False)),
        speaker_film=bool(a.get("speaker_film", False)),
        speaker_aux=bool(a.get("speaker_aux", False)),
        pq_aux=bool(a.get("pq_aux", False)),
        pq_dim=int(a.get("pq_dim", 128)),
        pq_quant_cond=bool(a.get("pq_quant_cond", False)),
    )
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    step = int(ck.get("step", 0) or 0)
    print(f"loaded {path} (step {step})")
    return model, step


def _st(hz: np.ndarray) -> np.ndarray:
    return 12.0 * np.log2(np.maximum(hz, 1e-3) / F0_REF_HZ)


def _f0_compare(a_hz: np.ndarray, b_hz: np.ndarray) -> dict | None:
    m = (a_hz > 0) & (b_hz > 0)
    if int(m.sum()) < 20:
        return None
    a, b = _st(a_hz[m]), _st(b_hz[m])
    err = 100.0 * (b - a)
    off = float(np.median(err))
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-4 else float("nan")
    return {"n": int(m.sum()), "corr": corr,
            "abs_c": float(np.median(np.abs(err))),
            "off_c": off,
            "off_removed_c": float(np.median(np.abs(err - off)))}


def _word_db_from_wave(wave: np.ndarray, starts: np.ndarray, durs: np.ndarray,
                       hop: int) -> np.ndarray:
    out = np.full(len(starts), np.nan, dtype=np.float32)
    for w, (s, d) in enumerate(zip(starts, durs)):
        seg = wave[int(s) * hop: int(s + d) * hop]
        if seg.size:
            rms = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64)) + 1e-12))
            out[w] = 20.0 * np.log10(max(rms, 1e-6))
    return out


def _level_compare(plan_db: np.ndarray, gen_db: np.ndarray) -> dict | None:
    ok = np.isfinite(plan_db) & np.isfinite(gen_db)
    if int(ok.sum()) < 4:
        return None
    a, b = plan_db[ok] - np.median(plan_db[ok]), \
        gen_db[ok] - np.median(gen_db[ok])
    if a.std() < 1e-4 or b.std() < 1e-4:
        return None
    corr = float(np.corrcoef(a, b)[0, 1])
    slope = float(np.polyfit(a, b, 1)[0])
    return {"n": int(ok.sum()), "corr": corr, "slope": slope,
            "mae_db": float(np.mean(np.abs(a - b)))}


def _agg(rows: list[dict], key: str) -> dict:
    vals = [r[key] for r in rows if key in r and np.isfinite(r[key])]
    if not vals:
        return {}
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(a.size), "median": float(np.median(a)),
            "p10": float(np.percentile(a, 10)),
            "p90": float(np.percentile(a, 90))}


def _scale_zq(zq: torch.Tensor, lengths, scale: float) -> torch.Tensor:
    """Amplify each clip's temporal deviation from its own mean (detail probe)."""
    out = zq.clone()
    for i, n in enumerate(lengths):
        n = int(n)
        seg = zq[i, :n]
        mid = seg.mean(dim=0, keepdim=True)
        out[i, :n] = mid + (seg - mid) * scale
    return out


def _codes_to_zq(codes: torch.Tensor, codebooks) -> torch.Tensor:
    """``(B,8,T)`` spec codes -> ``(B,T,1024)`` sum of embeddings."""
    z = None
    for q, emb in enumerate(codebooks):
        e = torch.nn.functional.embedding(codes[:, q, :], emb)
        z = e if z is None else z + e
    return z


def _temporal_detail(zq: torch.Tensor, lengths) -> torch.Tensor:
    """Per-clip deviation from the clip's own mean (keeps detail, drops level)."""
    out = zq.clone()
    for i, n in enumerate(lengths):
        n = int(n)
        seg = zq[i, :n]
        out[i, :n] = seg - seg.mean(dim=0, keepdim=True)
    return out


def _quantize_zq(zq: torch.Tensor, codebooks) -> torch.Tensor:
    """Project ``(B,T,1024)`` to the nearest entry of each spec codebook."""
    flat = zq.reshape(-1, zq.shape[-1]).float()
    out = None
    for emb in codebooks:
        idx = torch.cdist(flat, emb.float()).argmin(-1)
        e = emb[idx].reshape(zq.shape)
        out = e if out is None else out + e
    return out


def _generate(model, batch, args):
    """Return ``(codes_or_None, pitch_codes, out)``; None means continuous zq."""
    mask_mode = (model.mask_head is not None
                 and getattr(args, "mask_steps", 0))
    with torch.no_grad():
        out = model(**{k: batch[k] for k in MODEL_KEYS},
                    pitch_targets=None,
                    temperature=0.0 if mask_mode else args.temperature,
                    top_k=0 if mask_mode else args.top_k,
                    dur_jitter=getattr(args, "dur_jitter", 0.0),
                    dur_zero=getattr(args, "dur_ablate", False))
    pitch = out["pitch_codes"]
    if "zq_pred" in out or (model.flow is not None
                            and model.flow_target == "zq"):
        return None, pitch, out
    spec = sample_codes(out["spec_logits"], args.temperature, args.top_k)
    codes = torch.cat([spec.permute(0, 2, 1), pitch], dim=1)     # (B,10,T)
    return codes, pitch, out


@torch.no_grad()
def _decode(net_g, codes: torch.Tensor, sids: torch.Tensor, lengths):
    """``(B,10,T)`` -> per-item ``(audio list, f0 list)`` at their own T."""
    return codes_to_audio(net_g, codes, sids, lengths=lengths, return_f0=True)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--filelist", default="data/genshin_plus_extras/val_stage2.txt")
    ap.add_argument("--cache-dir", default=str(ROOT / "plans"))
    ap.add_argument("--require-cache", action="store_true")
    ap.add_argument("--num-items", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--register-shift", type=float, default=0.0,
                    help="semitones added to the plan's register at inference")
    ap.add_argument("--level-shift", type=float, default=0.0,
                    help="dB added to every word's plan level")
    ap.add_argument("--zq-scale", type=float, default=1.0,
                    help="scale the predicted zq's temporal deviation about "
                         "each clip's mean; >1 restores detail lost to L1 "
                         "regression (diagnostic for a generative head)")
    ap.add_argument("--zq-detail-scale", type=float, default=0.0,
                    help="add sampled spec-code detail (deviation from its own "
                         "clip mean) to zq_pred; the code head carries the "
                         "high-variance detail the L1 head smooths away")
    ap.add_argument("--flow-steps", type=int, default=8,
                    help="Euler steps for the residual flow; 0 disables it")
    ap.add_argument("--flow-scale", type=float, default=1.0,
                    help="scale the sampled flow residual before adding it to "
                         "zq_pred (residual-target checkpoints only)")
    ap.add_argument("--mask-steps", type=int, default=0,
                    help="masked-refinement rounds; 0 disables the mask head")
    ap.add_argument("--mask-frac", type=float, default=0.5,
                    help="fraction of least-confident code tokens to mask")
    ap.add_argument("--mask-temperature", type=float, default=0.0,
                    help="sampling temperature while refilling (0 = argmax)")
    ap.add_argument("--mask-schedule", choices=("linear", "cosine"),
                    default="linear",
                    help="unmasking schedule (cosine fills fewer tokens early)")
    ap.add_argument("--refine-protect", type=int, default=0,
                    help="freeze the first N spec books at the deterministic "
                         "argmax during refine/full decode (the refiner is not "
                         "more accurate than the code head on the coarse books)")
    ap.add_argument("--refine-protect-pitch", action="store_true",
                    help="also freeze the 2 pitch books to the argmax")
    ap.add_argument("--decode", choices=("zq", "codes"), default="zq",
                    help="zq: continuous latent (mean + optional flow); "
                         "codes: argmax/sampled spec codes, always on the "
                         "RVQ codebook lattice")
    ap.add_argument("--quantize", action="store_true",
                    help="project the continuous latent to the nearest "
                         "codebook entry per book before decoding (test "
                         "whether off-lattice samples explain the artefacts)")
    ap.add_argument("--oracle", action="store_true",
                    help="also decode the ground-truth codes (codec floor)")
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--ablate-phones", action="store_true",
                    help="diagnostic: zero the phone embedding input, keeping "
                         "the (uniform) phone_index gather; measures how "
                         "load-bearing phoneme identity is")
    ap.add_argument("--dur-ablate", action="store_true",
                    help="diagnostic: zero the duration head's correction, i.e. "
                         "use the plan's uniform split with the v16 backbone")
    ap.add_argument("--dur-jitter", type=float, default=0.0,
                    help="v16: std of Gaussian noise on the duration logits at "
                         "inference; >0 gives different micro-timing per take")
    ap.add_argument("--save-audio", default=None,
                    help="write gen/oracle/original wavs + manifest.jsonl here")
    ap.add_argument("--audio-logdir", default=None,
                    help="write gen/oracle/original clips to a TensorBoard log dir")
    ap.add_argument("--asr-model", default="Qwen/Qwen3-ASR-0.6B")
    ap.add_argument("--sid-map", default="speaker_map_genshin.json")
    ap.add_argument("--ref-audit", default="data/genshin_plus_extras/"
                    "wer_references_clean.json",
                    help="audit_transcripts.py output; untrusted references "
                         "(prefix_truncated/mismatch/asr_short/...) are dropped "
                         "from the WER set, as in 25_transformer")
    ap.add_argument("--no-ref-audit", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.greedy:
        args.temperature = 0.0
        args.top_k = 0
    torch.manual_seed(args.seed)

    ds = PlanDataset(args.filelist, max_frames=None, train=False,
                     cache_dir=args.cache_dir, require_cache=args.require_cache)
    refs = load_references(resolve_source_filelists(None))
    if not args.no_ref_audit:
        refs = apply_wer_reference_audit(refs, args.ref_audit, mode="drop")
    avail = [i for i in range(len(ds))
             if item_basename(str(ds.items[i]["phone"])) in refs]
    pick = pick_indices(avail, args.num_items)
    sub = Subset(ds, pick)
    loader = DataLoader(sub, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_plans)
    print(f"eval: {len(sub)} items with references of {len(ds)} in the list")

    model, ckpt_step = load_model(args.checkpoint, args.device)
    if args.ablate_phones:
        emb = model.phone_emb
        emb.forward = lambda idx, *a, **k: torch.zeros(
            *idx.shape, emb.embedding_dim, device=idx.device,
            dtype=emb.weight.dtype)
        print("ablation: phone embedding zeroed (phone_index gather kept)")
    net_g, cfg = shared.build_stage1(device=args.device)
    codebooks = [l.codebook.detach()
                 for l in net_g.codec.quantizer.codebook.layers]
    if model.mask_head is not None or getattr(model, "zq_codebook_sum", False):
        model.set_spec_codebooks(codebooks)
    sr = int(cfg.data.sampling_rate)
    hop = code_frame_samples(net_g)
    sid_map = load_sid_map(args.sid_map)
    asr = None if args.no_asr else Asr(args.asr_model, args.device, "English")
    writer = None
    if args.audio_logdir:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=args.audio_logdir)
            print(f"tensorboard audio -> {args.audio_logdir} (step {ckpt_step})")
        except Exception as exc:  # noqa: BLE001
            print(f"tensorboard unavailable: {exc}")

    rows: list[dict] = []
    oracle_rows: list[dict] = []
    manifest: list[dict] = []
    pairs: list[tuple[str, str]] = []
    oracle_pairs: list[tuple[str, str]] = []

    for batch in loader:
        paths = batch["paths"]
        batch = {k: (v.to(args.device) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        # plan perturbations (guidance test): only the conditioning changes,
        # every duration/phone/segment stays the same
        if args.register_shift:
            batch["frame_feats"][..., 3] += args.register_shift
        if args.level_shift:
            batch["frame_feats"][..., 2] += args.level_shift

        codes, pitch, out = _generate(model, batch, args)
        gt_codes = torch.cat([batch["spec_codes"], batch["pitch_codes"]], dim=1)
        sids = torch.tensor(map_sids(batch["sid"].tolist(), sid_map),
                            dtype=torch.long, device=args.device)
        lengths = batch["lengths"].tolist()

        if codes is None:
            if model.mask_head is not None and args.mask_steps:
                spec_c, pitch_c = model.refine_codes(
                    out["hidden"], out["zq_pred"], out["spec_logits"],
                    out["pitch_logits"], steps=args.mask_steps,
                    frac=args.mask_frac, temperature=args.mask_temperature,
                    schedule=args.mask_schedule, lengths=lengths,
                    protect=args.refine_protect,
                    protect_pitch=args.refine_protect_pitch)
                codes = torch.cat([spec_c.permute(0, 2, 1), pitch_c], dim=1)
                wavs, f0s = codes_to_audio(net_g, codes, sids,
                                           lengths=lengths, return_f0=True)
            else:
                if (model.flow is not None and model.flow_target == "zq"
                        and args.flow_steps):
                    zq_pred = model.sample_zq_flow(
                        out["hidden"], None, steps=args.flow_steps,
                        frame_mask=batch["frame_mask"])
                else:
                    zq_pred = out["zq_pred"]
                    if model.flow is not None and args.flow_steps:
                        zq_pred = zq_pred + args.flow_scale * model.sample_zq_flow(
                            out["hidden"], zq_pred, steps=args.flow_steps,
                            frame_mask=batch["frame_mask"])
                if args.zq_scale != 1.0:
                    zq_pred = _scale_zq(zq_pred, lengths, args.zq_scale)
                if args.zq_detail_scale:
                    spec = sample_codes(out["spec_logits"], args.temperature,
                                        args.top_k)
                    detail = _temporal_detail(
                        _codes_to_zq(spec.permute(0, 2, 1), codebooks), lengths)
                    zq_pred = zq_pred + args.zq_detail_scale * detail
                if args.decode == "codes":
                    spec = sample_codes(out["spec_logits"], args.temperature,
                                        args.top_k)
                    zq_pred = _codes_to_zq(spec.permute(0, 2, 1), codebooks)
                elif args.quantize:
                    zq_pred = _quantize_zq(zq_pred, codebooks)
                wavs, f0s = zq_to_audio(net_g, zq_pred, pitch, sids,
                                        lengths=lengths, return_f0=True)
        else:
            wavs, f0s = _decode(net_g, codes, sids, lengths)
        if args.oracle:
            owavs, of0s = _decode(net_g, gt_codes, sids, lengths)

        hyps = asr.transcribe(to_16k(wavs, sr)) if asr else [""] * len(wavs)
        oh = asr.transcribe(to_16k(owavs, sr)) if (asr and args.oracle) else [""] * len(wavs)

        for i, path in enumerate(paths):
            n = int(batch["lengths"][i])
            ref = refs[item_basename(path)]
            pairs.append((ref, hyps[i]))
            plan_hz = F0_REF_HZ * np.exp2(
                (float(batch["register_st"][i]) + args.register_shift
                 + batch["pitch_st"][i].cpu().numpy()) / 12.0)
            plan_v = batch["voiced"][i].cpu().numpy()
            plan_hz = np.where(plan_v, plan_hz, 0.0)[: 4 * n]
            gen = f0s[i][: 4 * n]
            gt = batch["f0"][i].cpu().numpy()[: 4 * n]

            wdb = batch["word_db"][i].cpu().numpy() + args.level_shift
            wst = batch["word_start"][i].cpu().numpy()
            wdu = batch["word_dur"][i].cpu().numpy()
            gen_db = _word_db_from_wave(wavs[i], wst, wdu, hop)

            row = {"index": int(batch["index"][i]), "path": path,
                   "n_frames": n, "hyp": hyps[i], "ref": ref,
                   "plan_vs_gen": _f0_compare(plan_hz, gen),
                   "gt_vs_gen": _f0_compare(gt, gen),
                   "level": _level_compare(wdb, gen_db)}
            rows.append(row)

            if args.save_audio or args.audio_logdir:
                import soundfile as sf

                stem = Path(item_basename(path)).stem
                tag = f"{int(batch['index'][i]):05d}_{stem}"
                orig = original_wave(path)

                if args.save_audio:
                    d = Path(args.save_audio)
                    d.mkdir(parents=True, exist_ok=True)

                    def _save(name, wav):
                        w = np.clip(np.nan_to_num(np.asarray(wav, dtype=np.float32)),
                                    -1.0, 1.0)
                        sf.write(str(d / name), w, sr, subtype="PCM_16")

                    _save(f"{tag}_gen.wav", wavs[i])
                    if args.oracle:
                        _save(f"{tag}_oracle.wav", owavs[i])
                    if orig is not None:
                        _save(f"{tag}_orig.wav", orig)

                if writer is not None:
                    import matplotlib.pyplot as plt

                    def _log(kind, wav):
                        w = np.clip(np.nan_to_num(
                            np.asarray(wav, dtype=np.float32)), -1.0, 1.0)
                        writer.add_audio(f"audio/{kind}/{tag}",
                                         torch.from_numpy(w).unsqueeze(0),
                                         global_step=ckpt_step, sample_rate=sr)
                        fig = spec_figure(w, sr, f"{tag} {kind}")
                        writer.add_figure(f"spec/{kind}/{tag}", fig,
                                          global_step=ckpt_step)
                        plt.close(fig)

                    _log("gen", wavs[i])
                    if args.oracle:
                        _log("oracle", owavs[i])
                    if orig is not None:
                        _log("orig", orig)
                        fig = spec_figure(wavs[i], sr, f"{tag} gen-orig",
                                          ref=orig)
                        writer.add_figure(f"spec/diff/{tag}", fig,
                                          global_step=ckpt_step)
                        plt.close(fig)

                manifest.append({"tag": tag, "ref": ref, "hyp": hyps[i],
                                 "path": path, "n_frames": n,
                                 "f0_plan_corr": (row["plan_vs_gen"] or {}).get("corr"),
                                 "f0_gt_corr": (row["gt_vs_gen"] or {}).get("corr"),
                                 "level_corr": (row["level"] or {}).get("corr")})
            if asr and args.oracle:
                oracle_pairs.append((ref, oh[i]))
            if args.oracle:
                oracle_rows.append({
                    "index": int(batch["index"][i]),
                    "gt_vs_oracle": _f0_compare(gt, of0s[i][: 4 * n]),
                    "level_oracle": _level_compare(
                        wdb, _word_db_from_wave(owavs[i], wst, wdu, hop)),
                })

    # ---- report ---------------------------------------------------------- #
    print(f"\nitems {len(rows)}")
    if asr:
        s = wer_summary(pairs)
        print(f"WER generated {100 * s['wer']:.2f}%  "
              f"S{int(s['sub'])} D{int(s['del'])} I{int(s['ins'])}")
        if oracle_pairs:
            o = wer_summary(oracle_pairs)
            print(f"WER oracle    {100 * o['wer']:.2f}%  (codec floor)")

    for key, label in (("plan_vs_gen", "plan f0 vs generated"),
                       ("gt_vs_gen", "true f0 vs generated")):
        vals = [r[key] for r in rows if r[key] and "corr" in r[key]]
        if vals:
            print(f"\n{label} ({len(vals)} clips)")
            for m in ("corr", "abs_c", "off_removed_c"):
                a = _agg(vals, m)
                if a:
                    print(f"  {m:14s} median {a['median']:.3f}  "
                          f"p10 {a['p10']:.3f}  p90 {a['p90']:.3f}")
    regs = [r["plan_vs_gen"]["off_c"] for r in rows
            if r["plan_vs_gen"] and "off_c" in r["plan_vs_gen"]]
    if regs:
        print(f"  pitch offset   median {np.median(regs):+.0f} cents")

    lv = [r["level"] for r in rows if r["level"]]
    if lv:
        print(f"\nword level, plan vs generated ({len(lv)} clips)")
        for m in ("corr", "slope", "mae_db"):
            a = _agg(lv, m)
            if a:
                print(f"  {m:14s} median {a['median']:.3f}  "
                      f"p10 {a['p10']:.3f}  p90 {a['p90']:.3f}")

    if oracle_rows:
        vals = [r["gt_vs_oracle"] for r in oracle_rows
                if r["gt_vs_oracle"] and "corr" in r["gt_vs_oracle"]]
        if vals:
            print(f"\ncodec ceiling, true f0 vs oracle decode ({len(vals)} clips)")
            for m in ("corr", "abs_c", "off_removed_c"):
                a = _agg(vals, m)
                if a:
                    print(f"  {m:14s} median {a['median']:.3f}")

    if args.save_audio:
        d = Path(args.save_audio)
        (d / "manifest.jsonl").write_text(
            "\n".join(json.dumps(m) for m in manifest) + "\n")
        print(f"\naudio {len(manifest)} items -> {d}")

    if writer is not None:
        writer.flush()
        writer.close()

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "checkpoint": args.checkpoint, "args": vars(args),
            "items": len(rows), "rows": rows,
            "oracle_rows": oracle_rows,
        }, indent=1) + "\n")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
