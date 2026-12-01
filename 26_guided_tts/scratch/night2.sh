#!/usr/bin/env bash
# Follow-up batch (2026-12-01, after the cache-version fix).
#   A. v29 (v3 plans) evaluated on its TRAINED weights (best.ckpt was epoch 1
#      because the val plans were built into the wrong dir).
#   B. 400-item powered evals of v21 / v26_subprog / v25_pq.
#   C. refine-protect sweep on v21, v2 plans, audio saved.
#   D. v28_pqhint: pq L1 + the v10-style hint into the pitch logits.
set -u
cd "$(dirname "$0")/.." || exit 1
EV="--cache-dir plans_ctc_val --require-cache --batch-size 8"
say() { echo "[night2 $(date +%H:%M)] $*"; }

# ------------------------------------------------- A. v29 (trained weights)
for tag in mean mean_greedy refine full; do
  case "$tag" in
    mean)        FLAGS="--decode zq" ;;
    mean_greedy) FLAGS="--decode zq --greedy" ;;
    refine)      FLAGS="--mask-steps 4 --mask-frac 0.8" ;;
    full)        FLAGS="--mask-steps 8 --mask-frac 1.0 --mask-schedule cosine" ;;
  esac
  say "eval v29 last.ckpt $tag"
  python -u eval_renderer.py --checkpoint checkpoints/renderer_v29_voice/last.ckpt \
      --cache-dir plans_ctc_voice_val --require-cache --num-items 120 --batch-size 8 \
      $FLAGS --out "samples/renderer_v29_voice_${tag}" \
      > "logs/eval_renderer_v29_voice_${tag}.log" 2>&1
  grep -E "^WER generated|^WER oracle" "logs/eval_renderer_v29_voice_${tag}.log"
done

# --------------------------------------------------------- B. 400-item evals
for RUN in renderer_v21_repair renderer_v26_subprog; do
  for mode in "" "--greedy"; do
    tag="400$( [ -n "$mode" ] && echo _greedy )"
    say "eval $RUN 400 $mode"
    python -u eval_renderer.py --checkpoint "checkpoints/$RUN/best.ckpt" $EV \
        --num-items 400 $mode --out "samples/${RUN}_${tag}" \
        > "logs/eval_${RUN}_${tag}.log" 2>&1
    grep -E "^WER generated" "logs/eval_${RUN}_${tag}.log"
  done
done
say "eval renderer_v25_pq 400 --greedy"
python -u eval_renderer.py --checkpoint checkpoints/renderer_v25_pq/best.ckpt $EV \
    --num-items 400 --greedy --out samples/renderer_v25_pq_400_greedy \
    > logs/eval_renderer_v25_pq_400_greedy.log 2>&1
grep -E "^WER generated" logs/eval_renderer_v25_pq_400_greedy.log

# --------------------------------------------------- C. refine-protect sweep
for prot in 0 2 4; do
  for pp in "" "--refine-protect-pitch"; do
    tag="protect${prot}$( [ -n "$pp" ] && echo _pitch )"
    say "refine protect=$prot $pp"
    python -u eval_renderer.py --checkpoint checkpoints/renderer_v21_repair/best.ckpt \
        $EV --num-items 120 --mask-steps 4 --mask-frac 0.8 \
        --refine-protect "$prot" $pp --save-audio "samples/v21_refine_${tag}" \
        --out "samples/v21_refine_${tag}.json" \
        > "logs/eval_v21_refine_${tag}.log" 2>&1
    grep -E "^WER generated" "logs/eval_v21_refine_${tag}.log"
  done
done

# ------------------------------------------------------------- D. v28 pqhint
V="--width 512 --phone-layers 4 --frame-layers 6 --phone-attn-layers 1 --frame-attn-layers 2 --nhead 8 --depth-ar-pitch --no-f0-aux --no-phone-aux --zq-aux --zq-weight 5.0 --zq-dim 1024 --mask-aux --mask-weight 0.5 --mask-width 384 --mask-layers 2 --mask-nhead 8 --no-mask-residual --duration-mix --dur-tau 1.0 --corpora genshin_full mlp --epochs 16 --batch-size 16 --lr 3e-4 --weight-decay 0.01 --warmup 1000 --grad-clip 1.0 --num-workers 4 --seed 0 --amp --device cuda:0 --max-frames 400 --limit-val 400 --audio-every 0 --log-every 100 --val-every 1 --require-cache"
say "training v28_pqhint"
python -u train_renderer.py $V --cache-dir plans_ctc --pq-aux --pq-quant-cond \
    --out checkpoints/renderer_v28_pqhint > logs/train_v28_pqhint.out 2>&1
say "v28 exit=$?"
bash scratch/run_eval_suite.sh renderer_v28_pqhint
say "complete"
