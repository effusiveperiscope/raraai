#!/usr/bin/env bash
# Overnight batch, 2026-12-01.
#   1. 400-item powered eval of v21 / v25_pq / v26_subprog
#   2. zero-training refine ablation: freeze the coarse spec books (protect)
#   3. build v3 plan caches (f0-derived voicing + boundary smoothing)
#   4. train + eval v28_pqhint (pq L1 + the v10-style hint into the pitch logits)
#   5. train + eval v29_voice (same recipe on the v3 plans) + v21 zero-shot on them
set -u
cd "$(dirname "$0")/.." || exit 1

EV="--cache-dir plans_ctc_val --require-cache --batch-size 8"
LOG=logs/night_run.log
say() { echo "[night $(date +%H:%M)] $*"; }

# ---------------------------------------------------------------- 1. 400 items
for RUN in renderer_v21_repair renderer_v26_subprog; do
  for mode in "" "--greedy"; do
    tag="400$( [ -n "$mode" ] && echo _greedy )"
    say "eval $RUN num-items 400 $mode"
    python -u eval_renderer.py --checkpoint "checkpoints/$RUN/best.ckpt" $EV \
        --num-items 400 $mode --out "samples/${RUN}_${tag}" \
        > "logs/eval_${RUN}_${tag}.log" 2>&1
    grep -E "^WER generated" "logs/eval_${RUN}_${tag}.log"
  done
done
say "eval renderer_v25_pq num-items 400 --greedy"
python -u eval_renderer.py --checkpoint checkpoints/renderer_v25_pq/best.ckpt $EV \
    --num-items 400 --greedy --out samples/renderer_v25_pq_400_greedy \
    > logs/eval_renderer_v25_pq_400_greedy.log 2>&1
grep -E "^WER generated" logs/eval_renderer_v25_pq_400_greedy.log

# ------------------------------------------- 2. refine-protect (no retraining)
for prot in 0 2 4; do
  for pp in "" "--refine-protect-pitch"; do
    tag="protect${prot}$( [ -n "$pp" ] && echo _pitch )"
    say "refine protect=$prot $pp"
    python -u eval_renderer.py \
        --checkpoint checkpoints/renderer_v21_repair/best.ckpt $EV \
        --num-items 120 --mask-steps 4 --mask-frac 0.8 \
        --refine-protect "$prot" $pp \
        --save-audio "samples/v21_refine_${tag}" \
        --out "samples/v21_refine_${tag}.json" \
        > "logs/eval_v21_refine_${tag}.log" 2>&1
    grep -E "^WER generated" "logs/eval_v21_refine_${tag}.log"
  done
done

# ------------------------------------------------------- 3. v3 plan caches
say "building plans_ctc_voice (train)"
python -u scratch/build_plan_cache.py \
    --filelists data/genshin_plus_extras/train_stage2.txt \
    --cache-dir plans_ctc_voice --corpora genshin_full mlp \
    >> logs/night_plancache.log 2>&1
say "building plans_ctc_voice_val"
python -u scratch/build_plan_cache.py \
    --filelists data/genshin_plus_extras/val_stage2.txt \
    --cache-dir plans_ctc_voice_val --corpora genshin_full mlp \
    >> logs/night_plancache.log 2>&1

# --------------------------------------------------------- 4. v28 pq + hint
V="--width 512 --phone-layers 4 --frame-layers 6 --phone-attn-layers 1 --frame-attn-layers 2 --nhead 8 --depth-ar-pitch --no-f0-aux --no-phone-aux --zq-aux --zq-weight 5.0 --zq-dim 1024 --mask-aux --mask-weight 0.5 --mask-width 384 --mask-layers 2 --mask-nhead 8 --no-mask-residual --duration-mix --dur-tau 1.0 --corpora genshin_full mlp --epochs 16 --batch-size 16 --lr 3e-4 --weight-decay 0.01 --warmup 1000 --grad-clip 1.0 --num-workers 4 --seed 0 --amp --device cuda:0 --max-frames 400 --limit-val 400 --audio-every 0 --log-every 100 --val-every 1 --require-cache"

say "training v28_pqhint"
python -u train_renderer.py $V --cache-dir plans_ctc --pq-aux --pq-quant-cond \
    --out checkpoints/renderer_v28_pqhint > logs/train_v28_pqhint.out 2>&1
say "v28 exit=$?"
bash scratch/run_eval_suite.sh renderer_v28_pqhint

# --------------------------------------------------- 5. v29 on the v3 plans
say "training v29_voice (v3 plans)"
python -u train_renderer.py $V --cache-dir plans_ctc_voice \
    --out checkpoints/renderer_v29_voice > logs/train_v29_voice.out 2>&1
say "v29 exit=$?"

for tag in mean mean_greedy refine full; do
  case "$tag" in
    mean)       FLAGS="--decode zq" ;;
    mean_greedy) FLAGS="--decode zq --greedy" ;;
    refine)     FLAGS="--mask-steps 4 --mask-frac 0.8" ;;
    full)       FLAGS="--mask-steps 8 --mask-frac 1.0 --mask-schedule cosine" ;;
  esac
  say "eval v29 $tag on v3 val cache"
  python -u eval_renderer.py --checkpoint checkpoints/renderer_v29_voice/best.ckpt \
      --cache-dir plans_ctc_voice_val --require-cache --num-items 120 --batch-size 8 \
      $FLAGS --out "samples/renderer_v29_voice_${tag}" \
      > "logs/eval_renderer_v29_voice_${tag}.log" 2>&1
  grep -E "^WER generated" "logs/eval_renderer_v29_voice_${tag}.log"
done

say "v21 zero-shot on the v3 plans (plan-change control)"
python -u eval_renderer.py --checkpoint checkpoints/renderer_v21_repair/best.ckpt \
    --cache-dir plans_ctc_voice_val --require-cache --num-items 120 --batch-size 8 \
    --greedy --out samples/renderer_v21_repair_v3plans \
    > logs/eval_renderer_v21_v3plans.log 2>&1
grep -E "^WER generated" logs/eval_renderer_v21_v3plans.log

say "complete"
