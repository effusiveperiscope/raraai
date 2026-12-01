#!/usr/bin/env bash
# Capacity arm: is the masked head's deficit a width problem?
#
# Every masked-head experiment so far (v12, v14, v15, v17, v24, v27) used
# d_model 384, 2 transformer layers and a 2x FFN -- 3.6 M of v21's 32.8 M
# params, 6.4 M of v24's 35.6 M -- while down-projecting a 1536-dim condition
# (hidden 512 + zq 1024) to 384.  Nobody has scaled that head.
#
# v32 = v29's recipe, byte-identical plans and data, with the mask head at
# 768/4 (28 M, ~45% of the model).  No temporal module, so this is a pure
# capacity A/B.  The zero-training probe (scratch/hidden_code_probe.py) says a
# wider function of the same hidden does *not* buy per-book identity (MLP
# 0.160 vs linear 0.202 mean exact accuracy, every book), so the prediction is
# better val_mask_ce with no full-mask WER gain -- the v17/v24 pattern again.
# If it does move WER, capacity was the lever all along.
set -u
cd "$(dirname "$0")/.." || exit 1
say() { echo "[cap $(date +%H:%M)] $*"; }

# wait for the after_recovery chain (v28 -> v30_lex -> v31_nosm) to finish
while ! grep -q "\[rec .*\] complete" logs/after_recovery.log 2>/dev/null; do
  if ! pgrep -f "scratch/after_recovery.sh" > /dev/null; then
    say "chain process gone without a 'complete' marker -- continuing anyway"
    break
  fi
  sleep 60
done
say "queue is free"

V="--width 512 --phone-layers 4 --frame-layers 6 --phone-attn-layers 1 --frame-attn-layers 2 --nhead 8 --depth-ar-pitch --no-f0-aux --no-phone-aux --zq-aux --zq-weight 5.0 --zq-dim 1024 --mask-width 768 --mask-layers 4 --mask-nhead 8 --mask-weight 0.5 --no-mask-residual --no-mask-temporal --no-mask-temporal-attn --duration-mix --dur-tau 1.0 --corpora genshin_full mlp --epochs 16 --batch-size 16 --lr 3e-4 --weight-decay 0.01 --warmup 1000 --grad-clip 1.0 --num-workers 4 --seed 0 --amp --device cuda:0 --max-frames 400 --limit-val 400 --audio-every 0 --log-every 100 --val-every 1 --require-cache"

evaluate() {   # evaluate <run> <cache> <ckpt>
  local run="$1" cache="$2" ck="$3" tag
  for spec in "mean --decode zq" "mean_greedy --decode zq --greedy" \
              "refine --mask-steps 4 --mask-frac 0.8" \
              "full --mask-steps 8 --mask-frac 1.0 --mask-schedule cosine"; do
    tag="${spec%% *}"; set -- $spec
    say "eval $run $tag"
    python -u eval_renderer.py --checkpoint "$ck" --cache-dir "$cache" \
        --require-cache --num-items 120 --batch-size 8 "$@" \
        --out "samples/${run}_${tag}" > "logs/eval_${run}_${tag}.log" 2>&1
    grep -E "^WER generated" "logs/eval_${run}_${tag}.log"
  done
}

# v3 plans (f0-derived voicing + smoothing) into a dir holding train *and* val,
# so best.ckpt actually tracks validation (v29's cache had a separate val dir
# and its best.ckpt froze at epoch 1).
say "build plans_v3cap"
for fl in train val; do
  python -u scratch/build_plan_cache.py \
      --filelists "data/genshin_plus_extras/${fl}_stage2.txt" \
      --cache-dir plans_v3cap --corpora genshin_full mlp \
      >> logs/cap_plancache.log 2>&1
done

# in-place control: v29 on the same cache, so the pairing is guaranteed even if
# the rebuilt plans drift at all
say "control sweep (v29 on plans_v3cap)"
evaluate renderer_v29_voice plans_v3cap checkpoints/renderer_v29_voice/last.ckpt

say "train v32_maskbig (mask head 768/4)"
python -u train_renderer.py $V --cache-dir plans_v3cap \
    --out checkpoints/renderer_v32_maskbig > logs/train_v32_maskbig.out 2>&1
say "v32 exit=$?"
evaluate renderer_v32_maskbig plans_v3cap checkpoints/renderer_v32_maskbig/best.ckpt
say "complete"
