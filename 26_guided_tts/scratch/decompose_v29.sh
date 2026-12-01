#!/usr/bin/env bash
# Decompose v29: is the win from the voicing source or the contour smoothing,
# and does it survive when voicing is derived from the TEXT (planner-emittable)?
#
#   v30_lex  : PLAN_VOICING=lex  (token -> ARPAbet -> voicing), smoothing on
#   v31_nosm : PLAN_VOICING=f0,  PLAN_SMOOTH=0
# Both use the v21 recipe; v29 (f0 + smoothing) is the third cell of the 2x2.
set -u
cd "$(dirname "$0")/.." || exit 1
PID="${1:-}"
say() { echo "[dec $(date +%H:%M)] $*"; }

if [ -n "$PID" ]; then
  say "waiting for $PID"
  while kill -0 "$PID" 2>/dev/null; do sleep 30; done
fi

V="--width 512 --phone-layers 4 --frame-layers 6 --phone-attn-layers 1 --frame-attn-layers 2 --nhead 8 --depth-ar-pitch --no-f0-aux --no-phone-aux --zq-aux --zq-weight 5.0 --zq-dim 1024 --mask-aux --mask-weight 0.5 --mask-width 384 --mask-layers 2 --mask-nhead 8 --no-mask-residual --duration-mix --dur-tau 1.0 --corpora genshin_full mlp --epochs 16 --batch-size 16 --lr 3e-4 --weight-decay 0.01 --warmup 1000 --grad-clip 1.0 --num-workers 4 --seed 0 --amp --device cuda:0 --max-frames 400 --limit-val 400 --audio-every 0 --log-every 100 --val-every 1 --require-cache"

build() {          # build <dir> <extra env...>
  local dir="$1"; shift
  say "build $dir ($*)"
  for fl in train val; do
    env "$@" python -u scratch/build_plan_cache.py \
        --filelists "data/genshin_plus_extras/${fl}_stage2.txt" \
        --cache-dir "$dir" --corpora genshin_full mlp \
        >> logs/dec_plancache.log 2>&1
  done
}

evalrun() {        # evalrun <run> <cache> <ckpt> <tag> <flags...>
  local run="$1" cache="$2" ck="$3" tag="$4"; shift 4
  say "eval $run $tag ($cache)"
  python -u eval_renderer.py --checkpoint "$ck" --cache-dir "$cache" \
      --require-cache --num-items 120 --batch-size 8 "$@" \
      --out "samples/${run}_${tag}" > "logs/eval_${run}_${tag}.log" 2>&1
  grep -E "^WER generated" "logs/eval_${run}_${tag}.log"
}

sweep() {          # sweep <run> <cache> <ckpt>
  local run="$1" cache="$2" ck="$3"
  evalrun "$run" "$cache" "$ck" mean        --decode zq
  evalrun "$run" "$cache" "$ck" mean_greedy --decode zq --greedy
  evalrun "$run" "$cache" "$ck" refine      --mask-steps 4 --mask-frac 0.8
  evalrun "$run" "$cache" "$ck" full        --mask-steps 8 --mask-frac 1.0 \
          --mask-schedule cosine
}

build plans_v3lex  PLAN_VOICING=lex PLAN_SMOOTH=1
build plans_v3nosm PLAN_VOICING=f0  PLAN_SMOOTH=0

say "v29 zero-shot on the lexical-voicing plans (plan-source control)"
evalrun renderer_v29_voice plans_v3lex checkpoints/renderer_v29_voice/last.ckpt \
        lex_zeroshot --decode zq --greedy

say "training v30_lex"
PLAN_VOICING=lex PLAN_SMOOTH=1 python -u train_renderer.py $V \
    --cache-dir plans_v3lex --out checkpoints/renderer_v30_lex \
    > logs/train_v30_lex.out 2>&1
say "v30 exit=$?"
sweep renderer_v30_lex plans_v3lex checkpoints/renderer_v30_lex/last.ckpt

say "training v31_nosm"
PLAN_VOICING=f0 PLAN_SMOOTH=0 python -u train_renderer.py $V \
    --cache-dir plans_v3nosm --out checkpoints/renderer_v31_nosm \
    > logs/train_v31_nosm.out 2>&1
say "v31 exit=$?"
sweep renderer_v31_nosm plans_v3nosm checkpoints/renderer_v31_nosm/last.ckpt

say "complete"
