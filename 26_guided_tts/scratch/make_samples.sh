#!/usr/bin/env bash
# Listening samples for the v25-v29 batch, on matched 120-item sets.
#   group A: plans_ctc_val (v2), each model in its own training distribution
#   group B: plans_ctc_voice_val (v3), v29 + the v21 zero-shot control
set -u
cd "$(dirname "$0")/.." || exit 1
say() { echo "[samples $(date +%H:%M)] $*"; }

one() {   # one <run> <cache> <ckpt> <tag> <flags...>
  local run="$1" cache="$2" ck="$3" tag="$4"; shift 4
  say "$run $tag"
  python -u eval_renderer.py --checkpoint "$ck" --cache-dir "$cache" \
      --require-cache --num-items 120 --batch-size 8 --greedy "$@" \
      --save-audio "samples/${run}_${tag}" \
      --out "samples/${run}_${tag}.json" \
      > "logs/eval_${run}_${tag}.log" 2>&1
  grep -E "^WER generated" "logs/eval_${run}_${tag}.log"
}

suite() { # suite <run> <cache> <ckpt>
  one "$1" "$2" "$3" mean
  one "$1" "$2" "$3" refine --mask-steps 4 --mask-frac 0.8
  one "$1" "$2" "$3" full   --mask-steps 8 --mask-frac 1.0 --mask-schedule cosine
}

A=plans_ctc_val
suite v21_repair_s     $A checkpoints/renderer_v21_repair/best.ckpt
suite v25_pq           $A checkpoints/renderer_v25_pq/best.ckpt
suite v26_subprog      $A checkpoints/renderer_v26_subprog/best.ckpt
suite v27_maskcons     $A checkpoints/renderer_v27_maskconsistent/best.ckpt

B=plans_ctc_voice_val
suite v29_voice        $B checkpoints/renderer_v29_voice/last.ckpt
suite v21_on_v3plans   $B checkpoints/renderer_v21_repair/best.ckpt

say "building compare page"
python scratch/build_compare_page.py --match 'v21_repair_s|v25_pq|v26_subprog|v27_maskcons|v29_voice|v21_on_v3plans' \
    > logs/build_compare_page.log 2>&1
tail -5 logs/build_compare_page.log
say "complete"
