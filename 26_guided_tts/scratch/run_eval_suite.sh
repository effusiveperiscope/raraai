#!/usr/bin/env bash
# One eval sweep for an ablation checkpoint, on the repaired CTC val cache.
#
#   scratch/run_eval_suite.sh renderer_v25_pq
#
# Writes samples/<name>_{mean,mean_greedy,refine,full} and logs the WER lines.
set -u
cd "$(dirname "$0")/.." || exit 1
RUN="$1"
CK="checkpoints/$RUN/best.ckpt"
[ -f "$CK" ] || { echo "no checkpoint $CK"; exit 1; }

common=(--checkpoint "$CK" --cache-dir plans_ctc_val --require-cache
        --num-items 120 --batch-size 8)

run() {
  local tag="$1"; shift
  local out="samples/${RUN}_${tag}"
  echo "=== $RUN $tag -> $out"
  python -u eval_renderer.py "${common[@]}" --out "$out" "$@" \
      > "logs/eval_${RUN}_${tag}.log" 2>&1
  grep -E "^WER generated|^WER oracle" "logs/eval_${RUN}_${tag}.log"
}

run mean        --decode zq
run mean_greedy --decode zq --greedy
run refine      --mask-steps 4 --mask-frac 0.8
run full        --mask-steps 8 --mask-frac 1.0 --mask-schedule cosine
