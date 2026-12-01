#!/usr/bin/env bash
# Chain: wait for the pq/subprog chain, re-eval v21 under the same suite, then
# train + eval the mask-head consistency arm (v27).
set -u
cd "$(dirname "$0")/.." || exit 1

V="--width 512 --phone-layers 4 --frame-layers 6 --phone-attn-layers 1 --frame-attn-layers 2 --nhead 8 --depth-ar-pitch --no-f0-aux --no-phone-aux --zq-aux --zq-weight 5.0 --zq-dim 1024 --mask-aux --mask-weight 0.5 --mask-width 384 --mask-layers 2 --mask-nhead 8 --no-mask-residual --duration-mix --dur-tau 1.0 --cache-dir plans_ctc --require-cache --corpora genshin_full mlp --epochs 16 --batch-size 16 --lr 3e-4 --weight-decay 0.01 --warmup 1000 --grad-clip 1.0 --num-workers 4 --seed 0 --amp --device cuda:0 --max-frames 400 --limit-val 400 --audio-every 0 --log-every 100 --val-every 1"

PID="${1:-}"
if [ -n "$PID" ]; then
  echo "[maskfix] waiting for $PID"
  while kill -0 "$PID" 2>/dev/null; do sleep 30; done
fi

echo "[maskfix] re-evaluating v21 on the same suite (paired baseline)"
bash scratch/run_eval_suite.sh renderer_v21_repair

echo "[maskfix] training v27_maskconsistent"
python -u train_renderer.py $V --mask-consistent \
    --out checkpoints/renderer_v27_maskconsistent \
    > logs/train_v27_maskconsistent.out 2>&1
echo "[maskfix] v27 train exit=$?"

bash scratch/run_eval_suite.sh renderer_v27_maskconsistent
echo "[maskfix] complete"
