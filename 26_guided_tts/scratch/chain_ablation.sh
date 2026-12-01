#!/usr/bin/env bash
# Chain: wait for v25_pq to finish, eval it, then train + eval v26_subprog.
set -u
cd "$(dirname "$0")/.." || exit 1

V="--width 512 --phone-layers 4 --frame-layers 6 --phone-attn-layers 1 --frame-attn-layers 2 --nhead 8 --depth-ar-pitch --no-f0-aux --no-phone-aux --zq-aux --zq-weight 5.0 --zq-dim 1024 --mask-aux --mask-weight 0.5 --mask-width 384 --mask-layers 2 --mask-nhead 8 --no-mask-residual --duration-mix --dur-tau 1.0 --cache-dir plans_ctc --require-cache --corpora genshin_full mlp --epochs 16 --batch-size 16 --lr 3e-4 --weight-decay 0.01 --warmup 1000 --grad-clip 1.0 --num-workers 4 --seed 0 --amp --device cuda:0 --max-frames 400 --limit-val 400 --audio-every 0 --log-every 100 --val-every 1"

echo "[chain] waiting for v25_pq (pid ${1:-none})"
if [ -n "${1:-}" ]; then
  while kill -0 "$1" 2>/dev/null; do sleep 30; done
fi
echo "[chain] v25_pq done, evaluating"
bash scratch/run_eval_suite.sh renderer_v25_pq

echo "[chain] training v26_subprog"
python -u train_renderer.py $V --subframe-progress \
    --out checkpoints/renderer_v26_subprog > logs/train_v26_subprog.out 2>&1
echo "[chain] v26 train exit=$?"

bash scratch/run_eval_suite.sh renderer_v26_subprog
echo "[chain] complete"
