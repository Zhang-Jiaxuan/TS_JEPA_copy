#!/usr/bin/env bash
set -euo pipefail

# 切换到脚本所在的仓库目录
cd "$(dirname "$0")"
mkdir -p runs

# 两个学习率顺序执行；每一组内部使用 GPU 4、6、7 并行。
# 如果第一组失败，set -e 会停止启动第二组。
for lr in 1e-7 1e-5; do
  output="runs/phase1_parallel_lr_${lr}"

  echo "========== START pretrain_lr=${lr} =========="

  python -u phase1_parallel.py \
    --gpus 4 6 7 \
    --datasets weather ETTh1 ETTm1 \
    --seeds 42 123 2025 \
    --output "$output" \
    -- \
    --epochs 5001 \
    --eval-epochs 500 \
    --batch-size 32 \
    --pretrain-lr "$lr" \
    --eval-lr 1e-4 \
    --mask-ratio 0.7 \
    --embed-dim 128 \
    --encoder-nhead 2 \
    --encoder-layers 1 \
    --predictor-embed 128 \
    --predictor-nhead 2 \
    --predictor-layers 1 \
    --stat-dim 32 \
    --loss2-weight 1.0 \
    --pm-weight 1.0 \
    --loss3-weight 0.01 \
    --warmup-epochs 5 \
    --diag-every 100 \
    --print-every 10

  echo "========== DONE pretrain_lr=${lr} =========="
done

echo "Both learning-rate experiments completed."