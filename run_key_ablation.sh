#!/usr/bin/env bash
set -euo pipefail

# 按实际资源修改。
GPUS=(0 1 2 3)
SEEDS=(2024 2026)

# 必须是新的目录名；不要使用先前实验的输出目录。
ROOT_OUT="runs/key_ablation_val_001"

# 与上一轮候选实验保持一致。
EPOCHS=5001
EVAL_EPOCHS=500

if [[ -e "$ROOT_OUT" ]]; then
  echo "Output already exists: $ROOT_OUT" >&2
  exit 1
fi

mkdir -p "$ROOT_OUT"

run_group () {
  local dataset="$1"
  local weight="$2"
  local name="$3"
  local ablation="$4"
  local loss3_weight="$5"

  local out="${ROOT_OUT}/${dataset}/${name}"
  mkdir -p "$(dirname "$out")"

  echo "=== ${dataset} / ${name} / loss2=${weight} ==="

  python -u phase1_parallel.py \
    --gpus "${GPUS[@]}" \
    --datasets "$dataset" \
    --seeds "${SEEDS[@]}" \
    --output "$out" \
    -- \
    --modes v \
    --eval-split val \
    --epochs "$EPOCHS" \
    --eval-epochs "$EVAL_EPOCHS" \
    --batch-size 32 \
    --pretrain-lr 1e-5 \
    --eval-lr 1e-4 \
    --loss2-weight "$weight" \
    --pm-weight 1.0 \
    --loss3-weight "$loss3_weight" \
    --warmup-epochs 5 \
    --var-encoder-weight 0 \
    --var-prior-weight 0 \
    --var-target-std 0.1 \
    --diag-every 1000 \
    --print-every 1000 \
    --ablation "$ablation"
}

for item in \
  "weather 1.0" \
  "ETTh1 1.0" \
  "ETTh2 1.0" \
  "ETTm1 0.003" \
  "ETTm2 0.01"
do
  read -r dataset weight <<< "$item"

  run_group "$dataset" "$weight" no_lag       no-lag        0.01
  run_group "$dataset" "$weight" no_loss3     none          0
  run_group "$dataset" "$weight" shuffled_time shuffled-time 0.01
  run_group "$dataset" "$weight" iid_prior    iid-prior     0
done
