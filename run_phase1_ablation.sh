#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p runs

# 可通过环境变量覆盖，便于先做 smoke test。
# 示例：
# EPOCHS=2 EVAL_EPOCHS=2 OUT_PREFIX=runs/ablation_smoke \
#   bash run_phase1_ablation.sh
EPOCHS="${EPOCHS:-5001}"
EVAL_EPOCHS="${EVAL_EPOCHS:-500}"
OUT_PREFIX="${OUT_PREFIX:-runs/ablation_val_lr_1e-5}"
PRETRAIN_LR="${PRETRAIN_LR:-1e-5}"

GPUS=(3 4 7)
DATASETS=(weather ETTm1)
SEEDS=(42 123)

run_config() {
  local name="$1"
  local mode="$2"
  local loss2="$3"
  local pm="$4"
  local var_encoder="$5"
  local var_prior="$6"

  local out="${OUT_PREFIX}_${name}"

  echo
  echo "========== START ${name} =========="
  echo "Output: ${out}"

  python -u phase1_parallel.py \
    --gpus "${GPUS[@]}" \
    --datasets "${DATASETS[@]}" \
    --seeds "${SEEDS[@]}" \
    --output "$out" \
    -- \
    --modes "$mode" \
    --eval-split val \
    --epochs "$EPOCHS" \
    --eval-epochs "$EVAL_EPOCHS" \
    --batch-size 32 \
    --pretrain-lr "$PRETRAIN_LR" \
    --eval-lr 1e-4 \
    --mask-ratio 0.7 \
    --embed-dim 128 \
    --encoder-nhead 2 \
    --encoder-layers 1 \
    --predictor-embed 128 \
    --predictor-nhead 2 \
    --predictor-layers 1 \
    --stat-dim 32 \
    --loss2-weight "$loss2" \
    --pm-weight "$pm" \
    --loss3-weight 0.01 \
    --warmup-epochs 5 \
    --var-encoder-weight "$var_encoder" \
    --var-prior-weight "$var_prior" \
    --var-target-std 0.1 \
    --diag-every 100 \
    --print-every 10

  echo "========== DONE ${name} =========="
}

# 同一新归一化/验证协议下的 baseline 和 V0。
run_config baseline baseline 1.0 1.0 0.0 0.0
run_config v0       v        1.0 1.0 0.0 0.0

# 每个实验仅相对 V0 改变一个因素。
run_config loss2_0p1  v 0.1  1.0 0.0 0.0
run_config loss2_0p01 v 0.01 1.0 0.0 0.0
run_config no_pm      v 1.0  0.0 0.0 0.0
run_config var_enc    v 1.0  1.0 0.1 0.0
run_config var_prior  v 1.0  1.0 0.0 0.1

echo
echo "All ablation configurations completed."