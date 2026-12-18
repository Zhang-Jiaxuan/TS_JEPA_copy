#!/usr/bin/env bash
set -euo pipefail

# 将本脚本放在包含 phase1_experiment.py 的仓库根目录。
cd "$(dirname "${BASH_SOURCE[0]}")"

# 空格分隔，可通过环境变量覆盖。
read -r -a GPU_LIST <<< "${GPUS:-0 1 2 3 4 5 6 7}"
read -r -a SEED_LIST <<< "${SEEDS:-2024 2026}"
read -r -a DATASET_LIST <<< "${DATASETS:-weather ETTh1 ETTh2 ETTm1 ETTm2}"
# read -r -a GROUP_LIST <<< "${GROUPS:-no_loss2 no_pm no_match matched_pm}"
read -r -a GROUP_LIST <<< "${ABLATION_GROUPS:-no_loss2 no_pm no_match matched_pm}"

ROOT_OUT="${ROOT_OUT:-runs/loss_matching_ablation_val_001}"
EPOCHS="${EPOCHS:-5001}"
EVAL_EPOCHS="${EVAL_EPOCHS:-500}"
BATCH_SIZE="${BATCH_SIZE:-32}"
PRETRAIN_LR="${PRETRAIN_LR:-1e-5}"
EVAL_LR="${EVAL_LR:-1e-4}"

# 多进程运行时避免每个任务占满全部 CPU 线程。
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

if [[ ! -f phase1_experiment.py ]]; then
  echo "错误：当前脚本必须放在仓库根目录。" >&2
  exit 1
fi

if [[ ${#GPU_LIST[@]} -eq 0 || ${#SEED_LIST[@]} -eq 0 ]]; then
  echo "错误：GPUS 和 SEEDS 不能为空。" >&2
  exit 1
fi

# 本脚本直接使用 cuda:0、cuda:1……。
# 不接受会改变 GPU 编号映射的 CUDA_VISIBLE_DEVICES。
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" &&
      "${CUDA_VISIBLE_DEVICES}" != "0,1,2,3,4,5,6,7" ]]; then
  echo "错误：当前 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" >&2
  echo "它可能改变 GPU 编号映射。请先核对环境，解除该变量后再运行。" >&2
  exit 1
fi

# 排除重复 GPU；避免意外在同一张卡上启动多个 worker。
declare -A SEEN_GPUS=()
for gpu in "${GPU_LIST[@]}"; do
  if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
    echo "错误：非法 GPU 编号：$gpu" >&2
    exit 1
  fi
  if [[ -n "${SEEN_GPUS[$gpu]:-}" ]]; then
    echo "错误：GPU 编号重复：$gpu" >&2
    exit 1
  fi
  SEEN_GPUS[$gpu]=1
done

for seed in "${SEED_LIST[@]}"; do
  if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
    echo "错误：非法种子：$seed" >&2
    exit 1
  fi
done

# 检查 PyTorch 是否能看到所选 CUDA 设备。
python - "${GPU_LIST[@]}" <<'PY'
import sys
import torch

ids = [int(x) for x in sys.argv[1:]]
if not torch.cuda.is_available():
    raise SystemExit("错误：PyTorch 无法使用 CUDA。")

count = torch.cuda.device_count()
print(f"PyTorch 可见 GPU 数量：{count}")
for gpu in ids:
    if gpu >= count:
        raise SystemExit(f"错误：cuda:{gpu} 不可用；可见设备数为 {count}")
    print(f"  cuda:{gpu}: {torch.cuda.get_device_name(gpu)}")
PY

# 创建前拒绝已有目录，防止覆盖结果。
if [[ -e "$ROOT_OUT" ]]; then
  echo "错误：输出目录已存在：$ROOT_OUT" >&2
  echo "请通过 ROOT_OUT 指定新目录。" >&2
  exit 1
fi

# 检查用户输入的数据集和配置名。
for dataset in "${DATASET_LIST[@]}"; do
  case "$dataset" in
    weather|ETTh1|ETTh2|ETTm1|ETTm2) ;;
    *)
      echo "错误：未知数据集：$dataset" >&2
      exit 1
      ;;
  esac
done

for group in "${GROUP_LIST[@]}"; do
  case "$group" in
    no_loss2|no_pm|no_match|matched_pm) ;;
    *)
      echo "错误：未知配置：$group" >&2
      exit 1
      ;;
  esac
done

# 每行：dataset group seed loss2_weight pm_weight
TASKS=()

for dataset in "${DATASET_LIST[@]}"; do
  case "$dataset" in
    weather|ETTh1|ETTh2) weight="1.0" ;;
    ETTm1) weight="0.003" ;;
    ETTm2) weight="0.01" ;;
  esac

  for group in "${GROUP_LIST[@]}"; do
    case "$group" in
      no_loss2)
        loss2="0"
        pm="1.0"
        ;;
      no_pm)
        loss2="$weight"
        pm="0"
        ;;
      no_match)
        loss2="0"
        pm="0"
        ;;
      matched_pm)
        # 三个权重为 1.0 的数据集与已有 V-anchor 相同。
        if [[ "$weight" == "1.0" ]]; then
          continue
        fi
        loss2="$weight"
        pm="$weight"
        ;;
    esac

    for seed in "${SEED_LIST[@]}"; do
      TASKS+=("$dataset $group $seed $loss2 $pm")
    done
  done
done

if [[ ${#TASKS[@]} -eq 0 ]]; then
  echo "错误：没有生成任务，请检查 DATASETS 和 GROUPS。" >&2
  exit 1
fi

mkdir -p "$ROOT_OUT"
cp "${BASH_SOURCE[0]}" "$ROOT_OUT/launcher.sh"

{
  echo "gpus=${GPU_LIST[*]}"
  echo "seeds=${SEED_LIST[*]}"
  echo "datasets=${DATASET_LIST[*]}"
  echo "groups=${GROUP_LIST[*]}"
  echo "epochs=$EPOCHS"
  echo "eval_epochs=$EVAL_EPOCHS"
  echo "batch_size=$BATCH_SIZE"
  echo "pretrain_lr=$PRETRAIN_LR"
  echo "eval_lr=$EVAL_LR"
  echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
  echo "MKL_NUM_THREADS=$MKL_NUM_THREADS"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
} > "$ROOT_OUT/launcher_config.txt"

{
  printf 'dataset\tgroup\tseed\tloss2_weight\tpm_weight\n'
  for task in "${TASKS[@]}"; do
    read -r dataset group seed loss2 pm <<< "$task"
    printf '%s\t%s\t%s\t%s\t%s\n' \
      "$dataset" "$group" "$seed" "$loss2" "$pm"
  done
} > "$ROOT_OUT/tasks.tsv"

run_one() {
  local gpu="$1"
  local dataset="$2"
  local group="$3"
  local seed="$4"
  local loss2_weight="$5"
  local pm_weight="$6"

  local group_dir="${ROOT_OUT}/${dataset}/${group}"
  local out="${group_dir}/jobs/seed_${seed}"
  local log="${group_dir}/logs/seed_${seed}.log"

  mkdir -p "${group_dir}/jobs" "${group_dir}/logs"

  echo "[GPU ${gpu}] START ${dataset}/${group}/seed=${seed}"

  # $out 不能预先创建：phase1_experiment.py 会自行创建它。
  if python -u phase1_experiment.py \
    --datasets "$dataset" \
    --seeds "$seed" \
    --modes v \
    --output "$out" \
    --device "cuda:${gpu}" \
    --fail-fast \
    --eval-split val \
    --epochs "$EPOCHS" \
    --eval-epochs "$EVAL_EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --pretrain-lr "$PRETRAIN_LR" \
    --eval-lr "$EVAL_LR" \
    --loss2-weight "$loss2_weight" \
    --pm-weight "$pm_weight" \
    --loss3-weight 0.01 \
    --warmup-epochs 5 \
    --var-encoder-weight 0 \
    --var-prior-weight 0 \
    --var-target-std 0.1 \
    --ablation none \
    --diag-every 1000 \
    --print-every 1000 \
    > "$log" 2>&1
  then
    echo "[GPU ${gpu}] SUCCESS ${dataset}/${group}/seed=${seed}"
    return 0
  else
    local code=$?
    echo "[GPU ${gpu}] FAILED ${dataset}/${group}/seed=${seed} (exit=${code})" >&2
    echo "  日志：$log" >&2
    return "$code"
  fi
}

worker() {
  local worker_index="$1"
  local gpu="$2"
  local worker_count="${#GPU_LIST[@]}"
  local failed=0
  local index dataset group seed loss2 pm

  # 静态轮询分配：每张 GPU 只运行一个任务，避免同卡并发。
  for ((index=worker_index; index<${#TASKS[@]}; index+=worker_count)); do
    read -r dataset group seed loss2 pm <<< "${TASKS[$index]}"

    if ! run_one "$gpu" "$dataset" "$group" "$seed" "$loss2" "$pm"; then
      failed=$((failed + 1))
    fi
  done

  echo "[GPU ${gpu}] worker 完成，失败任务数：${failed}"
  [[ "$failed" -eq 0 ]]
}

echo
echo "任务数：${#TASKS[@]}"
echo "GPU：${GPU_LIST[*]}"
echo "输出目录：$ROOT_OUT"
echo "任务表：$ROOT_OUT/tasks.tsv"
echo

pids=()
for ((i=0; i<${#GPU_LIST[@]}; i++)); do
  worker "$i" "${GPU_LIST[$i]}" &
  pids+=("$!")
done

failed_workers=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed_workers=$((failed_workers + 1))
  fi
done

echo
if [[ "$failed_workers" -gt 0 ]]; then
  echo "运行结束：${failed_workers} 个 worker 包含失败任务。" >&2
  echo "请查看各配置下 logs/ 和对应运行目录的 status.json。" >&2
  exit 1
fi

echo "全部任务成功完成。结果目录：$ROOT_OUT"