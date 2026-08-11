#!/bin/bash
# =====================================================================
# fast_val.sh — 探路版快速评估（4 任务子集）
#
# 默认评估「对角线 + Last 行」共 7 次，快速给出可比的 4x4 矩阵。
# 输出：
#   - 完整评估日志: fast_results/fast_evaluation/<时间戳>.log
#   - 每模型 summary: fast_results/fast4_{N}_*.txt （供 fast_cl_metrics_parser.py 解析）
#
# 用法：
#   bash fast_val.sh                                     # 默认：对角线 + Last 行
#   bash fast_val.sh continual --models 3 --tasks all    # 只看最后模型(索引3)在所有任务上的 Last 行
#   bash fast_val.sh continual --models 0,1,2,3 --tasks all   # 全矩阵（4x4）
#
# ⚠️ FAST_BASE_DIR 必须与 fast_train.sh 的一致（默认都是 checkpoints/fast4）。
#    kvqa_test 是 4 个里最大的测试集，全量评估最慢；嫌慢可临时注释掉相关组合。
# =====================================================================
set -e

# ---------- 解析命令行（语义与 val.sh 一致）----------
export CUDA_VISIBLE_DEVICES=0,1,2,3
MODE="continual"
SELECTED_MODELS=()
SELECTED_TASKS=()

while [[ $# -gt 0 ]]; do
  case $1 in
    pretrained|continual) MODE="$1" ;;
    --models) shift; IFS=',' read -ra SELECTED_MODELS <<< "$1" ;;
    --tasks) shift; IFS=',' read -ra SELECTED_TASKS <<< "$1" ;;
    *) echo "Usage: $0 [pretrained|continual] [--models MODEL_LIST] [--tasks TASK_LIST]"; exit 1 ;;
  esac
  shift
done

# ---------- CAMoE 配置 ----------
export CUDA_VISIBLE_DEVICES=0,1,2,3
GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr -cd ',' | wc -c)
GPUS=$((GPUS + 1))

BASE_MODEL="InternVL2-2B"
PRETRAINED_MODEL_PATH="/data/xiaomeng/large_model/parameter/${BASE_MODEL}"
CONTINUAL_BASE_PATH=${FAST_BASE_DIR:-checkpoints/0811fast4_router}
FAST_PREFIX=${FAST_PREFIX:-fast4}
TXT_DIR="fast_results"
LOG_FILE="fast_results/fast_evaluation/$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$TXT_DIR" "$(dirname "$LOG_FILE")"

# ---------- 任务配置: 任务名:评估数据集:batch_size（顺序 = 训练顺序）----------
TASKS=(
  "vizwiz_caption:caption-vizwiz-val:16"
  "skvg:grouding-skvg-test:8"
  "textcaps:caption-textcaps-val:8"
  "kvqa:vqa-kvqa-test:8"
)

# ---------- 工具函数 ----------
# 模型路径：pretrained → 基座；数字 n (0-based) → 对应任务的训练输出目录
get_model_path() {
  local m=$1
  if [[ "$m" == "pretrained" ]]; then
    echo "$PRETRAINED_MODEL_PATH"
  else
    local task_name=$(echo "${TASKS[$m]}" | cut -d: -f1)
    echo "$CONTINUAL_BASE_PATH/$((m+1))_${BASE_MODEL}-${task_name}"
  fi
}

# 评估单个 (模型, 任务) 组合，并把 summary 行追加到该模型的 txt
run_eval() {
  local model_idx=$1 task_idx=$2
  IFS=: read -r task_name dataset batch <<< "${TASKS[$task_idx]}"
  local model_path
  model_path=$(get_model_path "$model_idx")

  if [[ ! -d "$model_path" ]]; then
    echo "⚠️ Warning: Model directory not found -> $model_path"
    return 0
  fi

  echo "=================================================="
  echo "🚀 Evaluating $(basename "$model_path") on $dataset"
  echo "=================================================="

  # 输出 txt：fast4_{模型序号}_{任务名}.txt，与 fast_cl_metrics_parser.py 匹配
  local txt_file
  if [[ "$model_idx" == "pretrained" ]]; then
    txt_file="$TXT_DIR/${FAST_PREFIX}_base_${BASE_MODEL}.txt"
  else
    local model_task=$(echo "${TASKS[$model_idx]}" | cut -d: -f1)
    txt_file="$TXT_DIR/${FAST_PREFIX}_$((model_idx+1))_${BASE_MODEL}-${model_task}.txt"
  fi

  # tee 到总日志；同时把 evaluate 脚本打印的 summary 行抽取到该模型 txt
  # ⚠️ 不能用 grep -E '^\[' ：evaluate 脚本把 summary 打印在 "write results to file ..." 同行
  #    （多进程输出交错），行首不是 '['，会被漏掉。这里用 grep -oE 从任意位置抽出 ['... 片段。
  GPUS=$GPUS bash /data/xiaomeng/model/CL/InternVL2-CAMoE-SE/internvl_chat/evaluate.sh \
    "$model_path" "$dataset" --dynamic --batch-size "$batch" 2>&1 \
    | tee -a "$LOG_FILE" | grep -aoE "\['[^]]*" >> "$txt_file"

  echo "✔ 结果已追加到 $txt_file"
}

# ---------- 默认组合：对角线 + Last 行 ----------
# 模型索引: 0=vizwiz_caption 1=skvg 2=textcaps 3=kvqa
DEFAULT_PAIRS="0,0 1,1 2,2 3,3 3,0 3,1 3,2"

if [[ ${#SELECTED_MODELS[@]} -eq 0 && ${#SELECTED_TASKS[@]} -eq 0 ]]; then
  # 没传参数 → 默认轻量组合
  for pair in $DEFAULT_PAIRS; do
    IFS=, read -r m t <<< "$pair"
    run_eval "$m" "$t"
  done
else
  # 传了参数 → 按 val.sh 语义做笛卡尔积
  models=()
  tasks=()
  for m in "${SELECTED_MODELS[@]}"; do
    if [[ "$m" == "pretrained" ]]; then
      models+=("pretrained")
    elif [[ "$m" =~ ^[0-3]$ ]]; then
      models+=("$m")
    else
      echo "⚠️ 模型索引 $m 超出范围 [0..3]（fast 实验只有 4 个任务），已忽略"
    fi
  done
  for t in "${SELECTED_TASKS[@]}"; do
    if [[ "$t" == "all" ]]; then
      tasks=(0 1 2 3)
    elif [[ "$t" =~ ^[0-3]$ ]]; then
      tasks+=("$t")
    else
      echo "⚠️ 任务索引 $t 超出范围 [0..3]，已忽略"
    fi
  done
  [[ ${#models[@]} -eq 0 ]] && models=("${!TASKS[@]}")
  [[ ${#tasks[@]} -eq 0 ]] && tasks=("${!TASKS[@]}")

  for m in "${models[@]}"; do
    for t in "${tasks[@]}"; do
      run_eval "$m" "$t"
    done
  done
fi

echo "=================================================="
echo "✅ 评估完成。汇总文件在 $TXT_DIR/"
echo "   运行 python fast_cl_metrics_parser.py 查看 4x4 矩阵"
echo "=================================================="
