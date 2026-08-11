#!/bin/bash

set -e

# Parse arguments
MODE="continual"           # pretrained or continual
SELECTED_MODELS=()         # pretrained or continual model
SELECTED_TASKS=()          # task indices or "all"

while [[ $# -gt 0 ]]; do
  case $1 in
    pretrained|continual) MODE="$1" ;;                                          
    --models) shift; IFS=',' read -ra SELECTED_MODELS <<< "$1" ;;            
    --tasks) shift; IFS=',' read -ra SELECTED_TASKS <<< "$1" ;;              
    *) echo "Usage: $0 [pretrained|continual] [--models MODEL_LIST] [--tasks TASK_LIST]"; exit 1 ;;
  esac
  shift
done

# ==========================================
# CAMoE Configuration
# ==========================================
# 启用全部 8 张显卡加速评估
export CUDA_VISIBLE_DEVICES=0,1,2,3 
# export PYTHONPATH=/data/xiaomeng/model/CL/InternVL1-main                            
GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr -cd ',' | wc -c)
GPUS=$((GPUS + 1))

BASE_MODEL="InternVL2-2B"                                                     
# 映射为你真实的预训练基座绝对路径
PRETRAINED_MODEL_PATH="/data/xiaomeng/large_model/parameter/${BASE_MODEL}"
# 映射为你刚才训练脚本保存权重的目录（CAMoE with Shared Expert）
CONTINUAL_BASE_PATH="checkpoints/0731SE01camoe"
LOG_FILE="SE01camoe_results/camoe_evaluation/$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$(dirname "$LOG_FILE")"

# Task configuration: "task_name:evaluation_dataset:batch_size"
TASKS=(
  "vizwiz_caption:caption-vizwiz-val:16"
  "skvg:grouding-skvg-test:8"
  "textcaps:caption-textcaps-val:8"
  "iconqa:vqa-iconqa-test:4"
  "ocrvqa:vqa-ocrvqa-val:8"
  "flickr30k:caption-flickr30k:8"
  "vizwiz:vqa-vizwiz-val:8"
  "kvqa:vqa-kvqa-test:8"
  "pmcvqa:vqa-pmcvqa-test-clean:2" 
)
# Set defaults
case $MODE in
  pretrained)                                                                 
    [[ ${#SELECTED_MODELS[@]} -eq 0 ]] && SELECTED_MODELS=(pretrained)
    [[ ${#SELECTED_TASKS[@]} -eq 0 ]] && SELECTED_TASKS=(all)
    ;;
  continual)                                                                  
    [[ ${#SELECTED_MODELS[@]} -eq 0 ]] && SELECTED_MODELS=(0 1 2 3 4 5 6 7 8)
    [[ ${#SELECTED_TASKS[@]} -eq 0 ]] && SELECTED_TASKS=(all)
    ;;
  *)                                                                          
    [[ ${#SELECTED_MODELS[@]} -eq 0 ]] && SELECTED_MODELS=(1)
    [[ ${#SELECTED_TASKS[@]} -eq 0 ]] && SELECTED_TASKS=(1)
    ;;
esac

# Get model paths
get_models() {
  for model in "${SELECTED_MODELS[@]}"; do
    if [[ "$model" == "pretrained" ]]; then
      echo "$PRETRAINED_MODEL_PATH"                                          
    elif [[ "$model" =~ ^[0-8]$ ]]; then
      local task=$(echo "${TASKS[$model]}" | cut -d: -f1)
      echo "$CONTINUAL_BASE_PATH/$((model+1))_${BASE_MODEL}-${task}"   
    fi
  done
}

# Get task indices
get_tasks() {
  for task in "${SELECTED_TASKS[@]}"; do
    if [[ "$task" == "all" ]]; then
      seq 0 $((${#TASKS[@]}-1))                                              
      return
    elif [[ "$task" =~ ^[0-8]$ ]]; then
      echo "$task"                                                           
    fi
  done
}

# Run evaluation
readarray -t models < <(get_models)
readarray -t task_indices < <(get_tasks)

for model in "${models[@]}"; do
  if [[ ! -d "$model" ]]; then
      echo "⚠️ Warning: Model directory not found -> $model"
      continue                                            
  fi
  
  for task_idx in "${task_indices[@]}"; do
    IFS=: read -r task_name dataset batch <<< "${TASKS[$task_idx]}"           
    echo "=================================================="
    echo "🚀 Evaluating $(basename "$model") on $dataset"
    echo "=================================================="
    
    # 确保调用的是 internvl_chat 下的 evaluate.sh
    GPUS=$GPUS bash /data/xiaomeng/model/CL/InternVL2-CAMoE-SE/internvl_chat/evaluate.sh "$model" "$dataset" --dynamic --batch-size "$batch" 2>&1 | tee -a "$LOG_FILE"
  done
done
