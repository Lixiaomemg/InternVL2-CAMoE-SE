#!/bin/bash
set -x
set -e

export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export PYTHONPATH="${PYTHONPATH}:$(pwd)/internvl_chat"
# export MASTER_PORT=34229
export MASTER_PORT=$((29500 + RANDOM % 500))
export TF_CPP_MIN_LOG_LEVEL=3
export LAUNCHER=pytorch
export WANDB_DISABLED="true"
# 计算 GPU 数量
GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr -cd ',' | wc -c)
GPUS=$((GPUS + 1))

# 基础配置
BASE_MODEL="InternVL2-2B"
INITIAL_MODEL_PATH="/data/xiaomeng/large_model/parameter/${BASE_MODEL}"
# 将输出目录改为你自己的项目名（CAMoE with Shared Expert）
CONTINUAL_BASE_DIR='checkpoints/0731SE01camoe'
# ENABLE_EVALUATION=${ENABLE_EVALUATION:-true}
ENABLE_EVALUATION=false

# ===== Shared Expert 超参 =====
SHARED_LR_SCALE=${SHARED_LR_SCALE:-0.2}            # 共享专家学习率 = 0.2 × 主学习率
SHARED_ANCHOR_LAMBDA=${SHARED_ANCHOR_LAMBDA:-1e-3} # L2 锚定到 task-1 状态的权重

mkdir -p "$CONTINUAL_BASE_DIR"

# 任务配置: 任务名:元数据路径:Batch_Size:Epochs
TASK_CONFIGS=(
  "vizwiz_caption:internvl_chat/shell/dmole/vizwiz_caption.json:10:1"
  "skvg:internvl_chat/shell/dmole/skvg.json:10:5"
  "textcaps:internvl_chat/shell/dmole/textcaps.json:10:1"
  "iconqa:internvl_chat/shell/dmole/iconqa.json:10:1"
  "ocrvqa:internvl_chat/shell/dmole/ocrvqa.json:8:1"
  "flickr30k:internvl_chat/shell/dmole/flickr30k.json:10:1"
  "vizwiz:internvl_chat/shell/dmole/vizwiz.json:10:5"
  "kvqa:internvl_chat/shell/dmole/kvqa.json:10:1"
  "pmcvqa:internvl_chat/shell/dmole/pmcvqa.json:10:1"
)

EVALUATION_DATASETS=(
  "caption-vizwiz-val"
  "grouding-skvg-test"
  "caption-textcaps-val"
  "vqa-iconqa-test"
  "vqa-ocrvqa-val"
  "caption-flickr30k"
  "vqa-vizwiz-val"
  "vqa-kvqa-test"
  "vqa-pmcvqa-test-clean"
)

parse_task_config() {
  local config=$1
  IFS=":" read -r TASK_NAME META_PATH BATCH_SIZE EPOCHS <<< "$config"
}

# 持续学习主循环
PREVIOUS_MODEL=$INITIAL_MODEL_PATH

# for i in "${!TASK_CONFIGS[@]}"; do
#   # >>> 修改：跳过索引小于 2 的任务 (即 Task 1 和 Task 2) <<<
  # if [ $i -lt 2 ]; then
  #     echo "Skipping Task $((i+1)) as it is already completed."
  #     # 注意：这里的 PREVIOUS_MODEL 必须指向最后一个已完成任务的目录
  #     # 如果你是跳过前两个，这里需要手动设置为第二个任务的输出路径
  #     PREVIOUS_MODEL="${CONTINUAL_BASE_DIR}/2_${BASE_MODEL}-skvg"
  #     continue
  # fi
# for i in "${!TASK_CONFIGS[@]}"; do
#   # >>> 恢复进度逻辑：跳过已完成的 Task 1 (索引 0) <<<
#   if [ $i -eq 0 ]; then
#     echo "Skipping Task 1 as it is already completed."
#     PREVIOUS_MODEL="${CONTINUAL_BASE_DIR}/1_${BASE_MODEL}-vizwiz_caption"
#     continue
#   fi
for i in "${!TASK_CONFIGS[@]}"; do
  # # >>> 恢复进度逻辑：跳过已完成的 Task 1 (索引 0) <<<
  # if [ $i -eq 0 ]; then
  #   echo "Skipping Task 1 as it is already completed."
  #   PREVIOUS_MODEL="${CONTINUAL_BASE_DIR}/1_${BASE_MODEL}-vizwiz_caption"
  #   continue
  # fi
  # if [ $i -eq 1 ]; then
  #   echo "Skipping Task 1 as it is already completed."
  #   PREVIOUS_MODEL="${CONTINUAL_BASE_DIR}/2_${BASE_MODEL}-skvg"
  #   continue
  # fi
  # >>> ========================================= <<<
  # >>> ========================================= <<<
  parse_task_config "${TASK_CONFIGS[$i]}"
  


  OUTPUT_DIR="${CONTINUAL_BASE_DIR}/$((i+1))_${BASE_MODEL}-${TASK_NAME}"
  mkdir -p "$OUTPUT_DIR"
  
  echo "=========================================="
  echo "Training Task $((i+1))/${#TASK_CONFIGS[@]}: $TASK_NAME"
  echo "Previous Model: $PREVIOUS_MODEL"
  echo "Output Dir: $OUTPUT_DIR"
  echo "=========================================="

  # 启动原生 InternVL 训练脚本（后续我们将在此脚本内注入 CAMoE 逻辑）
  torchrun \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=127.0.0.1 \
    --nproc_per_node=${GPUS} \
    --master_port=${MASTER_PORT} \
    internvl_chat/internvl/train/internvl_chat_finetune.py \
    --model_name_or_path ${INITIAL_MODEL_PATH} \
    --continual_model_path ${PREVIOUS_MODEL} \
    --conv_style "internlm2-chat" \
    --output_dir ${OUTPUT_DIR} \
    --meta_path ${META_PATH} \
    --overwrite_output_dir True \
    --force_image_size 448 \
    --max_dynamic_patch 6 \
    --down_sample_ratio 0.5 \
    --freeze_llm True \
    --freeze_mlp True \
    --freeze_backbone True \
    --use_llm_lora 8 \
    --use_backbone_lora 8 \
    --task_id $((i+1)) \
    --use_camoe True \
    --cka_loss_weight 0.1 \
    --shared_lr_scale ${SHARED_LR_SCALE} \
    --shared_anchor_lambda ${SHARED_ANCHOR_LAMBDA} \
    --dataloader_num_workers 4 \
    --bf16 True \
    --num_train_epochs ${EPOCHS} \
    --per_device_train_batch_size ${BATCH_SIZE} \
    --gradient_accumulation_steps 1 \
    --eval_strategy "no" \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 1 \
    --learning_rate 1e-4 \
    --weight_decay 0.01 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --max_seq_length 2048 \
    --do_train True \
    --grad_checkpoint True \
    --group_by_length True \
    --dynamic_image_size True \
    --use_thumbnail True \
    --ps_version 'v2' \
    --report_to "none" \
    2>&1 | tee "${OUTPUT_DIR}/training_log.txt"

  # 评估
  if [ "$ENABLE_EVALUATION" = "true" ]; then
    for eval_dataset in "${EVALUATION_DATASETS[@]}"; do
      echo "Evaluating Task $((i+1)): ${eval_dataset}"
      GPUS=${GPUS} bash evaluate.sh ${OUTPUT_DIR} ${eval_dataset} --dynamic
    done
  fi

  # 更新模型路径，进入下一个增量任务
  PREVIOUS_MODEL="$OUTPUT_DIR"
done