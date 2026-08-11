#!/bin/bash
# =====================================================================
# fast_train.sh — 探路版快速训练（4 任务子集 × 缩短 epochs）
#
# 用途：在设计定稿前快速判断模型好坏（只看相对排序），不是出论文数字。
#   默认只跑 4 个代表任务 × 原 epochs 的 FAST_SCALE 倍。
#
# 用法：
#   bash fast_train.sh                                              # 默认 fast4
#   FAST_BASE_DIR=checkpoints/fast4_router bash fast_train.sh       # 换设计/换目录
#   FAST_SCALE=0.1 bash fast_train.sh                               # 更激进地缩短
#
# ⚠️ 对比实验务必保持 FAST_SCALE / batch / seed 一致，只改设计本身。
#    探路结果的绝对分数不可写进论文，只用来选设计。
# =====================================================================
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
# 计算 GPU 数量（有更多空闲卡就改成 0..7，训练时间直接减半）
GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr -cd ',' | wc -c)
GPUS=$((GPUS + 1))

# ---------- 基础配置 ----------
BASE_MODEL="InternVL2-2B"
INITIAL_MODEL_PATH="/data/xiaomeng/large_model/parameter/${BASE_MODEL}"
# 探路输出目录：与 fast_val.sh 的 FAST_BASE_DIR 保持一致
CONTINUAL_BASE_DIR=${FAST_BASE_DIR:-checkpoints/fast4}
ENABLE_EVALUATION=false

# ---------- 探路专用超参 ----------
# 每个任务训练「原 epochs 的 FAST_SCALE 倍」。
# 原 skvg 5 epochs → 默认 0.2*5=1.0；其余 1 epoch → 0.2。
FAST_SCALE=${FAST_SCALE:-0.2}

# ---------- Shared Expert 超参（与正式版保持一致）----------
SHARED_LR_SCALE=${SHARED_LR_SCALE:-0.2}
SHARED_ANCHOR_LAMBDA=${SHARED_ANCHOR_LAMBDA:-1e-3}

# ---------- OPD 超参（默认关闭；开启后：教师=全 token，学生=预算 top-k 主动剪枝）----------
# 用法：USE_OPD=True OPD_KEEP_RATIO=0.5 FAST_BASE_DIR=checkpoints/opd4 bash fast_train.sh
USE_OPD=${USE_OPD:-False}
OPD_KEEP_RATIO=${OPD_KEEP_RATIO:-0.5}
OPD_TAU=${OPD_TAU:-1.0}
OPD_TEMPERATURE=${OPD_TEMPERATURE:-2.0}
OPD_LOSS_WEIGHT=${OPD_LOSS_WEIGHT:-1.0}
OPD_MARGIN_WEIGHT=${OPD_MARGIN_WEIGHT:-0.01}
OPD_EVIDENCE_DEG=${OPD_EVIDENCE_DEG:-True}
OPD_DROP_EVAL=${OPD_DROP_EVAL:-True}

mkdir -p "$CONTINUAL_BASE_DIR"

# ---------- 任务配置: 任务名:元数据路径:Batch_Size:Epochs ----------
# 子集选择：vizwiz_caption(caption) → skvg(grounding) → textcaps(caption/OCR) → kvqa(开放VQA)
# 覆盖 4 种任务类型，并保留遗忘最严重的 vizwiz_caption / skvg / textcaps。
# 想换子集直接改这里；顺序必须与 fast_val.sh 的 TASKS 一致。
EP_CAP=$(awk "BEGIN{printf \"%.2f\", 1*$FAST_SCALE}")    # vizwiz_caption/textcaps/kvqa 原 1 epoch
EP_SKVG=$(awk "BEGIN{printf \"%.2f\", 5*$FAST_SCALE}")   # skvg 原 5 epochs
TASK_CONFIGS=(
  "vizwiz_caption:internvl_chat/shell/dmole/vizwiz_caption.json:10:${EP_CAP}"
  "skvg:internvl_chat/shell/dmole/skvg.json:10:${EP_SKVG}"
  "textcaps:internvl_chat/shell/dmole/textcaps.json:10:${EP_CAP}"
  "kvqa:internvl_chat/shell/dmole/kvqa.json:10:${EP_CAP}"
)

parse_task_config() {
  local config=$1
  IFS=":" read -r TASK_NAME META_PATH BATCH_SIZE EPOCHS <<< "$config"
}

# ---------- 持续学习主循环（4 个任务）----------
PREVIOUS_MODEL=$INITIAL_MODEL_PATH

for i in "${!TASK_CONFIGS[@]}"; do
  parse_task_config "${TASK_CONFIGS[$i]}"

  OUTPUT_DIR="${CONTINUAL_BASE_DIR}/$((i+1))_${BASE_MODEL}-${TASK_NAME}"
  mkdir -p "$OUTPUT_DIR"

  echo "=========================================="
  echo "Training Task $((i+1))/${#TASK_CONFIGS[@]}: $TASK_NAME (epochs=$EPOCHS)"
  echo "Previous Model: $PREVIOUS_MODEL"
  echo "Output Dir: $OUTPUT_DIR"
  echo "=========================================="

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
    --use_opd ${USE_OPD} \
    --opd_keep_ratio ${OPD_KEEP_RATIO} \
    --opd_tau ${OPD_TAU} \
    --opd_temperature ${OPD_TEMPERATURE} \
    --opd_loss_weight ${OPD_LOSS_WEIGHT} \
    --opd_margin_weight ${OPD_MARGIN_WEIGHT} \
    --opd_evidence_deg ${OPD_EVIDENCE_DEG} \
    --opd_drop_eval ${OPD_DROP_EVAL} \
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

  # 探路阶段不在训练脚本里评估（会拖慢循环），用 fast_val.sh 单独跑
  if [ "$ENABLE_EVALUATION" = "true" ]; then
    for eval_dataset in "${EVALUATION_DATASETS[@]}"; do
      echo "Evaluating Task $((i+1)): ${eval_dataset}"
      GPUS=${GPUS} bash evaluate.sh ${OUTPUT_DIR} ${eval_dataset} --dynamic
    done
  fi

  # 更新模型路径，进入下一个增量任务
  PREVIOUS_MODEL="$OUTPUT_DIR"
done
