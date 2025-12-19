#!/bin/bash

DATA_FILE=$1
BASE_MODEL=$2
MODEL_NAME=$3
LR=$4
SEED=$5
EPOCHS=$6
VAL_FILE=$7

MODEL_NAME=${MODEL_NAME}_seed-${SEED}_${LR}

# Build command with common arguments
CMD="python src/modeling/finetune_autoreg.py \
    --model_name_or_path $BASE_MODEL \
    --train_file $DATA_FILE \
    --text_column GeneratedSentence \
    --token TOKEN \
    --per_device_train_batch_size 16 \
    --gradient_accumulation_steps 4 \
    --do_train \
    --output_dir models/$MODEL_NAME \
    --overwrite_output_dir \
    --learning_rate $LR \
    --weight_decay 0.1 \
    --save_total_limit 1 \
    --block_size 256 \
    --num_train_epochs $EPOCHS \
    --save_strategy steps \
    --save_steps 50 \
    --logging_steps 1 \
    --logging_strategy steps \
    --warmup_steps 20 \
    --seed $SEED \
    --bf16 \
    --push_to_hub \
    --hub_model_id qing-yao/$MODEL_NAME \
    --hub_strategy end"

if [ -n "$VAL_FILE" ]; then
    CMD="$CMD \
    --validation_file $VAL_FILE \
    --per_device_eval_batch_size 32 \
    --do_eval \
    --evaluation_strategy epoch \
    --early_stopping \
    --early_stopping_patience 3 \
    --load_best_model_at_end \
    --metric_for_best_model eval_loss \
    --greater_is_better False"
    echo "Training with validation on $VAL_FILE"
else
    echo "Training without validation (using all data for training)"
fi

# Execute the command
eval $CMD
