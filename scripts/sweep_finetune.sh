#!/bin/bash

DATA_FILE="data/finetune/genfreq.csv"
BASE_MODEL="qing-yao/binomial-babylm-base_seed-42_1e-3"
HF_TOKEN=TOKEN
SEED=42

LEARNING_RATES=("3e-5" "5e-5" "1e-4")
EPOCHS=(10 18 30)

echo "================================================"
echo "FINE-TUNING PARAMETER SWEEP"
echo "================================================"
echo "Base model: $BASE_MODEL"
echo "Data: $DATA_FILE"
echo "Learning rates: ${LEARNING_RATES[@]}"
echo "Epochs: ${EPOCHS[@]}"
echo "Total runs: $((${#LEARNING_RATES[@]} * ${#EPOCHS[@]}))"
echo "================================================"
echo ""

TOTAL_RUNS=$((${#LEARNING_RATES[@]} * ${#EPOCHS[@]}))
CURRENT_RUN=0

for LR in "${LEARNING_RATES[@]}"; do
    for EPOCH in "${EPOCHS[@]}"; do
        CURRENT_RUN=$((CURRENT_RUN + 1))
        MODEL_NAME="genfreq-finetuned-ep${EPOCH}"

        echo ""
        echo "================================================"
        echo "Run $CURRENT_RUN/$TOTAL_RUNS: LR=$LR, Epochs=$EPOCH"
        echo "Model name: ${MODEL_NAME}_seed-${SEED}_${LR}"
        echo "================================================"

        # Run training (with HuggingFace upload)
        # Note: HF_TOKEN is hardcoded in finetune_autoreg.sh, don't pass it here
        ./scripts/finetune_autoreg.sh \
            "$DATA_FILE" \
            "$BASE_MODEL" \
            "$MODEL_NAME" \
            "$LR" \
            "$SEED" \
            "$EPOCH" \
            2>&1 | tee "logs/${MODEL_NAME}_seed-${SEED}_${LR}.log"

        echo "Run $CURRENT_RUN/$TOTAL_RUNS completed!"
        echo "Log saved to: logs/${MODEL_NAME}_seed-${SEED}_${LR}.log"
    done
done

echo ""
echo "================================================"
echo "ALL RUNS COMPLETED!"
echo "================================================"
echo ""
echo "Trained models:"
for LR in "${LEARNING_RATES[@]}"; do
    for EPOCH in "${EPOCHS[@]}"; do
        MODEL_NAME="genfreq-finetuned-ep${EPOCH}"
        MODEL_PATH="models/${MODEL_NAME}_seed-${SEED}_${LR}"
        if [ -d "$MODEL_PATH" ]; then
            echo "  ✓ $MODEL_PATH"
        else
            echo "  ✗ $MODEL_PATH (FAILED)"
        fi
    done
done

echo ""
echo "Logs saved in: logs/"
echo ""
echo "Models uploaded to HuggingFace:"
for LR in "${LEARNING_RATES[@]}"; do
    for EPOCH in "${EPOCHS[@]}"; do
        MODEL_NAME="genfreq-finetuned-ep${EPOCH}"
        FULL_NAME="${MODEL_NAME}_seed-${SEED}_${LR}"
        echo "  https://huggingface.co/qing-yao/$FULL_NAME"
    done
done
