#!/bin/bash

LOG_FILE="test_all_models.log"

models=(
  "IPMM_16799_33.4995_0.5198"
  "IPMM_16799_33.5633_0.5350"
  "IPMM_16799_33.4773_0.5440"
  "IPMM_15999_33.0792_0.5427"
  "IPMM_14399_33.2644_0.5508"
  "IPMM_16799_33.5560_0.5473"
  "IPMM_16799_33.3091_0.5330"
  "IPMM_16799_33.4068_0.5405"
  "IPMM_15999_33.1299_0.5370"
  "IPMM_16799_33.3999_0.5447"
  "IPMM_15999_33.1624_0.4171"
)

# 循环执行每个模型的测试命令并写入日志
for model in "${models[@]}"; do
  echo "===============================" | tee -a "$LOG_FILE"
  echo "Testing model: $model" | tee -a "$LOG_FILE"
  echo "Start time: $(date)" | tee -a "$LOG_FILE"
  echo "===============================" | tee -a "$LOG_FILE"

  python main.py --model ipmm --test --test_model_name "$model" \
    --cuda --device_id 0 --pointer_gen --batch_size 32 \
    --word_topk 5 --ctx_topk 15 --cs_topk 5 \
    --hgnn_hidden 300 --hgnn_out 50 \
    >> "$LOG_FILE" 2>&1

  echo -e "\nDone with $model\n" | tee -a "$LOG_FILE"
done

echo "✅ All models tested. Full log saved in: $LOG_FILE"
