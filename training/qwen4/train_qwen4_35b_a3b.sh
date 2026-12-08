#!/usr/bin/env bash
# Day-0 ms-swift SFT recipe for Qwen/Qwen4-35B-A3B (35B MoE / 3B Active / Native 1M context)
# Works on single 192GB AMD MI300X/MI308X (ROCm 7.2+) or H200/B200, or multi-GPU with --fsdp fsdp2.
#
# Install ROCm-safe dependencies first (do NOT overwrite ROCm PyTorch):
#   pip install -U ms-swift --no-deps
#   pip install -U "transformers>=5.26.0" "qwen_vl_utils>=0.0.14" peft trl datasets accelerate

set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B}"
DATA_DIR="${DATA_DIR:-./data}"
OUTPUT_DIR="${OUTPUT_DIR:-./runs/qwen4_35b_a3b_v2_full_5ep}"

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' swift sft   --model "${MODEL_ID}"   --dataset "${DATA_DIR}/swift_ready/qwen4_vl_train.jsonl"   --val_dataset "${DATA_DIR}/swift_ready/qwen4_vl_validation.jsonl"   --tuner_type lora   --torch_dtype bfloat16   --lora_rank 64   --lora_alpha 16   --lora_dropout 0.05   --use_rslora true   --lorap_lr_ratio 2.0   --target_modules all-linear   --experts_impl grouped_mm   --router_aux_loss_coef 1e-3   --attn_impl sdpa   --enable_thinking false   --freeze_vit true   --max_length 360000   --per_device_train_batch_size 1   --per_device_eval_batch_size 1   --gradient_accumulation_steps 2   --num_train_epochs 5   --learning_rate 2e-5   --lr_scheduler_type cosine   --warmup_ratio 0.10   --weight_decay 0.01   --max_grad_norm 1.0   --gradient_checkpointing true   --lazy_tokenize true   --logging_steps 1   --eval_strategy epoch   --save_strategy epoch   --save_total_limit 6   --seed 42   --output_dir "${OUTPUT_DIR}"
