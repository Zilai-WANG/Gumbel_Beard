#!/usr/bin/env bash
#
# Example launch script for Gumbel-BEARD pretraining on a Kaldi-style dataset.
#
# Edit the paths below to point at your own data, or override them via
# environment variables, e.g.:
#
#   MODEL_DIR=./models/whisper-small.en \
#   TRAIN_DIR=/path/to/train \
#   DEV_DIR=/path/to/dev \
#   ./pretrain.sh
#
set -euo pipefail

TS="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${LOG_DIR:-./logs}"
mkdir -p "${LOG_DIR}"

RUN_NAME="${RUN_NAME:-gumbel_beard_${TS}}"
LOG_FILE="${LOG_DIR}/${RUN_NAME}.log"

# Required inputs (override via environment variables). These directories follow
# the Kaldi format: each holds a `wav.scp` (and an optional `text`) file.
MODEL_DIR="${MODEL_DIR:-./models/whisper-small.en}"
TRAIN_DIR="${TRAIN_DIR:-./data/train}"
DEV_DIR="${DEV_DIR:-./data/dev}"

# Weights & Biases (optional). Set WANDB_ENTITY to your team/user, or leave
# empty to use your default entity. Use --no-wandb in CMD to disable entirely.
WANDB_PROJECT="${WANDB_PROJECT:-gumbel_beard}"
WANDB_ENTITY="${WANDB_ENTITY:-}"

# Logging controls:
# - LOG_TEE=1   : also print to stdout (more I/O; default 0)
# - LOG_GZIP=1  : gzip-compress logs (less disk I/O; more CPU; default 0)
LOG_TEE="${LOG_TEE:-0}"
LOG_GZIP="${LOG_GZIP:-0}"

CMD=(deepspeed --master_port 29500 training.py
  --model_dir "${MODEL_DIR}"
  --data_format kaldi
  --train_dir "${TRAIN_DIR}"
  --dev_dir "${DEV_DIR}"
  --attn_impl eager
  --batch_size 8
  --stage 1 --layer_sim 6 --num_codebooks 2048
  --layer_selection learnable_gumbel --layer_candidates all
  --layer_gumbel_tau_start 5.0 --layer_gumbel_tau_end 0.1 --layer_gumbel_anneal_steps 2500 --layer_gumbel_hard
  --w_distil_inner 0.5 --distil_loss CosineEmbedding
  --lr_schedule_mode two_group --lr_warmup_steps 300
  --lr_encoder_base 1e-5 --lr_new_base 5e-4
  --no-tqdm
  --wandb --wandb_mode online
  --wandb_project "${WANDB_PROJECT}"
  --log_interval 50
)

# Only pass --wandb_entity if one was provided.
if [[ -n "${WANDB_ENTITY}" ]]; then
  CMD+=(--wandb_entity "${WANDB_ENTITY}")
fi
CMD+=(--wandb_run_name "${RUN_NAME}")

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ "${LOG_GZIP}" == "1" ]]; then
  LOG_FILE_GZ="${LOG_FILE}.gz"
  if [[ "${LOG_TEE}" == "1" ]]; then
    "${CMD[@]}" 2>&1 | tee >(gzip -c > "${LOG_FILE_GZ}")
  else
    "${CMD[@]}" > >(gzip -c > "${LOG_FILE_GZ}") 2>&1
  fi
  echo "Log: ${LOG_FILE_GZ}"
else
  if [[ "${LOG_TEE}" == "1" ]]; then
    "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
  else
    "${CMD[@]}" >"${LOG_FILE}" 2>&1
  fi
  echo "Log: ${LOG_FILE}"
fi
