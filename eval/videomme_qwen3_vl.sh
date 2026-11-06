#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

score_type=videomme_32_remem
export CUDA_VISIBLE_DEVICES="0,1,2,3"
export REMEM_VIDEOMME_ANNOTATION="${ROOT}/VideoMME/val_qa_selected.json"
export REMEM_VIDEOMME_VIDEO_ROOT="${ROOT}/VideoMME/videos"
export PYTHONPATH="/mnt/d/hpq/lmms-eval:${ROOT}:${PYTHONPATH:-}"

frame_num=32
use_topk=True

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
/mnt/d/miniconda3/envs/remem/bin/accelerate launch \
    --num_processes 4 \
    --main_process_port 12345 \
    -m lmms_eval \
    --model qwen3_vl \
    --model_args "pretrained=/mnt/d/hpq/models/Qwen3-VL-8B-Instruct,use_topk=${use_topk},nframes=${frame_num},max_pixels=786432,enable_thinking=False" \
    --tasks videomme_remem \
    --batch_size 1 \
    --log_samples \
    --output_path "${ROOT}/results/${score_type}" \
    --verbosity=DEBUG

