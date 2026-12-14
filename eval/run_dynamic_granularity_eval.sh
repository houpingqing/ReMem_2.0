#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EVALUATOR="${LMMS_EVAL_ROOT:-/mnt/d/hpq/lmms-eval}"
GPU_IDS="${CUDA_VISIBLE_DEVICES:-0,1,2}"
PROCESS_COUNT="${REMEM_NUM_PROCESSES:-$(awk -F, '{print NF}' <<< "${GPU_IDS}")}"
DB="${REMEM_VIDEOMME_DATABASE:-${ROOT}/results/adaptive_granularity_v1/runtime_graph_1fps_pelt1.sqlite}"
ANNOTATION="${REMEM_VIDEOMME_QUERY_METADATA:-${ROOT}/VideoMME/val_qa_gpt4o_2024_11_20.json}"
OUTPUT="${REMEM_DYNAMIC_EVAL_OUTPUT:-${ROOT}/results/adaptive_granularity_v1/runtime_dynamic_eval}"

if [[ ! -f "${DB}" ]]; then
  echo "Missing graph database: ${DB}" >&2
  echo "Run eval/build_runtime_memory_index.sh first." >&2
  exit 2
fi
if [[ ! -f "${ANNOTATION}" ]]; then
  echo "Missing parsed question metadata: ${ANNOTATION}" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
export REMEM_VIDEOMME_ANNOTATION="${ANNOTATION}"
export REMEM_VIDEOMME_VIDEO_ROOT="${ROOT}/VideoMME/videos"
export REMEM_VIDEOMME_DATABASE="${DB}"
export PYTHONPATH="${EVALUATOR}:${ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
mkdir -p "${OUTPUT}"

"/mnt/d/miniconda3/envs/remem/bin/accelerate" launch \
  --multi_gpu \
  --num_processes "${PROCESS_COUNT}" \
  --main_process_port "${REMEM_MAIN_PROCESS_PORT:-12346}" \
  -m lmms_eval \
  --model qwen3_vl \
  --force_simple \
  --model_args "pretrained=/mnt/d/hpq/models/Qwen3-VL-8B-Instruct,use_topk=True,dynamic_selection=True,memory_database=${DB},annotation_path=${ANNOTATION},video_root=${ROOT}/VideoMME/videos,nframes=32,max_pixels=786432,enable_thinking=False" \
  --tasks videomme_remem \
  --batch_size 1 \
  --log_samples \
  --output_path "${OUTPUT}" \
  --verbosity INFO \
  "$@"
