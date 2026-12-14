#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
cd "${ROOT}"

DB="${REMEM_VIDEOMME_DATABASE:-${ROOT}/results/adaptive_granularity_v1/runtime_graph_1fps_pelt1.sqlite}"
SHARDS="${REMEM_RUNTIME_INDEX_SHARDS:-${ROOT}/results/adaptive_granularity_v1/runtime_graph_1fps_pelt1_shards}"
PELT_PENALTY="${REMEM_PELT_PENALTY:-1.0}"

"/mnt/d/miniconda3/envs/remem/bin/python" build_memory_database.py \
  --label-path "${ROOT}/VideoMME/val_qa_gpt4o_2024_11_20.json" \
  --video-root "${ROOT}/VideoMME/videos" \
  --subtitle-root "${ROOT}/VideoMME/subtitle/subtitle" \
  --output-db "${DB}" \
  --shard-dir "${SHARDS}" \
  --long-video-stride 1 \
  --pelt-penalty "${PELT_PENALTY}" \
  --boundary-stride 5 \
  --skip-summaries
