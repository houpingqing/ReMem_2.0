#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

if [[ -z "${QUICKROUTER_API_KEY:-}" ]]; then
    read -r -s -p "QuickRouter API key: " QUICKROUTER_API_KEY
    printf '\n'
fi
if [[ -z "${QUICKROUTER_API_KEY}" ]]; then
    printf 'QuickRouter API key is required.\n' >&2
    exit 1
fi
export QUICKROUTER_API_KEY

/mnt/d/miniconda3/envs/remem/bin/python prepare_annotations.py \
    --input VideoMME/test-00000-of-00001.parquet \
    --output VideoMME/val_qa_gpt4o_2024_11_20.json \
    --video-root VideoMME/videos \
    --model gpt-4o-2024-11-20 \
    --base-url https://api.quickrouter.ai/v1 \
    --api-key-env QUICKROUTER_API_KEY \
    "$@"
