#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

PYTHON=/mnt/d/miniconda3/envs/remem/bin/python
ACCELERATE=/mnt/d/miniconda3/envs/remem/bin/accelerate
parsed="${ROOT}/VideoMME/val_qa_gpt4o_2024_11_20.json"
selected="${ROOT}/VideoMME/val_qa_selected_gpt4o_2024_11_20.json"
output="${ROOT}/results/videomme_32_remem_gpt4o_2024_11_20"

complete_annotation() {
    "${PYTHON}" - "$1" "$2" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd

path = Path(sys.argv[1])
kind = sys.argv[2]
if not path.is_file():
    sys.exit(1)
try:
    rows = json.loads(path.read_text(encoding="utf-8"))
    source = pd.read_parquet(
        "VideoMME/test-00000-of-00001.parquet", columns=["question_id"]
    )
    expected = set(source["question_id"].astype(str))
    actual = {str(row["question_id"]) for row in rows}
    complete = (
        len(rows) == len(source)
        and len(actual) == len(rows)
        and actual == expected
        and all(row.get("granularity") is not None and row.get("entity_keywords") for row in rows)
    )
    if kind == "selected":
        complete = complete and all(
            isinstance(row.get("frame_idx"), list) and row["frame_idx"]
            for row in rows
        )
except (KeyError, ValueError, TypeError, OSError, json.JSONDecodeError):
    complete = False
sys.exit(0 if complete else 1)
PY
}

printf '[1/3] GPT-4o question parsing\n'
if complete_annotation "${parsed}" parsed; then
    printf '2700 questions already parsed: %s\n' "${parsed}"
else
    bash eval/parse_videomme_gpt4o.sh
    complete_annotation "${parsed}" parsed || {
        printf 'Question parsing is incomplete: %s\n' "${parsed}" >&2
        exit 1
    }
fi

export CUDA_VISIBLE_DEVICES=0,1,2,3
printf '[2/3] ReMem frame selection, 32 frames, GPUs %s\n' "${CUDA_VISIBLE_DEVICES}"
if complete_annotation "${selected}" selected; then
    printf 'Selected frames already available: %s\n' "${selected}"
else
    "${PYTHON}" frame_select.py \
        --label-path "${parsed}" \
        --video-root "${ROOT}/VideoMME/videos" \
        --output-path "${selected}" \
        --num-frames 32
    complete_annotation "${selected}" selected || {
        printf 'Frame selection is incomplete: %s\n' "${selected}" >&2
        exit 1
    }
fi

printf '[3/3] Qwen3-VL-8B VideoMME evaluation, GPUs %s\n' "${CUDA_VISIBLE_DEVICES}"
export REMEM_VIDEOMME_ANNOTATION="${selected}"
export REMEM_VIDEOMME_VIDEO_ROOT="${ROOT}/VideoMME/videos"
export PYTHONPATH="/mnt/d/hpq/lmms-eval:${ROOT}:${PYTHONPATH:-}"
mkdir -p "${output}"

"${ACCELERATE}" launch \
    --num_processes 4 \
    --main_process_port 12345 \
    -m lmms_eval \
    --model qwen3_vl \
    --force_simple \
    --model_args "pretrained=/mnt/d/hpq/models/Qwen3-VL-8B-Instruct,use_topk=True,nframes=32,max_pixels=786432,enable_thinking=False" \
    --tasks videomme_remem \
    --batch_size 1 \
    --log_samples \
    --output_path "${output}" \
    --verbosity INFO
