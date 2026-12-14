#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin="/mnt/d/miniconda3/envs/remem/bin/python"
gpu_ids="0,1,2"
root="results/adaptive_granularity_v1/coarse_to_fine/attempt_002"
evaluation="results/adaptive_granularity_v1/coarse_to_fine_eval/attempt_002"
trap 'rc=$?; printf "[%s] coarse-to-fine experiment stopped (exit %s)\n" "$(date -u +%FT%TZ)" "$rc" >&2' ERR

wait_gpus() {
    printf '[%s] waiting for GPUs %s to be idle\n' "$(date -u +%FT%TZ)" "$gpu_ids"
    while true; do
        if nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader |
           awk -F, -v wanted="$gpu_ids" 'BEGIN { n=split(wanted, ids, ","); ok=1 } { g=$1+0; m=$2+0; u=$3+0; for (i=1; i<=n; i++) if (g==ids[i]+0 && (m>512 || u>10)) ok=0 } END { exit !ok }'; then
            break
        fi
        sleep 30
    done
}

wait_gpus
printf '[%s] 1 FPS full-video localization, granularity fine sampling, visual dedup, ReMem S+FINCH\n' "$(date -u +%FT%TZ)"
"$python_bin" eval/run_coarse_to_fine_granularity.py --output "$root" --gpus "$gpu_ids"

wait_gpus
printf '[%s] evaluating selected annotation on all 2700 questions\n' "$(date -u +%FT%TZ)"
"$python_bin" eval/run_full_aplus_evaluation.py \
    --selection "$root/val_qa_selected.json" \
    --output "$evaluation" \
    --gpus "$gpu_ids"
printf '[%s] coarse-to-fine full evaluation complete\n' "$(date -u +%FT%TZ)"
