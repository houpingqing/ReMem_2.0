#!/usr/bin/env bash
# Advance to the long-video development experiment only after the smoke passes.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin="${REMEM_PYTHON:-/mnt/d/miniconda3/envs/remem/bin/python}"
smoke="${1:?pass the smoke attempt path or --evaluation-only}"
dev="${2:?pass the development attempt path}"
dev_gpus="${3:-0,1,2,3}"
smoke_gpus="${4:-0}"
smoke_eval="${5:-evaluation_adaptive}"
trap 'rc=$?; printf "[%s] pipeline failed at line %s (exit %s)\n" "$(date -u +%FT%TZ)" "$LINENO" "$rc" >&2' ERR
adaptive_eval=evaluation_adaptive
if [[ "$smoke" == "--evaluation-only" ]]; then
    jq -e '.stage == "E1c" and .scope == "dev" and .status == "selection_passed"' "$dev/status.json" >/dev/null
    adaptive_eval="${4:-evaluation_adaptive_retry}"
    printf '[%s] reusing development selection: %s\n' "$(date -u +%FT%TZ)" "$dev"
else
printf '[%s] waiting for smoke selection: %s\n' "$(date -u +%FT%TZ)" "$smoke"
for ((poll=0; ; poll++)); do
    "$python_bin" - "$smoke/status.json" <<'PY' && break
import json
from pathlib import Path
import sys

state = json.loads(Path(sys.argv[1]).read_text())
if state["scope"] != "smoke":
    sys.exit(2)
if state["status"] == "selection_passed":
    sys.exit(0)
pid = int(state["runner_pid"])
proc = Path(f"/proc/{pid}/stat")
if state["status"] not in {"preflight", "selecting"} or not proc.exists():
    sys.exit(2)
sys.exit(2 if proc.read_text().rsplit(")", 1)[-1].split()[0] == "Z" else 1)
PY
    rc=$?
    if ((rc != 1 || poll >= 180)); then
        printf 'Smoke selection failed, exited or timed out; see %s/selection.log and worker logs\n' "$smoke" >&2
        exit 1
    fi
    sleep 5
done
printf '[%s] starting smoke evaluation\n' "$(date -u +%FT%TZ)"
"$python_bin" eval/run_adaptive_e1_evaluation.py --attempt-dir "$smoke" --variant adaptive \
    --output-name "$smoke_eval" --gpus "$smoke_gpus"
printf '[%s] smoke passed; starting development selection: %s\n' "$(date -u +%FT%TZ)" "$dev"
HF_HUB_OFFLINE=1 "$python_bin" eval/run_adaptive_e1c.py --scope dev --gpus "$dev_gpus" --output-dir "$dev"
fi
for variant in adaptive low mid high; do
    output="evaluation_$variant"
    if [[ "$variant" == adaptive ]]; then output="$adaptive_eval"; fi
    printf '[%s] evaluating development variant: %s\n' "$(date -u +%FT%TZ)" "$variant"
    "$python_bin" eval/run_adaptive_e1_evaluation.py --attempt-dir "$dev" --variant "$variant" \
        --output-name "$output" --gpus "$dev_gpus"
done
"$python_bin" - "$dev" "$adaptive_eval" <<'PY'
import json
from pathlib import Path
import sys

from eval.run_adaptive_e1_evaluation import read_samples, transitions, write_json

root = Path(sys.argv[1])
reports = {}
samples = {}
for name in ("adaptive", "low", "mid", "high"):
    directory = sys.argv[2] if name == "adaptive" else f"evaluation_{name}"
    report = json.loads((root / directory / "report.json").read_text())
    reports[name] = report["metrics_percent"]
    samples[name] = read_samples(Path(report["samples"]), report["question_count"])
score = reports["adaptive"]["long"]["accuracy_percent"]
baseline = reports["adaptive"]["long"]["baseline_percent"]
write_json(root / "comparison.json", {
    "scope": "long-video development set only",
    "metrics_percent": reports,
    "adaptive_vs_fixed_transitions": {name: transitions(samples[name], samples["adaptive"]) for name in ("low", "mid", "high")},
    "accuracy_gate_passed": score > max(baseline, *(reports[name]["long"]["accuracy_percent"] for name in ("low", "mid", "high"))),
    "holdout_started": False,
})
PY
printf '[%s] development comparisons complete; holdout untouched\n' "$(date -u +%FT%TZ)"
