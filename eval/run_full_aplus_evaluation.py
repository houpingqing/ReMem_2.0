#!/usr/bin/env python3
"""Run all 2700 VideoMME questions using the A+ development annotation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = Path("/mnt/d/hpq/lmms-eval")
sys.path.insert(0, str(ROOT))
from eval import run_adaptive_e1_evaluation as metrics
from eval import run_adaptive_e1 as e1


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def gpu_preflight(spec: str) -> str:
    ids = [int(x) for x in spec.split(",")]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(range(8)):
        raise ValueError("Provide distinct physical GPU IDs from 0 to 7")
    report = e1._parse_gpu_report(e1._gpu_report())
    busy = [g for g in ids if g not in report or int(report[g][2]) > 512 or int(report[g][3]) > 10]
    if busy:
        raise RuntimeError(f"Requested GPUs are occupied: {busy}")
    return ",".join(map(str, ids))


def prepare(out: Path, selection_path: Path | None = None) -> tuple[Path, dict]:
    b0_dir = ROOT / "results/adaptive_granularity_v1/B0"
    acceptance = json.loads((b0_dir / "acceptance.json").read_text())
    b0_annotation_path = b0_dir / "val_qa_selected.json"
    b0_rows = json.loads(b0_annotation_path.read_text())
    if selection_path is None:
        variant_path = ROOT / "results/adaptive_granularity_v1/Aplus/attempt_003_dev/review"
        selection_path = variant_path / "val_qa_selected.json"
        stage = "A+"
    else:
        selection_path = selection_path.resolve()
        stage = "granularity plus candidate-pool de-duplication"
    selected = json.loads(selection_path.read_text())
    ids = {str(r["question_id"]) for r in b0_rows}
    if (len(b0_rows) != 2700 or not acceptance.get("passed")
            or metrics.sha(Path(acceptance["new_samples"])) != acceptance["new_samples_sha256"]
            or len(selected) != 2700
            or {str(r["question_id"]) for r in selected} != ids):
        raise ValueError("B0 evidence or selected all-question scope failed verification")
    by_id = {str(row["question_id"]): row for row in b0_rows}
    for row in selected:
        qid = str(row["question_id"])
        old = by_id[qid]
        for key in ("question", "options", "answer", "videoID", "video_name", "granularity"):
            if row.get(key) != old.get(key):
                raise ValueError(f"Selected row changed frozen metadata: {qid}/{key}")
        by_id[qid] = row
    merged = [by_id[str(row["question_id"])] for row in b0_rows]
    if {str(r["question_id"]) for r in merged} != ids:
        raise ValueError("Merged annotation question IDs differ from B0")
    annotation = out / "val_qa_selected_full_aplus.json"
    write(annotation, merged)
    manifest = {
        "stage": f"Full VideoMME {stage} evaluation",
        "scope": f"all 2700 questions; all selected rows use {stage}",
        "question_count": 2700,
        "selected_rows": 2700,
        "b0_rows": 2700,
        "b0_annotation": str(b0_annotation_path),
        "b0_annotation_sha256": metrics.sha(b0_annotation_path),
        "selected_annotation": str(selection_path),
        "selected_annotation_sha256": metrics.sha(selection_path),
        "merged_annotation": str(annotation),
        "merged_annotation_sha256": metrics.sha(annotation),
        "b0_reference_samples": acceptance["new_samples"],
        "b0_reference_samples_sha256": acceptance["new_samples_sha256"],
        "model": "/mnt/d/hpq/models/Qwen3-VL-8B-Instruct",
        "model_args": "use_topk=True,nframes=32,max_pixels=786432,enable_thinking=False",
        "adapter_commit": metrics.command("git", "rev-parse", "HEAD", cwd=EVALUATOR),
        "adapter_hashes": {
            name: metrics.sha(EVALUATOR / name)
            for name in (
                "lmms_eval/models/simple/qwen3_vl.py",
                "lmms_eval/tasks/videomme/utils.py",
                "lmms_eval/tasks/videomme/videomme_remem.yaml",
            )
        },
    }
    write(out / "manifest.json", manifest)
    return annotation, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--selection", default=None)
    args = parser.parse_args()
    out = (ROOT / args.output).resolve()
    if ROOT not in out.parents:
        raise ValueError("Output must stay inside project")
    out.mkdir(parents=True, exist_ok=False)
    state = {"status": "preflight", "runner_pid": os.getpid(),
             "started_at_utc": datetime.now(timezone.utc).isoformat()}
    write(out / "status.json", state)
    try:
        gpus = gpu_preflight(args.gpus)
        annotation, manifest = prepare(out, (ROOT / args.selection) if args.selection else None)
        launch = [
            str(Path(sys.executable).parent / "accelerate"), "launch",
            *([ "--multi_gpu"] if len(gpus.split(",")) > 1 else []),
            "--num_processes", str(len(gpus.split(","))), "--main_process_port", "12345",
            "-m", "lmms_eval", "--model", "qwen3_vl", "--force_simple",
            "--model_args",
            "pretrained=/mnt/d/hpq/models/Qwen3-VL-8B-Instruct,use_topk=True,nframes=32,max_pixels=786432,enable_thinking=False",
            "--tasks", "videomme_remem", "--batch_size", "1", "--log_samples",
            "--output_path", str(out / "evaluation"), "--verbosity", "INFO",
        ]
        manifest["command"] = launch
        manifest["cuda_visible_devices"] = gpus
        write(out / "manifest.json", manifest)
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES=gpus,
            REMEM_VIDEOMME_ANNOTATION=str(annotation),
            REMEM_VIDEOMME_VIDEO_ROOT=str(ROOT / "VideoMME/videos"),
            PYTHONUNBUFFERED="1",
            PYTHONPATH=f"{EVALUATOR}:{ROOT}:" + env.get("PYTHONPATH", ""),
        )
        state.update(status="evaluating", question_count=2700, gpus=gpus,
                     evaluation_log=str(out / "evaluation.log"))
        write(out / "status.json", state)
        with (out / "evaluation.log").open("w", encoding="utf-8") as log:
            subprocess.run(launch, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        samples = list((out / "evaluation").rglob("*samples_videomme_remem.jsonl"))
        if len(samples) != 1:
            raise ValueError(f"Expected one complete sample file, found {len(samples)}")
        actual = metrics.read_samples(samples[0])
        ref = metrics.read_samples(Path(manifest["b0_reference_samples"]))
        if actual.keys() != ref.keys():
            raise ValueError("Full-run sample IDs differ from frozen B0")
        rows = [{"duration": r["duration"], "score": r["score"]} for r in actual.values()]
        by_type = {
            name: [r for r in actual.values() if r["duration"] == name]
            for name in ("short", "medium", "long")
        }
        report = {
            "scope": "all 2700 VideoMME questions, freshly inferred",
            "question_count": len(actual),
            "accuracy_percent": {
                name: metrics.metric(values) for name, values in by_type.items()
            },
            "overall_accuracy_percent": metrics.metric(rows),
            "baseline_b0_accuracy_percent": {
                name: metrics.metric([r for r in ref.values() if r["duration"] == name])
                for name in ("short", "medium", "long")
            },
            "baseline_b0_overall_percent": metrics.metric(list(ref.values())),
            "paired_transitions": metrics.transitions(ref, actual),
            "samples": str(samples[0]),
            "samples_sha256": metrics.sha(samples[0]),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        write(out / "report.json", report)
        state.update(status="completed", completed_at_utc=report["completed_at_utc"],
                     overall_accuracy_percent=report["overall_accuracy_percent"],
                     report=str(out / "report.json"))
        write(out / "status.json", state)
    except BaseException as error:
        traceback.print_exc()
        state.update(status="failed", error=str(error), completed_at_utc=datetime.now(timezone.utc).isoformat())
        write(out / "status.json", state)
        raise


if __name__ == "__main__":
    main()
