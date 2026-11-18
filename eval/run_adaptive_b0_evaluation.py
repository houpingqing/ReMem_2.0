#!/usr/bin/env python3
"""Evaluate newly regenerated B0 frames and require end-to-end reproduction."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from run_adaptive_b0 import ROOT, command, frozen_source_hashes, now, sha, write_json


REFERENCE_SAMPLES = ROOT / (
    "results/videomme_32_5e3401d_detquery_long30/evaluation/"
    "models__Qwen3-VL-8B-Instruct/20261117_160957_samples_videomme_remem.jsonl"
)


def read_answers(path):
    result = {}
    with Path(path).open() as handle:
        for line in handle:
            row = json.loads(line)["videomme_perception_score"]
            qid = str(row["question_id"])
            if qid in result:
                raise ValueError(f"Duplicate answer: {qid}")
            result[qid] = row
    if len(result) != 2700:
        raise ValueError(f"Expected 2700 answers: {path}")
    return result


def compare_answers(reference, actual):
    old, new = read_answers(reference), read_answers(actual)
    if old.keys() != new.keys():
        raise ValueError("Evaluation question IDs differ from the frozen run")
    differences = []
    groups = defaultdict(list)
    for qid, item in old.items():
        other = new[qid]
        for key in ("duration", "answer", "videoID"):
            if item[key] != other[key]:
                raise ValueError(f"Changed evaluation metadata: {qid}/{key}")
        groups[other["duration"]].append(float(other["score"]))
        if item["pred_answer"] != other["pred_answer"] or item["score"] != other["score"]:
            differences.append({"question_id": qid, "old_prediction": item["pred_answer"],
                                "new_prediction": other["pred_answer"],
                                "old_score": item["score"], "new_score": other["score"]})
    metrics = {group: sum(values) / len(values) * 100 for group, values in groups.items()}
    metrics["overall"] = sum(float(r["score"]) for r in new.values()) / len(new) * 100
    return {"passed": not differences, "question_count": len(new), "metrics_percent": metrics,
            "changed_predictions_or_scores": len(differences), "differences": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b0-dir", default="results/adaptive_granularity_v1/B0")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--output-name", default="evaluation_check",
                        help="Fresh attempt directory directly under B0")
    args = parser.parse_args()
    b0 = (ROOT / args.b0_dir).resolve()
    if ROOT not in b0.parents:
        raise ValueError("B0 must be within the project")
    comparison = json.loads((b0 / "comparison.json").read_text())
    if not comparison.get("passed") or comparison.get("identical_questions") != 2700:
        raise ValueError("Selection comparison must pass before B0 evaluation")
    selected = b0 / "val_qa_selected.json"
    if sha(selected) != comparison["actual_sha256"]:
        raise ValueError("Selected annotation changed after comparison")
    if Path(args.output_name).name != args.output_name or args.output_name in {".", ".."}:
        raise ValueError("Output name must be a single directory name")
    output = b0 / args.output_name
    output.mkdir(exist_ok=False)
    state = {"stage": "B0", "status": "preflight", "runner_pid": os.getpid(),
             "started_at_utc": now(), "scope": "Fresh evaluation of regenerated annotation"}
    write_json(output / "status.json", state)
    try:
        sources = frozen_source_hashes()
        devices = [int(x) for x in args.gpus.split(",")]
        if len(devices) != 4 or len(set(devices)) != 4:
            raise ValueError("Use four distinct GPUs, matching baseline")
        gpu_report = command("nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                             "--format=csv,noheader,nounits")
        gpu_rows = {int(parts[0]): parts for parts in
                    ([x.strip() for x in line.split(",")] for line in gpu_report.splitlines())}
        if any(int(gpu_rows[d][1]) > 512 or int(gpu_rows[d][2]) > 10 for d in devices):
            raise RuntimeError("Requested GPUs are busy; keep B0 pending and wait for idle GPUs")
        evaluator = Path("/mnt/d/hpq/lmms-eval")
        selection_manifest = json.loads((b0 / "manifest.json").read_text())
        adapter_hashes = {name: sha(evaluator / name) for name in selection_manifest["adapter_hashes"]}
        if adapter_hashes != selection_manifest["adapter_hashes"]:
            raise ValueError("Adapter changed since B0 selection began")
        launch = [str(Path(sys.executable).parent / "accelerate"), "launch", "--num_processes", "4",
                  "--main_process_port", "12345", "-m", "lmms_eval", "--model", "qwen3_vl",
                  "--force_simple", "--model_args",
                  "pretrained=/mnt/d/hpq/models/Qwen3-VL-8B-Instruct,use_topk=True,nframes=32,max_pixels=786432,enable_thinking=False",
                  "--tasks", "videomme_remem", "--batch_size", "1", "--log_samples",
                  "--output_path", str(output / "evaluation"), "--verbosity", "INFO"]
        manifest = {"stage": "B0", "scope": state["scope"], "command": launch,
                    "selected_annotation": str(selected), "selected_sha256": sha(selected),
                    "reference_samples": str(REFERENCE_SAMPLES), "reference_samples_sha256": sha(REFERENCE_SAMPLES),
                    "source_hashes": sources, "adapter_hashes": adapter_hashes,
                    "gpu_report_at_launch": gpu_report, "cuda_visible_devices": args.gpus,
                    "project_commit": command("git", "rev-parse", "HEAD")}
        write_json(output / "manifest.json", manifest)
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=args.gpus, REMEM_VIDEOMME_ANNOTATION=str(selected),
                   REMEM_VIDEOMME_VIDEO_ROOT=str(ROOT / "VideoMME/videos"), PYTHONUNBUFFERED="1",
                   PYTHONPATH=f"{evaluator}:{ROOT}:" + env.get("PYTHONPATH", ""))
        state.update(status="evaluating", evaluation_log=str(output / "evaluation.log"))
        write_json(output / "status.json", state)
        with (output / "evaluation.log").open("w") as log:
            subprocess.run(launch, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if sha(selected) != manifest["selected_sha256"] or frozen_source_hashes() != sources:
            raise ValueError("Source or annotation changed during evaluation")
        if {name: sha(evaluator / name) for name in adapter_hashes} != adapter_hashes:
            raise ValueError("Adapter changed during evaluation")
        samples = list((output / "evaluation").rglob("*samples_videomme_remem.jsonl"))
        if len(samples) != 1:
            raise ValueError(f"Expected one fresh sample result; found {len(samples)}")
        report = compare_answers(REFERENCE_SAMPLES, samples[0])
        report.update(selection_passed=True, new_samples=str(samples[0]),
                      new_samples_sha256=sha(samples[0]), checked_at_utc=now())
        write_json(b0 / "acceptance.json", report)
        if not report["passed"]:
            raise RuntimeError("Fresh B0 predictions differ; remain at B0 and inspect acceptance.json")
        state.update(status="passed", completed_at_utc=now(), metrics_percent=report["metrics_percent"])
        write_json(output / "status.json", state)
        print("B0 end-to-end acceptance passed; E1 may proceed.", flush=True)
        return 0
    except BaseException as error:
        state.update(status="failed", completed_at_utc=now(), error=str(error))
        write_json(output / "status.json", state)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
