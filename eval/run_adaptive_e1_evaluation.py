#!/usr/bin/env python3
"""Evaluate one completed E1 annotation and write split-aware diagnostics."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EVALUATOR = Path("/mnt/d/hpq/lmms-eval")
REFERENCE_SAMPLES = ROOT / (
    "results/videomme_32_5e3401d_detquery_long30/evaluation/"
    "models__Qwen3-VL-8B-Instruct/20261117_160957_samples_videomme_remem.jsonl"
)
MODEL = "/mnt/d/hpq/models/Qwen3-VL-8B-Instruct"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def command(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def read_samples(path: Path, expected_count: int = 2700) -> dict[str, dict]:
    result = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)["videomme_perception_score"]
            qid = str(row["question_id"])
            if qid in result:
                raise ValueError(f"Duplicate sample question_id: {qid}")
            result[qid] = row
    if len(result) != expected_count:
        raise ValueError(f"Expected {expected_count} samples in {path}, got {len(result)}")
    return result


def metric(rows: list[dict]) -> float:
    return 100.0 * sum(float(row["score"]) for row in rows) / len(rows) if rows else float("nan")


def grouped_metrics(samples: dict[str, dict], annotations: dict[str, dict], split: dict) -> dict:
    dev = set(split["dev_video_ids"])
    groups = {
        "all": list(samples.values()),
        "short": [row for row in samples.values() if row["duration"] == "short"],
        "medium": [row for row in samples.values() if row["duration"] == "medium"],
        "long": [row for row in samples.values() if row["duration"] == "long"],
        "dev": [row for row in samples.values() if str(row["videoID"]) in dev],
        "holdout": [row for row in samples.values() if str(row["videoID"]) not in dev],
    }
    for name, predicate in {
        "g_low_0_3": lambda g: g <= 0.3,
        "g_mid_0_3_0_7": lambda g: 0.3 < g < 0.7,
        "g_high_0_7": lambda g: g >= 0.7,
    }.items():
        groups[name] = [row for qid, row in samples.items() if predicate(float(annotations[qid]["granularity"]))]
    return {name: {"count": len(rows), "accuracy_percent": metric(rows)} for name, rows in groups.items()}


def transitions(reference: dict[str, dict], actual: dict[str, dict]) -> dict:
    counts = Counter()
    by_video = defaultdict(lambda: Counter())
    for qid, old in reference.items():
        new = actual[qid]
        old_correct = float(old["score"]) == 1.0
        new_correct = float(new["score"]) == 1.0
        key = ("correct" if old_correct else "wrong") + "_to_" + ("correct" if new_correct else "wrong")
        counts[key] += 1
        by_video[str(new["videoID"])][key] += 1
    changed_videos = {
        video: dict(counter)
        for video, counter in by_video.items()
        if counter["correct_to_wrong"] or counter["wrong_to_correct"]
    }
    return {
        "question_transitions": dict(counts),
        "prediction_changed_count": sum(
            reference[qid]["pred_answer"] != actual[qid]["pred_answer"] for qid in reference
        ),
        "score_changed_count": sum(
            float(reference[qid]["score"]) != float(actual[qid]["score"]) for qid in reference
        ),
        "changed_video_count": len(changed_videos),
        "changed_questions_by_video": changed_videos,
    }


def candidate_stats(rows: dict[str, dict], reference_rows: dict[str, dict]) -> dict:
    diagnostics = [row.get("e1_diagnostics", {}) for row in rows.values()]
    counts = [int(item.get("candidate_count", 0)) for item in diagnostics]
    encoded = [int(item.get("encoded_frame_count", 0)) for item in diagnostics]
    selected_changes = [
        set(rows[qid].get("frame_idx", [])) != set(reference_rows[qid].get("frame_idx", []))
        for qid in rows
    ]
    return {
        "mean_candidate_count": sum(counts) / len(counts),
        "mean_encoded_frame_count": sum(encoded) / len(encoded),
        "min_candidate_count": min(counts),
        "max_candidate_count": max(counts),
        "selected_frame_set_changed_count": sum(selected_changes),
        "selected_frame_set_changed_percent": 100.0 * sum(selected_changes) / len(selected_changes),
        "mean_selected_frame_count": sum(len(rows[qid].get("frame_idx", [])) for qid in rows) / len(rows),
        "fallback_rows": sum(bool(item.get("fallback_reason")) for item in diagnostics),
    }


def scoped_metrics(actual, reference, annotations):
    groups = {"long": list(actual), "g_low_0_3": [], "g_mid_0_3_0_7": [], "g_high_0_7": []}
    for qid in actual:
        g = float(annotations[qid]["granularity"])
        groups["g_low_0_3" if g <= 0.3 else "g_high_0_7" if g >= 0.7 else "g_mid_0_3_0_7"].append(qid)
    result = {}
    for name, ids in groups.items():
        if not ids:
            result[name] = {"count": 0, "accuracy_percent": None}
            continue
        score = metric([actual[qid] for qid in ids])
        b0 = metric([reference[qid] for qid in ids])
        diagnostics = [annotations[qid]["e1_diagnostics"] for qid in ids]
        result[name] = {
            "count": len(ids), "accuracy_percent": score, "baseline_percent": b0, "delta_pp": score - b0,
            "transitions": transitions({q: reference[q] for q in ids}, {q: actual[q] for q in ids})["question_transitions"],
            **{f"mean_{key}": sum(d[key] for d in diagnostics) / len(ids) for key in (
                "candidate_fps", "selected_local_window_count", "selected_new_local_count",
                "selected_outside_windows_count", "selected_temporal_span_sec", "global_anchor_count",
            )},
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt-dir", required=True)
    parser.add_argument("--variant", choices=("adaptive", "low", "mid", "high", "fixed"), required=True)
    parser.add_argument("--output-name", required=True)
    parser.add_argument("--gpus", default="0,1,2,3")
    args = parser.parse_args()
    attempt = (ROOT / args.attempt_dir).resolve()
    output = attempt / args.output_name
    annotation = attempt / args.variant / "val_qa_selected.json"
    status_path = output / "status.json"
    if ROOT not in attempt.parents or output.parent != attempt or output.exists():
        raise ValueError("E1 evaluation output must be a new directory inside the project")
    output.mkdir(parents=True)
    state = {
        "stage": "E1", "status": "preflight", "runner_pid": os.getpid(),
        "variant": args.variant, "started_at_utc": now(),
        "evaluation_log": str(output / "evaluation.log"),
    }
    write_json(status_path, state)
    try:
        selection_status = json.loads((attempt / "status.json").read_text())
        if selection_status.get("status") != "selection_passed" or not annotation.is_file():
            raise ValueError("E1 selection must pass before evaluation")
        config = json.loads((attempt / "config.json").read_text())
        manifest = json.loads((attempt / "manifest.json").read_text())
        scoped = config.get("stage") == "E1c"
        state.update(stage=config.get("stage", "E1"), scope=config.get("scope"))
        if scoped:
            from eval.run_adaptive_e1c import check_gpus
            gpu_ids = check_gpus(args.gpus)
            expected_ids = set(config["question_ids"])
            if not expected_ids:
                raise ValueError("E1c scope cannot be empty")
        else:
            if args.gpus != "0,1,2,3":
                raise ValueError("E1 evaluation must use four authorized GPUs")
            gpu_ids = [0, 1, 2, 3]
            expected_ids = None
        annotations = json.loads(annotation.read_text())
        expected_count = len(expected_ids) if scoped else 2700
        if len(annotations) != expected_count:
            raise ValueError(f"Annotation must contain {expected_count} questions")
        annotation_index = {str(row["question_id"]): row for row in annotations}
        if len(annotation_index) != expected_count or (scoped and set(annotation_index) != expected_ids):
            raise ValueError("Annotation question IDs do not match the expected scope")
        if scoped and any(row.get("video_duration_type") != "long" for row in annotations):
            raise ValueError("E1c scope must only contain long videos")
        split = config.get("split")
        split_count = (
            len(split.get("dev_video_ids", [])) + len(split.get("holdout_video_ids", []))
            if isinstance(split, dict) else -1
        )
        if not isinstance(split, dict) or split_count != int(split.get("video_count", -2)):
            from eval import run_adaptive_e1 as split_source
            split = split_source.split_videos([str(row["videoID"]) for row in annotations])
        fixed_control_density = float(config.get("fixed_control_density_fps", 0.55))
        gpu_report = command(
            "nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        )
        for line in gpu_report.splitlines():
            fields = [value.strip() for value in line.split(",")]
            if fields and int(fields[0]) in gpu_ids and (int(fields[1]) > 512 or int(fields[2]) > 10):
                raise RuntimeError(f"GPU {fields[0]} is busy; keep E1 evaluation pending")
        task = "videomme_remem"
        task_args = []
        frozen_task = EVALUATOR / "lmms_eval/tasks/videomme/videomme_remem.yaml"
        if scoped:
            task = "videomme_remem_e1c"
            task_dir = output / "task_config"
            task_dir.mkdir()
            task_path = task_dir / f"{task}.yaml"
            yaml_text = frozen_task.read_text().replace("task: videomme_remem\n", f"task: {task}\n")
            yaml_text = yaml_text.replace("!function utils.", "!function lmms_eval.tasks.videomme.utils.")
            task_path.write_text(yaml_text + "\nprocess_docs: !function eval.e1c_task.filter_questions\n", encoding="utf-8")
            task_args = ["--include_path", str(task_dir)]
        launch = [
            str(Path(sys.executable).parent / "accelerate"), "launch",
            *(["--multi_gpu"] if len(gpu_ids) > 1 else []), "--num_processes", str(len(gpu_ids)),
            "--main_process_port", "12345", "-m", "lmms_eval", "--model", "qwen3_vl",
            "--force_simple", "--model_args",
            f"pretrained={MODEL},use_topk=True,nframes=32,max_pixels=786432,enable_thinking=False",
            "--tasks", task, *task_args, "--batch_size", "1", "--log_samples",
            "--output_path", str(output / "evaluation"), "--verbosity", "INFO",
        ]
        evaluator_files = [
            EVALUATOR / "lmms_eval/models/simple/qwen3_vl.py",
            EVALUATOR / "lmms_eval/tasks/videomme/utils.py",
            EVALUATOR / "lmms_eval/tasks/videomme/videomme_remem.yaml",
        ]
        adapter_hashes = {str(path.relative_to(EVALUATOR)): sha(path) for path in evaluator_files}
        if scoped:
            frozen = json.loads((ROOT / "results/adaptive_granularity_v1/B0/manifest.json").read_text())
            if adapter_hashes != frozen["adapter_hashes"]:
                raise ValueError("Evaluation adapter differs from frozen B0")
        eval_manifest = {
            "stage": state["stage"], "scope": state["scope"], "variant": args.variant, "command": launch,
            "annotation": str(annotation), "annotation_sha256": sha(annotation),
            "reference_samples": str(REFERENCE_SAMPLES), "reference_samples_sha256": sha(REFERENCE_SAMPLES),
            "config_sha256": sha(attempt / "config.json"),
            "selection_manifest_project_commit": manifest.get("project_commit"),
            "adapter_commit": command("git", "rev-parse", "HEAD", cwd=EVALUATOR),
            "adapter_hashes": adapter_hashes,
            "gpu_report_at_launch": gpu_report, "cuda_visible_devices": args.gpus,
        }
        if scoped:
            eval_manifest["scoped_task_sha256"] = sha(task_path)
            eval_manifest["scope_filter_sha256"] = sha(ROOT / "eval/e1c_task.py")
        write_json(output / "manifest.json", eval_manifest)
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES=args.gpus,
            REMEM_VIDEOMME_ANNOTATION=str(annotation),
            REMEM_VIDEOMME_VIDEO_ROOT=str(ROOT / "VideoMME/videos"),
            PYTHONUNBUFFERED="1",
            PYTHONPATH=f"{EVALUATOR}:{ROOT}:" + env.get("PYTHONPATH", ""),
        )
        state.update(status="evaluating")
        write_json(status_path, state)
        with (output / "evaluation.log").open("w", encoding="utf-8") as log:
            subprocess.run(launch, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        samples = list((output / "evaluation").rglob(f"*samples_{task}.jsonl"))
        if len(samples) != 1:
            raise ValueError(f"Expected one sample file, found {len(samples)}")
        actual = read_samples(samples[0], expected_count)
        reference = read_samples(REFERENCE_SAMPLES)
        if scoped:
            if set(actual) != expected_ids or any(row["duration"] != "long" for row in actual.values()):
                raise ValueError("Evaluator returned questions outside the E1c scope")
            reference = {qid: reference[qid] for qid in sorted(expected_ids)}
            if any((actual[q]["answer"], actual[q]["videoID"]) != (reference[q]["answer"], reference[q]["videoID"])
                   for q in expected_ids):
                raise ValueError("Scoped evaluator reference answers or video IDs differ from B0")
        if actual.keys() != reference.keys():
            raise ValueError("E1 and baseline sample question IDs differ")
        all_rows = scoped_metrics(actual, reference, annotation_index) if scoped else grouped_metrics(actual, annotation_index, split)
        report = {
            "stage": state["stage"], "scope": state["scope"], "variant": args.variant, "evaluation_passed": True,
            "question_count": len(actual), "metrics_percent": all_rows,
            "transitions": transitions(reference, actual),
            "candidate_stats": candidate_stats(annotation_index, {
                str(row["question_id"]): row for row in json.loads(
                    (ROOT / "results/adaptive_granularity_v1/B0/val_qa_selected.json").read_text()
                )
            }),
            "samples": str(samples[0]), "samples_sha256": sha(samples[0]),
            "completed_at_utc": now(),
            "selection_variable": "candidate_density_only",
            "fixed_control_density_fps": fixed_control_density,
            "note": ("Paired long-video-only results against frozen B0 on identical question IDs."
                     if scoped else "Scores are reported for development and holdout video splits; answer data is not used by selection."),
        }
        write_json(output / "report.json", report)
        _write_status = {
            **state, "status": "completed", "completed_at_utc": report["completed_at_utc"],
            "question_count": len(actual), "metrics_percent": all_rows,
            "report": str(output / "report.json"),
        }
        write_json(status_path, _write_status)
        return 0
    except BaseException as error:
        write_json(status_path, {**state, "status": "failed", "completed_at_utc": now(), "error": str(error)})
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
