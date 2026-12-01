#!/usr/bin/env python3
"""Run a gated EgoJev smoke check and full VideoMME comparison against B0."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
EVALUATOR_REPO = Path("/mnt/d/hpq/lmms-eval")
EVALUATOR_COMMIT = "f550079433cd1fcc648f85fe826adefd37f8db25"
BASELINE = ROOT / "results/adaptive_granularity_v1/B0/val_qa_selected.json"
ACCEPTANCE = ROOT / "results/adaptive_granularity_v1/B0/acceptance.json"
REFERENCE_SAMPLES = Path(json.loads(ACCEPTANCE.read_text())["new_samples"])


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def wait_for_gpus(gpu_ids, log, state_path, state, allow_shared):
    from run_egojev_selection import check_gpus

    while True:
        try:
            check_gpus(gpu_ids, allow_shared)
        except RuntimeError as error:
            state.update(status="waiting_for_gpus", gpu_status=str(error), updated_at_utc=now())
            write_json(state_path, state)
            log.write(f"[{now()}] {error}\n")
            time.sleep(60)
        else:
            state.pop("gpu_status", None)
            log.write(f"[{now()}] GPUs ready: {gpu_ids}, sharing authorized: {allow_shared}\n")
            return


def run_logged(command: list[str], cwd: Path, env: dict, log_path: Path, root_log) -> None:
    root_log.write(f"[{now()}] start: {' '.join(command)}\n")
    root_log.flush()
    with log_path.open("w", encoding="utf-8") as out:
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            root_log.write(f"[{now()}] pid={proc.pid} running; log={log_path}\n")
            root_log.flush()
            time.sleep(60)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command)
    root_log.write(f"[{now()}] completed: {log_path}\n")
    root_log.flush()


def snapshot_evaluator(path: Path) -> None:
    # The local evaluator git repo tracks only a few overrides.
    shutil.copytree(EVALUATOR_REPO / "lmms_eval", path / "lmms_eval",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    expected = json.loads((ROOT / "results/adaptive_granularity_v1/B0/manifest.json").read_text())
    for relative, expected_hash in expected["adapter_hashes"].items():
        content = subprocess.check_output(
            ["git", "-C", str(EVALUATOR_REPO), "show", f"{EVALUATOR_COMMIT}:{relative}"]
        )
        target = path / relative
        target.write_bytes(content)
        if sha(target) != expected_hash:
            raise RuntimeError(f"Frozen B0 evaluator hash mismatch: {relative}")


def evaluate(selection: Path, output: Path, gpu_ids: list[int], evaluator: Path,
             limit: int | None, root_log, *, port: int = 12345) -> dict:
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "egojev_eval_metrics", ROOT / "eval/run_adaptive_e1_evaluation.py"
    )
    metrics = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(metrics)
    output.mkdir(parents=True, exist_ok=False)
    launch = [
        str(Path(sys.executable).parent / "accelerate"), "launch",
        *( ["--multi_gpu"] if len(gpu_ids) > 1 else []),
        "--num_processes", str(len(gpu_ids)), "--main_process_port", str(port),
        "-m", "lmms_eval", "--model", "qwen3_vl", "--force_simple",
        "--model_args",
        "pretrained=/mnt/d/hpq/models/Qwen3-VL-8B-Instruct,use_topk=True,nframes=32,max_pixels=786432,enable_thinking=False",
        "--tasks", "videomme_remem", "--batch_size", "1", "--log_samples",
        "--output_path", str(output / "lmms_eval"), "--verbosity", "INFO",
    ]
    if limit is not None:
        launch.extend(["--limit", str(limit)])
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(map(str, gpu_ids)),
        REMEM_VIDEOMME_ANNOTATION=str(selection.resolve()),
        REMEM_VIDEOMME_VIDEO_ROOT=str(ROOT / "VideoMME/videos"),
        HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1",
        PYTHONPATH=f"{evaluator}:{ROOT}:" + env.get("PYTHONPATH", ""),
    )
    run_logged(launch, ROOT, env, output / "evaluation.log", root_log)
    sample_files = list((output / "lmms_eval").rglob("*samples_videomme_remem.jsonl"))
    if len(sample_files) != 1:
        raise RuntimeError(f"Expected one sample file, got {len(sample_files)}")
    actual = metrics.read_samples(sample_files[0], expected_count=limit or 2700)
    reference = metrics.read_samples(REFERENCE_SAMPLES)
    if limit is None and actual.keys() != reference.keys():
        raise RuntimeError("Full EgoJev and frozen B0 question IDs differ")
    rows = list(actual.values())
    by_duration = {name: [r for r in rows if r["duration"] == name]
                   for name in ("short", "medium", "long")}
    report = {
        "scope": f"{'first '+str(limit)+' evaluator questions' if limit else 'all 2700 VideoMME questions'}",
        "question_count": len(rows),
        "accuracy_percent": {name: metrics.metric(items) if items else None
                             for name, items in by_duration.items()},
        "overall_accuracy_percent": metrics.metric(rows),
        "baseline_b0_accuracy_percent": {
            name: metrics.metric([r for r in reference.values() if r["duration"] == name])
            for name in ("short", "medium", "long")
        },
        "baseline_b0_overall_percent": metrics.metric(list(reference.values())),
        "sample_path": str(sample_files[0]), "sample_sha256": sha(sample_files[0]),
        "completed_at_utc": now(),
    }
    if limit is None:
        report["paired_transitions"] = metrics.transitions(reference, actual)
        report["delta_pp"] = {
            name: report["accuracy_percent"][name] - report["baseline_b0_accuracy_percent"][name]
            for name in ("short", "medium", "long")
        }
        report["delta_pp"]["overall"] = (
            report["overall_accuracy_percent"] - report["baseline_b0_overall_percent"]
        )
    write_json(output / "report.json", report)
    return report


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--attempt-dir", default=None)
    parser.add_argument("--allow-shared-gpus", action="store_true")
    args = parser.parse_args()
    gpu_ids = [int(x) for x in args.gpus.split(",")]
    if len(gpu_ids) != 4 or len(set(gpu_ids)) != 4:
        raise ValueError("Use four distinct GPUs, matching the frozen four-process baseline")
    base = ROOT / "results/adaptive_granularity_v1/egojev_v1"
    if args.attempt_dir:
        attempt = (ROOT / args.attempt_dir).resolve()
    else:
        index = 1
        while (base / f"attempt_{index:03d}").exists():
            index += 1
        attempt = base / f"attempt_{index:03d}"
    if ROOT not in attempt.parents:
        raise ValueError("Experiment output must stay inside the project")
    attempt.mkdir(parents=True, exist_ok=False)
    state_path = attempt / "status.json"
    state = {"status": "preflight", "stage": "EgoJev full experiment", "started_at_utc": now(),
             "gpus": gpu_ids, "allow_shared_gpus": args.allow_shared_gpus, "baseline": str(BASELINE), "baseline_acceptance": str(ACCEPTANCE)}
    write_json(state_path, state)
    temp_worktree = Path(tempfile.mkdtemp(prefix="lmms-eval-egojev-"))
    sharing_flags = ["--allow-shared-gpus"] if args.allow_shared_gpus else []
    try:
        acceptance = json.loads(ACCEPTANCE.read_text())
        if not acceptance.get("passed") or acceptance.get("question_count") != 2700:
            raise RuntimeError("Frozen B0 acceptance is missing or failed")
        if sha(REFERENCE_SAMPLES) != acceptance["new_samples_sha256"]:
            raise RuntimeError("Frozen B0 sample reference changed")
        manifest = json.loads((ROOT / "results/adaptive_granularity_v1/B0/manifest.json").read_text())
        if manifest.get("adapter_commit") != EVALUATOR_COMMIT:
            raise RuntimeError("Pinned lmms-eval commit differs from frozen B0")
        with (attempt / "experiment.log").open("w", encoding="utf-8", buffering=1) as log:
            state.update(status="waiting_for_gpus", updated_at_utc=now())
            write_json(state_path, state)
            wait_for_gpus(gpu_ids, log, state_path, state, args.allow_shared_gpus)
            snapshot_evaluator(temp_worktree)
            env = os.environ.copy()
            env.update(PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1")
            state.update(status="smoke_selection", stage="one-video smoke selection")
            write_json(state_path, state)
            smoke_attempt = attempt.relative_to(ROOT) / "smoke"
            run_logged([
                sys.executable, str(ROOT / "eval/run_egojev_selection.py"),
                "--attempt-dir", str(smoke_attempt), "--gpus", str(gpu_ids[0]), "--max-videos", "1", *sharing_flags,
            ], ROOT, env, attempt / "smoke_selection.log", log)
            wait_for_gpus(gpu_ids, log, state_path, state, args.allow_shared_gpus)
            smoke_annotation = attempt / "smoke/selection/val_qa_selected.json"
            state.update(status="smoke_evaluation", stage="three-question answering smoke check")
            write_json(state_path, state)
            smoke = evaluate(smoke_annotation, attempt / "smoke/evaluation", gpu_ids[:1], temp_worktree, 3, log)
            write_json(attempt / "smoke/report.json", smoke)

            wait_for_gpus(gpu_ids, log, state_path, state, args.allow_shared_gpus)
            state.update(status="full_selection", stage="full 2700-question EgoJev selection")
            write_json(state_path, state)
            full_attempt = attempt.relative_to(ROOT)
            run_logged([
                sys.executable, str(ROOT / "eval/run_egojev_selection.py"),
                "--attempt-dir", str(full_attempt), "--gpus", args.gpus, *sharing_flags,
            ], ROOT, env, attempt / "selection.log", log)
            wait_for_gpus(gpu_ids, log, state_path, state, args.allow_shared_gpus)
            state.update(status="full_evaluation", stage="full 2700-question Qwen3-VL evaluation")
            write_json(state_path, state)
            full_report = evaluate(attempt / "selection/val_qa_selected.json",
                                   attempt / "evaluation", gpu_ids, temp_worktree, None, log)
            write_json(attempt / "report.json", full_report)
            state.update(status="completed", completed_at_utc=now(), report=str(attempt / "report.json"),
                         accuracy_percent=full_report["accuracy_percent"],
                         overall_accuracy_percent=full_report["overall_accuracy_percent"],
                         delta_pp=full_report["delta_pp"])
            write_json(state_path, state)
        return 0
    except BaseException as error:
        state.update(status="failed", error=str(error), completed_at_utc=now())
        write_json(state_path, state)
        with (attempt / "experiment.log").open("a", encoding="utf-8") as log:
            log.write(f"[{now()}] FAILED: {error}\n")
            traceback.print_exc(file=log)
        return 1
    finally:
        shutil.rmtree(temp_worktree)


if __name__ == "__main__":
    raise SystemExit(main())
