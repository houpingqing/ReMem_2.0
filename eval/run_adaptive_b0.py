#!/usr/bin/env python3
"""Regenerate the frozen frame selection and compare it by question ID.

This runner does not enable E1 or change baseline source. Run with the remem
environment Python; follow frame_selection.log for the selector's progress.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
FROZEN_COMMIT = "1e8318c"
INPUT = ROOT / "VideoMME/val_qa_gpt4o_2024_11_20.json"
REFERENCE = ROOT / "results/videomme_32_5e3401d_detquery_long30/val_qa_selected.json"
INPUT_SHA = "2c9a119b898a85c471323365971b3557886aa5a1a23a3c6004aca9b7b56a6e99"
REFERENCE_SHA = "fe44aab740b95512d569246112b33a8158fcd1a2437a2d948abffcc6f2bbfe68"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def frozen_source_hashes() -> dict[str, str]:
    files = command("git", "ls-tree", "-r", "--name-only", FROZEN_COMMIT).splitlines()
    hashes = {}
    for name in files:
        if not name.endswith(".py"):
            continue
        expected = hashlib.sha256(subprocess.check_output(
            ["git", "show", f"{FROZEN_COMMIT}:{name}"], cwd=ROOT
        )).hexdigest()
        if sha(ROOT / name) != expected:
            raise RuntimeError(f"Frozen source changed: {name}")
        hashes[name] = expected
    return hashes


def indexed_rows(path: Path) -> dict[str, dict]:
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or len(rows) != 2700:
        raise RuntimeError(f"Expected 2700 questions: {path}")
    result = {str(row["question_id"]): row for row in rows}
    if len(result) != len(rows):
        raise RuntimeError(f"Duplicate question IDs: {path}")
    return result


def compare(reference: Path, actual: Path) -> dict:
    expected = indexed_rows(reference)
    observed = indexed_rows(actual)
    if expected.keys() != observed.keys():
        raise RuntimeError("Selected annotation question IDs differ from baseline")
    fields = Counter()
    examples = []
    changed_questions = 0
    for qid, row in expected.items():
        other = observed[qid]
        indices = other.get("frame_idx", [])
        if (not indices or len(indices) > 32 or len(set(indices)) != len(indices)
                or indices != sorted(indices)
                or any(not isinstance(i, int) or i < 0 for i in indices)):
            raise RuntimeError(f"Invalid original frame IDs for {qid}")
        changed = [key for key in sorted(row.keys() | other.keys())
                   if (key in row) != (key in other) or row.get(key) != other.get(key)]
        if changed:
            changed_questions += 1
            fields.update(changed)
            if len(examples) < 30:
                examples.append({"question_id": qid, "changed_fields": changed,
                                 "baseline_frame_idx": row.get("frame_idx"),
                                 "actual_frame_idx": indices})
    return {
        "passed": changed_questions == 0,
        "question_count": len(expected),
        "identical_questions": len(expected) - changed_questions,
        "changed_questions": changed_questions,
        "changed_fields": dict(fields),
        "examples": examples,
        "reference_sha256": sha(reference),
        "actual_sha256": sha(actual),
        "comparison": "Exact per-question JSON values, including frame_idx, subtitles, events and scores",
        "note": "File hashes may differ if JSON formatting or row order differs; every question value must match.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/adaptive_granularity_v1/B0")
    parser.add_argument("--gpus", default="0,1,2,3")
    args = parser.parse_args()
    output = (ROOT / args.output_dir).resolve()
    if output.exists():
        raise RuntimeError(f"Output exists; select a fresh directory: {output}")
    if ROOT not in output.parents:
        raise RuntimeError("Output must be inside the project")
    output.mkdir(parents=True)
    status_path = output / "status.json"
    state = {"stage": "B0", "status": "preflight", "started_at_utc": now(),
             "runner_pid": os.getpid(), "next_stage": "E1, only after B0 passes"}
    write_json(status_path, state)
    started = time.monotonic()
    try:
        sources = frozen_source_hashes()
        if sha(INPUT) != INPUT_SHA or sha(REFERENCE) != REFERENCE_SHA:
            raise RuntimeError("Frozen input or reference annotation hash changed")
        inputs = indexed_rows(INPUT)
        reference = indexed_rows(REFERENCE)
        if inputs.keys() != reference.keys():
            raise RuntimeError("Parsed and reference annotations have different question IDs")
        for row in inputs.values():
            if row.get("granularity") is None or not row.get("entity_keywords"):
                raise RuntimeError("Incomplete query parsing")
            if not (ROOT / "VideoMME/videos" / row["video_name"]).is_file():
                raise RuntimeError(f"Missing video: {row['video_name']}")
        devices = [int(x) for x in args.gpus.split(",")]
        if len(set(devices)) != len(devices) or len(devices) != 4:
            raise RuntimeError("B0 expects four distinct GPUs, as in the frozen run")
        gpu_report = command("nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
                             "--format=csv,noheader,nounits")
        gpu_rows = {int(parts[0]): parts for parts in
                    ([v.strip() for v in line.split(",")] for line in gpu_report.splitlines())}
        for device in devices:
            parts = gpu_rows[device]
            if int(parts[2]) > 512 or int(parts[3]) > 10:
                raise RuntimeError(f"GPU {device} is busy; refusing to launch on it")
        selected = output / "val_qa_selected.json"
        selection_command = [
            sys.executable, str(ROOT / "frame_select_v2.py"),
            "--label-path", str(INPUT), "--video-root", str(ROOT / "VideoMME/videos"),
            "--subtitle-root", str(ROOT / "VideoMME/subtitle/subtitle"),
            "--output-path", str(selected), "--clip-model", "openai/clip-vit-large-patch14-336",
            "--num-frames", "32", "--seed", "1234", "--pelt-penalty", "5",
            "--min-event-samples", "5", "--boundary-stride", "5",
            "--long-video-threshold", "1200", "--long-video-stride", "30",
        ]
        packages = {}
        for name in ("torch", "transformers", "accelerate", "decord", "numpy", "ruptures", "qwen-vl-utils"):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                packages[name] = None
        evaluator = Path("/mnt/d/hpq/lmms-eval")
        adapter_files = ["lmms_eval/models/simple/qwen3_vl.py", "lmms_eval/tasks/videomme/utils.py",
                         "lmms_eval/tasks/videomme/videomme_remem.yaml"]
        (output / "project.patch").write_bytes(subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT))
        (output / "adapter.patch").write_bytes(subprocess.check_output(
            ["git", "diff", "HEAD", "--", *adapter_files], cwd=evaluator))
        manifest = {"stage": "B0", "frozen_commit": FROZEN_COMMIT,
                    "project_commit": command("git", "rev-parse", "HEAD"),
                    "project_branch": command("git", "branch", "--show-current"),
                    "project_status": command("git", "status", "--short"),
                    "source_hashes": sources, "runner_sha256": sha(Path(__file__)),
                    "input": str(INPUT), "input_sha256": INPUT_SHA,
                    "reference": str(REFERENCE), "reference_sha256": REFERENCE_SHA,
                    "selection_command": selection_command, "packages": packages,
                    "gpu_report_at_launch": gpu_report, "cuda_visible_devices": args.gpus,
                    "adapter_commit": command("git", "rev-parse", "HEAD", cwd=evaluator),
                    "adapter_status": command("git", "status", "--short", cwd=evaluator),
                    "adapter_hashes": {name: sha(evaluator / name) for name in adapter_files}}
        write_json(output / "manifest.json", manifest)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = args.gpus
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        state.update(status="selecting", selection_log=str(output / "frame_selection.log"))
        write_json(status_path, state)
        print(f"[{now()}] B0: regenerating 2700 questions on physical GPUs {args.gpus}", flush=True)
        with (output / "frame_selection.log").open("w") as log:
            subprocess.run(selection_command, cwd=ROOT, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        state["status"] = "comparing"
        write_json(status_path, state)
        if frozen_source_hashes() != sources or sha(INPUT) != INPUT_SHA or sha(REFERENCE) != REFERENCE_SHA:
            raise RuntimeError("Source or frozen artifacts changed during selection")
        report = compare(REFERENCE, selected)
        write_json(output / "comparison.json", report)
        if not report["passed"]:
            raise RuntimeError(f"B0 mismatch: {report['changed_questions']} questions; inspect comparison.json")
        state.update(status="passed", completed_at_utc=now(),
                     elapsed_seconds=time.monotonic() - started,
                     identical_questions=report["identical_questions"])
        write_json(status_path, state)
        print(f"[{now()}] B0 PASSED: all 2700 questions match; E1 may proceed after review.", flush=True)
        return 0
    except BaseException as error:
        state.update(status="failed", completed_at_utc=now(), error=str(error),
                     elapsed_seconds=time.monotonic() - started)
        write_json(status_path, state)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
