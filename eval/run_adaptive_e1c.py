#!/usr/bin/env python3
"""Run the intended granularity-conditioned density experiment.

E1c keeps the B0 sparse browsing stream and the existing graph/scoring
implementation.  For each long-video question it first finds up to four
coarse regions from query scores on the sparse stream, then samples those
same regions at four densities: 0.1, 0.55, 1.0 FPS and rho(g).  Short and
medium videos are copied from B0 so the experiment isolates long-video
candidate density.
"""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from eval import run_adaptive_e1 as base
except ImportError:
    import run_adaptive_e1 as base

WORLD_SIZE = 4
OUTPUT_VARIANTS = {
    "low": 0.10,
    "mid": 0.55,
    "high": 1.00,
}
ADAPTIVE_NAME = "adaptive"
LONG_VIDEO_THRESHOLD = base.LONG_VIDEO_THRESHOLD
LONG_VIDEO_STRIDE = base.LONG_VIDEO_STRIDE
ANCHOR_COUNT = 4
ANCHOR_MIN_SEPARATION_SEC = 30.0
ANCHOR_RADIUS_SEC = 15.0


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def group_rows(rows: list[dict]) -> list[list[dict]]:
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for row in rows:
        video_id = str(row.get("videoID") or Path(row["video_name"]).stem)
        groups.setdefault(video_id, []).append(row)
    return list(groups.values())


def _query_frame_scores(graph: dict, query: np.ndarray, event_scores: np.ndarray) -> np.ndarray:
    """Apply the existing frame score to the sparse graph candidates."""
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    frame_query = np.clip((np.asarray(graph["frame_features"]) @ q + 1.0) / 2.0, 0.0, 1.0)
    event_for_position = np.empty(len(frame_query), dtype=np.int64)
    for event_id, node in enumerate(graph["nodes"]):
        event_for_position[np.asarray(node["frame_positions"], dtype=np.int64)] = event_id
    return 0.65 * frame_query + 0.35 * np.asarray(event_scores)[event_for_position]


def coarse_query_windows(graph: dict, query: np.ndarray, event_scores: np.ndarray,
                         duration: float, radius_sec: float = ANCHOR_RADIUS_SEC,
                         max_windows: int = ANCHOR_COUNT) -> list[tuple[float, float]]:
    """Find query regions from sparse candidates, independent of B0 final frames."""
    scores = _query_frame_scores(graph, query, event_scores)
    times = np.asarray(graph["frame_times_sec"], dtype=np.float64)
    order = np.argsort(scores)[::-1]
    anchors: list[float] = []
    for position in order.tolist():
        time_sec = float(times[int(position)])
        if all(abs(time_sec - previous) >= ANCHOR_MIN_SEPARATION_SEC for previous in anchors):
            anchors.append(time_sec)
        if len(anchors) >= max_windows:
            break
    if not anchors and len(times):
        anchors = [float(times[int(np.argmax(scores))])]
    windows = []
    for anchor in sorted(anchors):
        start = max(0.0, anchor - radius_sec)
        end = min(float(duration), anchor + radius_sec)
        if end > start:
            windows.append((start, end))
    return windows


def _worker(rank: int, shard_path: str, output_dir: str, video_root: str,
            subtitle_root: str, status_path: str) -> None:
    import gc
    import random
    import torch

    from encoder import CLIPDoubleTower
    from frame_select_v2 import _deterministic_query_feature, _encode_frames, _load_video_at_stride
    from multimodal_memory import build_event_graph, retrieve_frames
    from subtitle_utils import parse_srt

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.set_grad_enabled(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    clip_model = CLIPDoubleTower(model_name="openai/clip-vit-large-patch14-336")
    clip_model.clip.to(device).eval()
    clip_model.device = device

    rows = json.loads(Path(shard_path).read_text(encoding="utf-8"))
    outputs = {name: [] for name in [*OUTPUT_VARIANTS, ADAPTIVE_NAME]}
    video_cache = {}
    dense_cache = {}
    for row in rows:
        video_id = str(row.get("videoID") or Path(row["video_name"]).stem)
        if row.get("video_duration_type") != "long":
            for name in outputs:
                outputs[name].append(dict(row))
            continue

        if video_id not in video_cache:
            video_cache.clear()
            dense_cache.clear()
            video_path = Path(video_root) / row["video_name"]
            duration = float(row["duration"])
            frames, source_ids, times = _load_video_at_stride(video_path, LONG_VIDEO_STRIDE)
            image_features = _encode_frames(frames, clip_model)
            subtitle_path = Path(subtitle_root) / f"{video_id}.srt"
            cues = parse_srt(subtitle_path, duration) if subtitle_path.is_file() else []
            graph = build_event_graph(
                image_features, source_ids, times, cues, clip_model,
                duration_sec=duration, penalty=5.0, min_event_samples=5,
                boundary_stride=1,
            )
            video_cache[video_id] = (video_path, graph, duration)
            del frames

        video_path, graph, duration = video_cache[video_id]
        q_feature, _ = clip_model.get_pooled_features(row["question"], None)
        keyword_features = []
        for keyword in row.get("entity_keywords", []):
            keyword_feature, _ = clip_model.get_pooled_features(keyword, None)
            keyword_features.append(keyword_feature)
        seed = base.question_seed(str(row["question_id"]))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        query = _deterministic_query_feature(q_feature, keyword_features).detach().float().cpu().numpy()
        retrieval = retrieve_frames(graph, query, frame_budget=32)
        windows = coarse_query_windows(graph, query, np.asarray(retrieval["event_scores"]), duration)

        for name, density in OUTPUT_VARIANTS.items():
            outputs[name].append(base._select_row(
                row, graph, query, retrieval, clip_model, video_path,
                density, f"fixed_{density:.2f}", dense_cache, LONG_VIDEO_STRIDE,
                local_windows=windows,
            ))
        adaptive_density = base.density_for_granularity(float(row.get("granularity", 0.5)))
        outputs[ADAPTIVE_NAME].append(base._select_row(
            row, graph, query, retrieval, clip_model, video_path,
            adaptive_density, "adaptive", dense_cache, LONG_VIDEO_STRIDE,
            local_windows=windows,
        ))

    for name, rows_out in outputs.items():
        rows_out.sort(key=lambda item: str(item["question_id"]))
        write_json(Path(output_dir) / f"{name}.part{rank}.json", rows_out)
    del clip_model, video_cache, dense_cache
    gc.collect()
    torch.cuda.empty_cache()


def _merge(output_dir: Path, name: str) -> list[dict]:
    rows = []
    for rank in range(WORLD_SIZE):
        part = output_dir / f"{name}.part{rank}.json"
        rows.extend(json.loads(part.read_text(encoding="utf-8")))
        part.unlink()
    rows.sort(key=lambda item: str(item["question_id"]))
    return rows


def _validate(rows: list[dict], expected_ids: set[str]) -> None:
    observed = {str(row["question_id"]) for row in rows}
    if len(rows) != 2700 or observed != expected_ids:
        raise ValueError(f"Expected exactly 2700 questions, got {len(rows)}")
    for row in rows:
        frames = row.get("frame_idx")
        if not isinstance(frames, list) or not frames or len(frames) > 32:
            raise ValueError(f"Invalid frame_idx for {row.get('question_id')}")
        if len(set(frames)) != len(frames):
            raise ValueError(f"Duplicate frame_idx for {row.get('question_id')}")


def main() -> int:
    import argparse
    import subprocess

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gpus", default="0,1,2,3")
    args = parser.parse_args()
    output_dir = (ROOT / args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    if args.gpus != "0,1,2,3":
        raise ValueError("E1c uses GPUs 0,1,2,3")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    os.environ["PYTHONUNBUFFERED"] = "1"
    import torch.multiprocessing as mp
    output_dir.mkdir(parents=True)
    status_path = output_dir / "status.json"
    state = {"stage": "E1c", "status": "preflight", "runner_pid": os.getpid(),
             "started_at_utc": now(), "selection_log": str(output_dir / "selection.log")}
    write_json(status_path, state)
    try:
        baseline = json.loads(base.BASELINE_ANNOTATION.read_text(encoding="utf-8"))
        parsed = json.loads(base.PARSED_ANNOTATION.read_text(encoding="utf-8"))
        expected_ids = {str(row["question_id"]) for row in baseline}
        if len(baseline) != 2700 or len(parsed) != 2700:
            raise ValueError("B0 and parsed annotations must contain 2700 rows")
        if expected_ids != {str(row["question_id"]) for row in parsed}:
            raise ValueError("Parsed and B0 question IDs differ")
        acceptance = json.loads((ROOT / "results/adaptive_granularity_v1/B0/acceptance.json").read_text())
        if not acceptance.get("passed"):
            raise ValueError("B0 acceptance gate has not passed")
        gpu_text = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        )
        for line in gpu_text.splitlines():
            fields = [x.strip() for x in line.split(",")]
            if int(fields[0]) in range(4) and (int(fields[1]) > 512 or int(fields[2]) > 10):
                raise RuntimeError(f"GPU {fields[0]} is busy")

        groups = group_rows(baseline)
        shards = [[] for _ in range(WORLD_SIZE)]
        for index, group in enumerate(groups):
            shards[index % WORLD_SIZE].extend(group)
        shard_paths = []
        for rank, shard in enumerate(shards):
            path = output_dir / f"input.shard{rank}.json"
            write_json(path, shard)
            shard_paths.append(str(path))
        config = {
            "stage": "E1c",
            "hypothesis": "low_g_long_temporal_sparse_high_g_instant_dense",
            "formula": "rho(g)=0.1+0.9*g",
            "fixed_densities_fps": OUTPUT_VARIANTS,
            "global_browse_stride_sec": base.BROWSE_STRIDE_SEC,
            "coarse_window_count": ANCHOR_COUNT,
            "coarse_window_radius_sec": ANCHOR_RADIUS_SEC,
            "coarse_anchor_min_separation_sec": ANCHOR_MIN_SEPARATION_SEC,
            "coarse_windows_source": "sparse_query_frame_scores; independent of B0 final frame_idx",
            "short_medium_policy": "copy B0 exactly",
            "long_video_policy": "global sparse stream plus density-conditioned local windows",
            "scoring_policy": "reuse B0 graph and retrieval scoring",
            "frame_budget": 32,
            "answer_or_task_label_used_for_sampling": False,
            "seed": base.BASE_SEED,
        }
        write_json(output_dir / "config.json", config)
        write_json(output_dir / "manifest.json", {
            "stage": "E1c", "project_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "cuda_visible_devices": args.gpus, "input_shards": shard_paths,
            "b0_annotation": str(base.BASELINE_ANNOTATION),
            "parsed_annotation": str(base.PARSED_ANNOTATION),
            "config": str(output_dir / "config.json"),
        })
        state["status"] = "selecting"
        write_json(status_path, state)
        with (output_dir / "selection.log").open("w", encoding="utf-8") as log:
            log.write(json.dumps({"stage": "E1c", "status": "selecting", "started_at_utc": state["started_at_utc"]}) + "\n")
        mp.spawn(_worker, args=(shard_paths, str(output_dir), str(base.VIDEO_ROOT),
                                str(base.SUBTITLE_ROOT), str(status_path)), nprocs=WORLD_SIZE)
        for name in [*OUTPUT_VARIANTS, ADAPTIVE_NAME]:
            rows = _merge(output_dir, name)
            _validate(rows, expected_ids)
            write_json(output_dir / name / "val_qa_selected.json", rows)
        for shard in shard_paths:
            Path(shard).unlink(missing_ok=True)
        write_json(status_path, {**state, "status": "selection_passed", "completed_at_utc": now(),
                                 "question_count": 2700})
        return 0
    except BaseException as error:
        write_json(status_path, {**state, "status": "failed", "completed_at_utc": now(), "error": str(error)})
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
