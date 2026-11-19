#!/usr/bin/env python3
"""Run the E1 candidate-density experiment with a fixed-density control.

E1 deliberately reuses the B0 event graph and its scoring function.  It only
changes the temporal candidate pool used before the existing 32-frame
selection.  Short videos are copied from B0; medium and long videos retain a
30-second browsing stream and add candidates inside the top coarse event
windows at either rho(g) or one fixed density.

The script writes two annotation files in one attempt directory:
``adaptive/val_qa_selected.json`` and ``fixed/val_qa_selected.json``.  The
answer field is never read by the selector.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
# ``torch.multiprocessing.spawn`` re-imports this file in each child.  Since
# the entry point lives under ``eval/``, the project root is not otherwise on
# ``sys.path`` when launched as a script; keep root-level experiment modules
# importable in both the parent and spawned workers.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WORLD_SIZE = 4
BASELINE_ANNOTATION = ROOT / "results/adaptive_granularity_v1/B0/val_qa_selected.json"
PARSED_ANNOTATION = ROOT / "VideoMME/val_qa_gpt4o_2024_11_20.json"
VIDEO_ROOT = ROOT / "VideoMME/videos"
SUBTITLE_ROOT = ROOT / "VideoMME/subtitle/subtitle"
FROZEN_COMMIT = "1e8318c"
RHO_MIN = 0.1
RHO_MAX = 1.0
REGION_COUNT = 4
BROWSE_STRIDE_SEC = 30.0
LONG_VIDEO_THRESHOLD = 1200.0
LONG_VIDEO_STRIDE = 30
BASE_SEED = 1234
SPLIT_SEED = 20261118
DEV_FRACTION = 0.70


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


def file_hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}


def group_rows(rows: list[dict]) -> list[list[dict]]:
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for row in rows:
        video_id = str(row.get("videoID") or Path(row["video_name"]).stem)
        groups.setdefault(video_id, []).append(row)
    return list(groups.values())


def question_seed(question_id: str) -> int:
    digest = hashlib.sha256(str(question_id).encode("utf-8")).digest()
    return (BASE_SEED + int.from_bytes(digest[:4], "big")) % (2**31 - 1)


def density_for_granularity(granularity: float) -> float:
    value = min(1.0, max(0.0, float(granularity)))
    return RHO_MIN + (RHO_MAX - RHO_MIN) * value


def split_videos(video_ids: list[str]) -> dict:
    ordered = sorted(set(video_ids))
    dev, holdout = [], []
    for video_id in ordered:
        digest = hashlib.sha256(f"{SPLIT_SEED}:{video_id}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") / float(2**64)
        (dev if bucket < DEV_FRACTION else holdout).append(video_id)
    return {
        "split_seed": SPLIT_SEED,
        "dev_fraction": DEV_FRACTION,
        "unit": "videoID; all three questions stay together",
        "dev_video_ids": dev,
        "holdout_video_ids": holdout,
        "video_count": len(ordered),
        "dev_count": len(dev),
        "holdout_count": len(holdout),
        "dev_sha256": hashlib.sha256("\n".join(dev).encode("utf-8")).hexdigest(),
        "holdout_sha256": hashlib.sha256("\n".join(holdout).encode("utf-8")).hexdigest(),
    }


def _gpu_report() -> str:
    return command(
        "nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    )


def _parse_gpu_report(report: str) -> dict[int, list[str]]:
    result = {}
    for line in report.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 4:
            result[int(parts[0])] = parts
    return result


def _set_status(path: Path, **updates) -> None:
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    state.update(updates)
    write_json(path, state)


def _load_video_at_times(video_path: Path, times_sec: list[float]):
    """Decode unique nearest source frames for requested seconds."""
    from decord import VideoReader, cpu
    from PIL import Image

    reader = VideoReader(str(video_path), ctx=cpu(0))
    fps = float(reader.get_avg_fps())
    if fps <= 0 or len(reader) <= 0:
        raise ValueError(f"Invalid video stream: {video_path}")
    frame_ids = sorted({min(len(reader) - 1, max(0, int(round(float(t) * fps)))) for t in times_sec})
    if not frame_ids:
        frame_ids = [0]
    try:
        pixels = reader.get_batch(frame_ids).asnumpy()
    except Exception:
        reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        pixels = reader.get_batch(frame_ids).asnumpy()
    frames = [Image.fromarray(frame) for frame in pixels]
    return frames, frame_ids, [frame_id / fps for frame_id in frame_ids], fps


def _sample_positions(times: np.ndarray, start: float, end: float, density: float) -> list[int]:
    if end <= start or len(times) == 0:
        return []
    step = 1.0 / max(float(density), 1e-9)
    targets = np.arange(float(start), float(end) + 1e-9, step, dtype=np.float64).tolist()
    if not targets:
        targets = [float(start)]
    positions = []
    for target in targets:
        pos = int(np.searchsorted(times, target, side="left"))
        if pos >= len(times):
            pos = len(times) - 1
        if pos > 0 and abs(times[pos - 1] - target) <= abs(times[pos] - target):
            pos -= 1
        if float(times[pos]) < start - 1e-6 or float(times[pos]) > end + 1e-6:
            continue
        if not positions or positions[-1] != pos:
            positions.append(pos)
    return positions


def _browse_positions(times: np.ndarray, stride: float = BROWSE_STRIDE_SEC) -> list[int]:
    if len(times) == 0:
        return []
    positions = []
    next_target = float(times[0])
    for pos, value in enumerate(times):
        if float(value) + 1e-9 >= next_target:
            positions.append(pos)
            next_target = float(value) + stride
    if positions[-1] != len(times) - 1:
        positions.append(len(times) - 1)
    return positions


def _top_event_ids(graph: dict, event_scores: np.ndarray) -> list[int]:
    return sorted(
        range(len(graph["nodes"])),
        key=lambda event_id: (-float(event_scores[event_id]), graph["nodes"][event_id]["start_sec"]),
    )[:REGION_COUNT]


def _event_for_time(graph: dict, time_sec: float) -> int:
    for event_id, node in enumerate(graph["nodes"]):
        if node["start_sec"] - 1e-6 <= time_sec <= node["end_sec"] + 1e-6:
            return event_id
    return min(
        range(len(graph["nodes"])),
        key=lambda event_id: min(
            abs(time_sec - graph["nodes"][event_id]["start_sec"]),
            abs(time_sec - graph["nodes"][event_id]["end_sec"]),
        ),
    )


def _dense_event_features(video_path: Path, node: dict, clip_model, cache: dict, event_id: int):
    if event_id in cache:
        return cache[event_id]
    start = float(node["start_sec"])
    end = max(start, float(node["end_sec"]))
    times = np.arange(start, end + 1e-9, 1.0, dtype=np.float64).tolist()
    if not times:
        times = [start]
    frames, frame_ids, actual_times, _ = _load_video_at_times(video_path, times)
    from frame_select_v2 import _encode_frames

    features = _encode_frames(frames, clip_model)
    cache[event_id] = (np.asarray(frame_ids, dtype=np.int64), np.asarray(actual_times, dtype=np.float64), features)
    del frames
    return cache[event_id]


def _dense_window_features(video_path: Path, start: float, end: float, density: float,
                           clip_model, cache: dict):
    """Encode only a bounded local window at the requested candidate density."""
    key = (round(float(start), 3), round(float(end), 3), round(float(density), 6))
    if key in cache:
        return cache[key]
    step = 1.0 / max(float(density), 1e-9)
    times = np.arange(float(start), float(end) + 1e-9, step, dtype=np.float64).tolist()
    if not times:
        times = [float(start)]
    frames, frame_ids, actual_times, _ = _load_video_at_times(video_path, times)
    from frame_select_v2 import _encode_frames

    features = _encode_frames(frames, clip_model)
    value = (
        np.asarray(frame_ids, dtype=np.int64),
        np.asarray(actual_times, dtype=np.float64),
        features,
    )
    cache[key] = value
    del frames
    return value


def _baseline_anchor_windows(row: dict, graph: dict, duration: float,
                             radius_sec: float = 15.0, max_windows: int = 4):
    """Create bounded windows around temporally spread B0-selected frames."""
    graph_times = {
        int(source_id): float(time_sec)
        for source_id, time_sec in zip(graph["frame_ids"], graph["frame_times_sec"])
    }
    anchors = sorted({graph_times[int(source_id)] for source_id in row.get("frame_idx", [])
                      if int(source_id) in graph_times})
    if not anchors:
        return []
    if len(anchors) > max_windows:
        indices = np.linspace(0, len(anchors) - 1, max_windows, dtype=int)
        anchors = [anchors[int(index)] for index in indices]
    windows = []
    for anchor in anchors:
        start = max(0.0, float(anchor) - radius_sec)
        end = min(float(duration), float(anchor) + radius_sec)
        if end > start:
            windows.append((start, end))
    return windows


def _candidate_pool(video_path: Path, graph: dict, query: np.ndarray, event_scores: np.ndarray,
                    clip_model, density: float, dense_cache: dict, base_stride: int,
                    local_windows: list[tuple[float, float]] | None = None):
    """Build density-only candidates while retaining a sparse browsing stream."""
    top_events = _top_event_ids(graph, event_scores)
    candidate = {}
    local_counts = {}
    local_duration = 0.0
    frame_times = np.asarray(graph["frame_times_sec"], dtype=np.float64)
    frame_ids = np.asarray(graph["frame_ids"], dtype=np.int64)
    frame_features = np.asarray(graph["frame_features"], dtype=np.float32)

    for position in _browse_positions(frame_times):
        event_id = _event_for_time(graph, float(frame_times[position]))
        key = int(frame_ids[position])
        candidate[key] = (frame_features[position], float(frame_times[position]), event_id, "browse")

    if local_windows is not None:
        # E1b: keep the sparse global stream, but expand only bounded windows
        # around B0-selected anchors.  This avoids treating a one-node graph
        # spanning an entire long video as a single local retrieval region.
        for start, end in local_windows:
            ids_all, times_all, features_all = _dense_window_features(
                video_path, start, end, density, clip_model, dense_cache
            )
            for source_id, time_sec, feature in zip(
                ids_all.tolist(), times_all.tolist(), features_all
            ):
                event_id = _event_for_time(graph, float(time_sec))
                candidate[int(source_id)] = (
                    np.asarray(feature, dtype=np.float32), float(time_sec), event_id, "local"
                )
            local_counts[f"{start:.3f}-{end:.3f}"] = int(len(ids_all))
        local_duration = sum(max(0.0, end - start) for start, end in local_windows)
    for event_id in [] if local_windows is not None else top_events:
        node = graph["nodes"][event_id]
        start, end = float(node["start_sec"]), float(node["end_sec"])
        local_duration += max(0.0, end - start)
        if base_stride <= 1:
            positions = _sample_positions(frame_times, start, end, density)
            ids = frame_ids[positions]
            times = frame_times[positions]
            features = frame_features[positions]
        else:
            ids_all, times_all, features_all = _dense_event_features(video_path, node, clip_model, dense_cache, event_id)
            positions = _sample_positions(times_all, start, end, density)
            ids, times, features = ids_all[positions], times_all[positions], features_all[positions]
        local_counts[str(event_id)] = int(len(ids))
        for source_id, time_sec, feature in zip(ids.tolist(), times.tolist(), features):
            candidate[int(source_id)] = (np.asarray(feature, dtype=np.float32), float(time_sec), event_id, "local")

    if not candidate:
        # This is only a safety path for malformed/empty graphs; it does not
        # use answer data and is recorded in every affected row.
        for position in range(min(len(frame_ids), 32)):
            event_id = _event_for_time(graph, float(frame_times[position]))
            candidate[int(frame_ids[position])] = (frame_features[position], float(frame_times[position]), event_id, "fallback")

    ids = np.asarray(sorted(candidate), dtype=np.int64)
    features = np.stack([candidate[int(source_id)][0] for source_id in ids])
    times = np.asarray([candidate[int(source_id)][1] for source_id in ids], dtype=np.float64)
    events = np.asarray([candidate[int(source_id)][2] for source_id in ids], dtype=np.int64)
    sources = [candidate[int(source_id)][3] for source_id in ids]
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    frame_query = np.clip((features @ q + 1.0) / 2.0, 0.0, 1.0)
    event_score = np.asarray([event_scores[event_id] for event_id in events], dtype=np.float64)
    frame_score = 0.65 * frame_query + 0.35 * event_score
    return {
        "ids": ids,
        "times": times,
        "events": events,
        "sources": sources,
        "scores": frame_score,
        "top_events": top_events,
        "local_counts": local_counts,
        "local_duration": local_duration,
        "local_windows": list(local_windows or []),
    }


def _select_from_pool(pool: dict, frame_budget: int = 32) -> list[int]:
    selected: list[int] = []
    selected_set = set()
    for event_id in pool["top_events"]:
        positions = np.flatnonzero(pool["events"] == event_id)
        if len(positions) == 0:
            continue
        position = int(max(positions.tolist(), key=lambda item: (float(pool["scores"][item]), -int(item))))
        if position not in selected_set:
            selected.append(position)
            selected_set.add(position)
    ranked = np.argsort(pool["scores"])[::-1]
    for position in ranked.tolist():
        position = int(position)
        if position not in selected_set:
            selected.append(position)
            selected_set.add(position)
        if len(selected) >= min(frame_budget, len(pool["ids"])):
            break
    selected = sorted(selected[:frame_budget], key=lambda position: float(pool["times"][position]))
    return [int(pool["ids"][position]) for position in selected]


def _select_row(row: dict, graph: dict, query: np.ndarray, retrieval: dict, clip_model,
                video_path: Path, density: float, mode: str, dense_cache: dict, base_stride: int,
                local_windows: list[tuple[float, float]] | None = None) -> dict:
    result = dict(row)
    pool = _candidate_pool(video_path, graph, query, np.asarray(retrieval["event_scores"]), clip_model,
                           density, dense_cache, base_stride, local_windows=local_windows)
    selected_ids = _select_from_pool(pool)
    baseline_ids = [int(value) for value in row.get("frame_idx", [])]
    selected_times = []
    id_to_time = {int(source_id): float(time_sec) for source_id, time_sec in zip(pool["ids"], pool["times"])}
    for source_id in selected_ids:
        selected_times.append(id_to_time.get(source_id))
    local_duration = max(pool["local_duration"], 1e-9)
    local_count = sum(pool["local_counts"].values())
    fallback = []
    if len(selected_ids) < min(32, len(pool["ids"])):
        fallback.append("candidate_pool_underfilled")
    if any(source == "fallback" for source in pool["sources"]):
        fallback.append("empty_graph_safety_path")
    result["frame_idx"] = selected_ids
    summary = dict(row.get("memory_graph_summary") or {})
    summary.update({
        "e1_mode": mode,
        "e1_candidate_density_fps": float(density),
        "e1_candidate_count": int(len(pool["ids"])),
        "e1_encoded_frame_count": int(len(pool["ids"])),
        "e1_region_count": int(len(pool["top_events"])),
    })
    result["memory_graph_summary"] = summary
    result["e1_diagnostics"] = {
        "candidate_fps": float(local_count / local_duration),
        "coarse_windows": [
            {
                "start_sec": float(start),
                "end_sec": float(end),
            }
            for start, end in pool["local_windows"]
        ] or [
            {
                "event_id": int(event_id),
                "start_sec": float(graph["nodes"][event_id]["start_sec"]),
                "end_sec": float(graph["nodes"][event_id]["end_sec"]),
            }
            for event_id in pool["top_events"]
        ],
        "retrieved_event_ids": [int(event_id) for event_id in pool["top_events"]],
        "coverage_budget": None,
        "detail_budget": None,
        "event_frame_counts": pool["local_counts"],
        "candidate_count": int(len(pool["ids"])),
        "encoded_frame_count": int(len(pool["ids"])),
        "selected_source_frame_ids": selected_ids,
        "selected_timestamps": selected_times,
        "graph_expansion_events": [],
        "replaced_baseline_frames": sorted(set(baseline_ids) - set(selected_ids)),
        "fallback_reason": fallback,
        "density_mode": mode,
        "density_fps": float(density),
        "browse_stride_sec": BROWSE_STRIDE_SEC,
    }
    return result


def _worker(rank: int, shard_paths: list[str], output_dir: str, video_root: str, subtitle_root: str,
            fixed_density: float, status_path: str, long_only: bool,
            anchor_radius_sec: float) -> None:
    import gc
    import random
    import torch

    from encoder import CLIPDoubleTower
    from frame_select_v2 import (
        _deterministic_query_feature,
        _encode_frames,
        _load_video_at_stride,
    )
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

    rows = json.loads(Path(shard_paths[rank]).read_text(encoding="utf-8"))
    adaptive_path = Path(output_dir) / f"adaptive.part{rank}.json"
    fixed_path = Path(output_dir) / f"fixed.part{rank}.json"
    adaptive_rows, fixed_rows = [], []
    video_cache = {}
    dense_cache = {}
    for row in rows:
        video_id = str(row.get("videoID") or Path(row["video_name"]).stem)
        if long_only and row.get("video_duration_type") != "long":
            # E1b is deliberately long-video-only.  Do not even add
            # diagnostics here: the short/medium JSON must be byte-equivalent
            # in content to B0 so their scores are a true control.
            adaptive_rows.append(dict(row))
            fixed_rows.append(dict(row))
            continue
        if video_id not in video_cache:
            # Rows are grouped by video.  Keep only the active graph and its
            # local dense cache so a worker does not retain all 300 videos.
            video_cache.clear()
            dense_cache.clear()
            video_path = Path(video_root) / row["video_name"]
            duration = float(row["duration"])
            base_stride = LONG_VIDEO_STRIDE if duration >= LONG_VIDEO_THRESHOLD else 1
            frames, source_ids, times = _load_video_at_stride(video_path, base_stride)
            image_features = _encode_frames(frames, clip_model)
            subtitle_path = Path(subtitle_root) / f"{video_id}.srt"
            cues = parse_srt(subtitle_path, duration) if subtitle_path.is_file() else []
            graph = build_event_graph(
                image_features, source_ids, times, cues, clip_model, duration_sec=duration,
                penalty=5.0, min_event_samples=5,
                boundary_stride=max(1, 5 // base_stride),
            )
            video_cache[video_id] = (video_path, graph, base_stride)
            del frames
        video_path, graph, base_stride = video_cache[video_id]
        q_feature, _ = clip_model.get_pooled_features(row["question"], None)
        keyword_features = []
        for keyword in row.get("entity_keywords", []):
            keyword_feature, _ = clip_model.get_pooled_features(keyword, None)
            keyword_features.append(keyword_feature)
        seed = question_seed(str(row["question_id"]))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        query = _deterministic_query_feature(q_feature, keyword_features).detach().float().cpu().numpy()
        retrieval = retrieve_frames(graph, query, frame_budget=32)
        local_windows = (
            _baseline_anchor_windows(row, graph, float(row["duration"]), anchor_radius_sec, 4)
            if long_only else None
        )
        adaptive_density = density_for_granularity(float(row.get("granularity", 0.5)))
        adaptive = _select_row(row, graph, query, retrieval, clip_model, video_path,
                               adaptive_density, "adaptive", dense_cache, base_stride,
                               local_windows=local_windows)
        fixed = _select_row(row, graph, query, retrieval, clip_model, video_path,
                            fixed_density, "fixed_control", dense_cache, base_stride,
                            local_windows=local_windows)
        adaptive_rows.append(adaptive)
        fixed_rows.append(fixed)
    adaptive_rows.sort(key=lambda item: str(item["question_id"]))
    fixed_rows.sort(key=lambda item: str(item["question_id"]))
    write_json(adaptive_path, adaptive_rows)
    write_json(fixed_path, fixed_rows)
    del clip_model, video_cache, dense_cache
    gc.collect()
    torch.cuda.empty_cache()


def _merge_parts(output_dir: Path, prefix: str) -> list[dict]:
    rows = []
    for rank in range(WORLD_SIZE):
        path = output_dir / f"{prefix}.part{rank}.json"
        rows.extend(json.loads(path.read_text(encoding="utf-8")))
        path.unlink()
    rows.sort(key=lambda item: str(item["question_id"]))
    return rows


def _validate_rows(rows: list[dict], expected_ids: set[str]) -> None:
    observed = {str(row.get("question_id")) for row in rows}
    if observed != expected_ids or len(rows) != 2700:
        raise ValueError(f"Expected the exact 2700 question IDs, got {len(rows)}")
    for row in rows:
        frame_ids = row.get("frame_idx")
        if not isinstance(frame_ids, list) or not frame_ids or len(frame_ids) > 32:
            raise ValueError(f"Invalid frame_idx for {row.get('question_id')}")
        if len(set(frame_ids)) != len(frame_ids) or any(int(value) < 0 for value in frame_ids):
            raise ValueError(f"Non-unique or negative frame_idx for {row.get('question_id')}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--fixed-density", type=float, default=0.55)
    parser.add_argument("--long-only", action="store_true",
                        help="Reuse B0 exactly for short/medium and alter only long videos")
    parser.add_argument("--anchor-radius-sec", type=float, default=15.0)
    args = parser.parse_args()
    output_dir = (ROOT / args.output_dir).resolve()
    if ROOT not in output_dir.parents:
        raise ValueError("E1 output must be inside the project")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing attempt: {output_dir}")
    devices = [int(value) for value in args.gpus.split(",") if value.strip()]
    if devices != [0, 1, 2, 3] or len(set(devices)) != WORLD_SIZE:
        raise ValueError("E1 must use the authorized four GPUs in order 0,1,2,3")
    if not RHO_MIN <= args.fixed_density <= RHO_MAX:
        raise ValueError("fixed density must be within the E1 density range")

    # Set visibility before importing any CUDA/torch-dependent project module.
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    os.environ["PYTHONUNBUFFERED"] = "1"
    output_dir.mkdir(parents=True)
    status_path = output_dir / "status.json"
    state = {
        "stage": "E1b" if args.long_only else "E1", "status": "preflight", "runner_pid": os.getpid(),
        "started_at_utc": now(), "selection_log": str(output_dir / "selection.log"),
    }
    write_json(status_path, state)
    try:
        b0_rows = json.loads(BASELINE_ANNOTATION.read_text(encoding="utf-8"))
        parsed_rows = json.loads(PARSED_ANNOTATION.read_text(encoding="utf-8"))
        if len(b0_rows) != 2700 or len(parsed_rows) != 2700:
            raise ValueError("B0 and parsed annotations must each contain 2700 rows")
        expected_ids = {str(row["question_id"]) for row in b0_rows}
        if expected_ids != {str(row["question_id"]) for row in parsed_rows}:
            raise ValueError("B0 and parsed annotations have different question IDs")
        if not (ROOT / "results/adaptive_granularity_v1/B0/acceptance.json").is_file():
            raise ValueError("B0 acceptance evidence is missing")
        acceptance = json.loads((ROOT / "results/adaptive_granularity_v1/B0/acceptance.json").read_text())
        comparison = json.loads((ROOT / "results/adaptive_granularity_v1/B0/comparison.json").read_text())
        if not acceptance.get("passed") or not comparison.get("passed") or comparison.get("identical_questions") != 2700:
            raise ValueError("B0 end-to-end and selection gates must pass before E1")
        report = _gpu_report()
        gpu_rows = _parse_gpu_report(report)
        for device in devices:
            if device not in gpu_rows or int(gpu_rows[device][2]) > 512 or int(gpu_rows[device][3]) > 10:
                raise RuntimeError(f"GPU {device} is busy; selection must remain pending")

        split = split_videos([str(row["videoID"]) for row in b0_rows])
        groups = group_rows(b0_rows)
        shards = [[] for _ in range(WORLD_SIZE)]
        for index, group in enumerate(groups):
            shards[index % WORLD_SIZE].extend(group)
        shard_paths = []
        for rank, shard in enumerate(shards):
            path = output_dir / f"input.shard{rank}.json"
            write_json(path, shard)
            shard_paths.append(str(path))

        config = {
            "stage": "E1b" if args.long_only else "E1", "variable": "long_only_candidate_density" if args.long_only else "candidate_density_only",
            "rho_formula": "rho(g)=0.1+(1.0-0.1)*clip(g,0,1)",
            "rho_min_fps": RHO_MIN, "rho_max_fps": RHO_MAX,
            "fixed_control_density_fps": float(args.fixed_density),
            "region_count": REGION_COUNT, "browse_stride_sec": BROWSE_STRIDE_SEC,
            "frame_budget": 32, "short_video_policy": "reuse B0 exactly",
            "medium_video_policy": "reuse B0 exactly" if args.long_only else "density experiment",
            "long_only": bool(args.long_only),
            "anchor_radius_sec": float(args.anchor_radius_sec),
            "max_local_windows": 4,
            "graph_policy": "reuse B0 event graph, scoring, query fusion and subtitle retrieval",
            "budget_policy": "unchanged; coverage/detail are not active in E1",
            "long_video_threshold_sec": LONG_VIDEO_THRESHOLD,
            "long_video_graph_stride_sec": LONG_VIDEO_STRIDE,
            "seed": BASE_SEED, "split": split,
            "answer_or_task_label_used_for_sampling": False,
        }
        write_json(output_dir / "config.json", config)
        source_files = [ROOT / name for name in (
            "eval/run_adaptive_e1.py", "frame_select_v2.py", "multimodal_memory.py",
            "event_boundary.py", "subtitle_utils.py", "dataset.py", "encoder.py",
        )]
        evaluator = Path("/mnt/d/hpq/lmms-eval")
        adapter_files = [
            evaluator / "lmms_eval/models/simple/qwen3_vl.py",
            evaluator / "lmms_eval/tasks/videomme/utils.py",
            evaluator / "lmms_eval/tasks/videomme/videomme_remem.yaml",
        ]
        manifest = {
            "stage": "E1", "attempt": output_dir.name,
            "project_commit": command("git", "rev-parse", "HEAD"),
            "project_branch": command("git", "branch", "--show-current"),
            "frozen_commit": FROZEN_COMMIT,
            "project_status": command("git", "status", "--short"),
            "source_hashes": file_hashes(source_files),
            "adapter_commit": command("git", "rev-parse", "HEAD", cwd=evaluator),
            "adapter_hashes": {str(path.relative_to(evaluator)): sha(path) for path in adapter_files},
            "b0_annotation": str(BASELINE_ANNOTATION),
            "b0_annotation_sha256": sha(BASELINE_ANNOTATION),
            "parsed_annotation": str(PARSED_ANNOTATION),
            "parsed_annotation_sha256": sha(PARSED_ANNOTATION),
            "comparison": str(ROOT / "results/adaptive_granularity_v1/B0/comparison.json"),
            "acceptance": str(ROOT / "results/adaptive_granularity_v1/B0/acceptance.json"),
            "gpu_report_at_launch": report,
            "cuda_visible_devices": args.gpus,
            "world_size": WORLD_SIZE,
            "config": str(output_dir / "config.json"),
            "input_shards": shard_paths,
        }
        write_json(output_dir / "manifest.json", manifest)
        _set_status(status_path, status="selecting")
        with (output_dir / "selection.log").open("w", encoding="utf-8") as log:
            log.write(json.dumps({"stage": "E1", "status": "selecting", "started_at_utc": state["started_at_utc"]}) + "\n")
            log.flush()
            # Child workers write their own outputs while the persistent
            # supervisor owns the worker process.
            import torch.multiprocessing as mp
            mp.spawn(
                _worker,
                args=(shard_paths, str(output_dir), str(VIDEO_ROOT), str(SUBTITLE_ROOT),
                      float(args.fixed_density), str(status_path), bool(args.long_only),
                      float(args.anchor_radius_sec)),
                nprocs=WORLD_SIZE,
            )
        adaptive_rows = _merge_parts(output_dir, "adaptive")
        fixed_rows = _merge_parts(output_dir, "fixed")
        _validate_rows(adaptive_rows, expected_ids)
        _validate_rows(fixed_rows, expected_ids)
        write_json(output_dir / "adaptive" / "val_qa_selected.json", adaptive_rows)
        write_json(output_dir / "fixed" / "val_qa_selected.json", fixed_rows)
        for path in shard_paths:
            Path(path).unlink(missing_ok=True)
        manifest["outputs"] = {
            "adaptive_annotation": str(output_dir / "adaptive/val_qa_selected.json"),
            "adaptive_sha256": sha(output_dir / "adaptive/val_qa_selected.json"),
            "fixed_annotation": str(output_dir / "fixed/val_qa_selected.json"),
            "fixed_sha256": sha(output_dir / "fixed/val_qa_selected.json"),
            "question_count": len(adaptive_rows),
        }
        write_json(output_dir / "manifest.json", manifest)
        _set_status(status_path, status="selection_passed", completed_at_utc=now(),
                    question_count=len(adaptive_rows),
                    adaptive_annotation=str(output_dir / "adaptive/val_qa_selected.json"),
                    fixed_annotation=str(output_dir / "fixed/val_qa_selected.json"))
        return 0
    except BaseException as error:
        _set_status(status_path, status="failed", completed_at_utc=now(), error=str(error))
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
