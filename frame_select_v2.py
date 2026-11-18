"""VideoMME frame selection using an event-level visual/subtitle graph."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import random
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
from tqdm import tqdm
from decord import VideoReader, cpu
from PIL import Image

from dataset import load_video_1fps
from encoder import CLIPDoubleTower
from multimodal_memory import build_event_graph, retrieve_frames
from subtitle_utils import parse_srt


def _encode_frames(frames, clip_model, batch_size: int = 128) -> np.ndarray:
    encoded = []
    for start in range(0, len(frames), batch_size):
        _, pooled = clip_model.get_pooled_features(None, frames[start : start + batch_size])
        encoded.append(pooled.detach().float().cpu().numpy())
    if not encoded:
        return np.empty((0, 0), dtype=np.float32)
    features = np.concatenate(encoded, axis=0)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1e-12)


def _load_video_at_stride(video_path: Path, stride_seconds: int):
    """Decode candidate frames at an explicit temporal interval."""
    if stride_seconds <= 1:
        frames, _, frame_ids = load_video_1fps(str(video_path))
        return frames, frame_ids, np.arange(len(frame_ids), dtype=np.float64)

    reader = VideoReader(str(video_path), ctx=cpu(0))
    fps = float(reader.get_avg_fps())
    if fps <= 0:
        raise ValueError(f"Invalid video FPS ({fps}) for {video_path}")
    step = max(1, int(round(fps * stride_seconds)))
    frame_ids = np.arange(0, len(reader), step, dtype=np.int64)
    if len(frame_ids) == 0:
        frame_ids = np.asarray([0], dtype=np.int64)
    try:
        pixels = reader.get_batch(frame_ids.tolist()).asnumpy()
    except Exception:
        reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        pixels = reader.get_batch(frame_ids.tolist()).asnumpy()
    frames = [Image.fromarray(frame) for frame in pixels]
    times = frame_ids.astype(np.float64) / fps
    return frames, frame_ids.tolist(), times


def _group_rows(rows: list[dict]) -> list[list[dict]]:
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for row in rows:
        key = str(row.get("videoID") or Path(row["video_name"]).stem)
        groups.setdefault(key, []).append(row)
    return list(groups.values())


def _question_seed(base_seed: int, question_id: str) -> int:
    digest = hashlib.sha256(str(question_id).encode("utf-8")).digest()
    return (int(base_seed) + int.from_bytes(digest[:4], "big")) % (2**31 - 1)


def _deterministic_query_feature(question_feature, keyword_features):
    """Blend normalized CLIP question and entity vectors without random weights."""
    q = question_feature.detach().float().reshape(-1)
    q = q / q.norm().clamp_min(1e-12)
    if not keyword_features:
        return q
    entities = torch.cat(keyword_features, dim=0).detach().float()
    entities = entities / entities.norm(dim=1, keepdim=True).clamp_min(1e-12)
    similarities = entities @ q
    weights = torch.softmax((similarities - similarities.max()) * 10.0, dim=0)
    return 0.5 * q + 0.5 * (weights @ entities)


def _worker(rank, world_size, shard_paths, output_path, video_root, subtitle_root, clip_name, budget, penalty, min_event_samples, boundary_stride, long_video_threshold, long_video_stride, base_seed):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.set_grad_enabled(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logging.basicConfig(level=logging.INFO, format=f"[GPU {rank}] %(asctime)s %(levelname)s: %(message)s")

    clip_model = CLIPDoubleTower(model_name=clip_name)
    clip_model.clip.to(device).eval()
    clip_model.device = device

    shard = json.loads(Path(shard_paths[rank]).read_text(encoding="utf-8"))
    part_path = Path(f"{output_path}.part{rank}.json")
    if part_path.exists():
        try:
            output_rows = json.loads(part_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            output_rows = []
    else:
        output_rows = []
    processed_ids = {str(row["question_id"]) for row in output_rows if row.get("question_id") is not None}
    new_since_checkpoint = 0

    video_cache = {}
    for row in tqdm(shard, desc=f"GPU {rank} V2 selection", position=rank, leave=True):
        qid = str(row.get("question_id", ""))
        if qid in processed_ids:
            continue

        video_id = str(row.get("videoID") or Path(row["video_name"]).stem)
        if video_id not in video_cache:
            video_path = Path(video_root) / row["video_name"]
            duration = float(row["duration"])
            sample_stride = long_video_stride if duration >= long_video_threshold else 1
            frames, source_frame_ids, timestamps = _load_video_at_stride(video_path, sample_stride)
            image_features = _encode_frames(frames, clip_model)
            subtitle_path = Path(subtitle_root) / f"{video_id}.srt"
            cues = parse_srt(subtitle_path, duration) if subtitle_path.is_file() else []
            graph = build_event_graph(
                image_features,
                source_frame_ids,
                timestamps,
                cues,
                clip_model,
                duration_sec=duration,
                penalty=penalty,
                min_event_samples=min_event_samples,
                boundary_stride=max(1, boundary_stride // sample_stride),
            )
            video_cache[video_id] = {
                "graph": graph,
                "features": image_features,
                "source_frame_ids": source_frame_ids,
                "sample_stride_seconds": sample_stride,
                "subtitle_count": len(cues),
            }
            del frames

        cached = video_cache[video_id]
        question = row["question"]
        question_feature, _ = clip_model.get_pooled_features(question, None)
        keyword_features = []
        for keyword in row.get("entity_keywords", []):
            keyword_feature, _ = clip_model.get_pooled_features(keyword, None)
            keyword_features.append(keyword_feature)
        question_seed = _question_seed(base_seed, qid)
        random.seed(question_seed)
        np.random.seed(question_seed)
        torch.manual_seed(question_seed)
        query_feature = _deterministic_query_feature(question_feature, keyword_features)

        retrieval = retrieve_frames(
            cached["graph"],
            query_feature.detach().float().cpu().numpy(),
            frame_budget=budget,
        )
        result = dict(row)
        result["frame_idx"] = retrieval["frame_idx"]
        result["selected_events"] = retrieval["selected_events"]
        result["retrieved_subtitles"] = retrieval["retrieved_subtitles"]
        result["memory_graph_summary"] = {
            "event_nodes": len(cached["graph"]["nodes"]),
            "typed_edges": len(cached["graph"]["edges"]),
            "subtitle_cues": cached["subtitle_count"],
            "subtitle_matched": cached["subtitle_count"] > 0,
            "frame_budget": budget,
            "frame_sample_stride_sec": cached["sample_stride_seconds"],
            "selection_seed": question_seed,
            "query_feature_mode": "deterministic_clip_entity_fusion",
        }
        output_rows.append(result)
        if qid:
            processed_ids.add(qid)
        new_since_checkpoint += 1
        if new_since_checkpoint >= 25:
            part_path.write_text(json.dumps(output_rows, ensure_ascii=False), encoding="utf-8")
            new_since_checkpoint = 0

    # Persist the tail after the final partial checkpoint interval.
    part_path.write_text(json.dumps(output_rows, ensure_ascii=False), encoding="utf-8")

    del clip_model, video_cache
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Select VideoMME frames with event/subtitle memory graph")
    parser.add_argument("--label-path", default="VideoMME/val_qa_gpt4o_2024_11_20.json")
    parser.add_argument("--video-root", default="VideoMME/videos")
    parser.add_argument("--subtitle-root", default="VideoMME/subtitle/subtitle")
    parser.add_argument("--output-path", default="VideoMME/val_qa_selected_multimodal_gpt4o_2024_11_20.json")
    parser.add_argument("--clip-model", default="openai/clip-vit-large-patch14-336")
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234, help="Base seed; derive stable per-question selection seeds")
    parser.add_argument("--pelt-penalty", type=float, default=5.0)
    parser.add_argument("--min-event-samples", type=int, default=5)
    parser.add_argument("--boundary-stride", type=int, default=5, help="Pool adjacent 1-FPS shifts into this many-second PELT bins")
    parser.add_argument("--long-video-threshold", type=float, default=1200.0, help="Use sparse candidates for videos at or above this duration in seconds")
    parser.add_argument("--long-video-stride", type=int, default=5, help="Candidate interval in seconds for long videos")
    args = parser.parse_args()
    logging.info("Deterministic CLIP query fusion; base seed=%d", args.seed)
    if args.num_frames < 1:
        parser.error("--num-frames must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for CLIP frame and subtitle encoding")

    rows = json.loads(Path(args.label_path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        parser.error("label JSON must be a non-empty list")
    grouped = _group_rows(rows)
    world_size = torch.cuda.device_count()
    shard_dir = Path(f"{args.output_path}.shards.{world_size}gpu")
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = []
    shards = [[] for _ in range(world_size)]
    for index, group in enumerate(grouped):
        shards[index % world_size].extend(group)
    for rank, shard in enumerate(shards):
        path = shard_dir / f"shard{rank}.json"
        path.write_text(json.dumps(shard, ensure_ascii=False), encoding="utf-8")
        shard_paths.append(str(path))

    mp.spawn(
        _worker,
        args=(
            world_size,
            shard_paths,
            args.output_path,
            args.video_root,
            args.subtitle_root,
            args.clip_model,
            args.num_frames,
            args.pelt_penalty,
            args.min_event_samples,
            args.boundary_stride,
            args.long_video_threshold,
            args.long_video_stride,
            args.seed,
        ),
        nprocs=world_size,
    )

    merged = []
    for rank in range(world_size):
        part_path = Path(f"{args.output_path}.part{rank}.json")
        merged.extend(json.loads(part_path.read_text(encoding="utf-8")))
        part_path.unlink()
    merged.sort(key=lambda row: str(row.get("question_id", "")))
    Path(args.output_path).write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("Wrote %d selected annotations to %s", len(merged), args.output_path)


if __name__ == "__main__":
    main()
