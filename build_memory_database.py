"""Build persistent VideoMME event memories with Qwen3-VL summaries."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sqlite3
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
from tqdm import tqdm

from frame_select_v2 import _encode_frames, _group_rows, _load_video_at_stride
from memory_database import connect, initialize, pack_vector, record_metadata
from multimodal_memory import build_event_graph
from subtitle_utils import parse_srt


LOG = logging.getLogger("memory_db")


def _load_summarizer(model_path: str, rank: int):
    processor = AutoProcessor.from_pretrained(model_path)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map=f"cuda:{rank}",
        attn_implementation="sdpa",
    ).eval()
    return model, processor


def _summarize_event(model, processor, frames: list[Image.Image], node: dict) -> tuple[str, str]:
    positions = node["frame_positions"]
    if positions:
        pick = np.linspace(0, len(positions) - 1, min(4, len(positions)), dtype=int).tolist()
        selected = [frames[positions[i]].convert("RGB") for i in pick]
    else:
        selected = []
    subtitle = str(node.get("subtitle_text") or "")[:1800]
    prompt = (
        f"This is one event segment from a longer video, from {node['start_sec']:.1f}s "
        f"to {node['end_sec']:.1f}s. Describe only visible, supported content in one concise "
        "sentence. State the main entities and action, and mention a change over time when "
        "the images show one. Treat subtitles as supporting evidence; do not invent details. "
        "Return only the description.\n"
        f"Aligned subtitles: {subtitle if subtitle else '[none]'}"
    )
    content = [{"type": "image", "image": image, "max_pixels": 448 * 28 * 28} for image in selected]
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        processor_kwargs={"enable_thinking": False},
    )
    image_inputs, video_inputs = process_vision_info(messages, image_patch_size=16)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
    ).to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    continuation = output[0, inputs.input_ids.shape[1] :]
    answer = processor.decode(continuation, skip_special_tokens=True).strip()
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
    answer = re.sub(r"\s+", " ", answer)
    if not answer:
        raise RuntimeError(f"Qwen returned an empty summary for event {node['event_id']}")
    return answer, "qwen3_vl_8b"


def _insert_graph(conn: sqlite3.Connection, video_id: str, video_name: str, duration: float,
                  sample_stride: int, subtitle_count: int, frames, graph, summaries, clip_model):
    frame_features = np.asarray(graph["frame_features"], dtype=np.float32)
    conn.execute(
        "INSERT INTO videos VALUES(?,?,?,?,?,?,?)",
        (video_id, video_name, duration, sample_stride, len(frame_features),
         len(graph["nodes"]), subtitle_count),
    )
    conn.executemany(
        "INSERT INTO frames VALUES(?,?,?,?,?)",
        [(video_id, i, int(frame_id), float(graph["frame_times_sec"][i]), pack_vector(feature))
         for i, (frame_id, feature) in enumerate(zip(graph["frame_ids"], frame_features))],
    )
    for node in graph["nodes"]:
        if summaries is None:
            summary, summary_model = "", "none"
            summary_feature = np.empty((0,), dtype=np.float32)
            summary_status = "skipped"
        else:
            summary, summary_model = summaries[node["event_id"]]
            summary_feature, _ = clip_model.get_pooled_features(summary, None)
            summary_feature = summary_feature.detach().float().cpu().numpy()[0]
            summary_status = "generated"
        subtitle_feature = node["subtitle_feature"]
        conn.execute(
            "INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (video_id, int(node["event_id"]), float(node["start_sec"]), float(node["end_sec"]),
             pack_vector(node["visual_feature"]), summary, pack_vector(summary_feature),
             pack_vector(subtitle_feature) if subtitle_feature is not None else None,
             str(node["subtitle_text"]), json.dumps(node["subtitle_cues"], ensure_ascii=False),
             summary_model, summary_status),
        )
        conn.executemany(
            "INSERT INTO event_frames VALUES(?,?,?,?)",
            [(video_id, int(node["event_id"]), int(pos), int(graph["frame_ids"][pos]))
             for pos in node["frame_positions"]],
        )
        chunks = node["subtitle_chunks"]
        chunk_features = node["subtitle_chunk_features"]
        conn.executemany(
            "INSERT INTO subtitle_chunks VALUES(?,?,?,?,?,?,?)",
            [(video_id, int(node["event_id"]), i, float(chunk["start_sec"]), float(chunk["end_sec"]),
              str(chunk["text"]), pack_vector(chunk_features[i])) for i, chunk in enumerate(chunks)],
        )
    conn.executemany(
        "INSERT INTO edges VALUES(?,?,?,?,?)",
        [(video_id, int(edge["source"]), int(edge["target"]), str(edge["relation"]), float(edge["weight"]))
         for edge in graph["edges"]],
    )


def _worker(rank, world_size, shard_paths, shard_dbs, video_root, subtitle_root,
            clip_name, qwen_path, penalty, min_event_samples, boundary_stride,
            long_video_threshold, long_video_stride, base_db, skip_summaries):
    torch.cuda.set_device(rank)
    torch.set_grad_enabled(False)
    logging.basicConfig(level=logging.INFO, format=f"[GPU {rank}] %(asctime)s %(levelname)s %(message)s")
    clip_model = __import__("encoder").CLIPDoubleTower(model_name=clip_name)
    clip_model.clip.to(f"cuda:{rank}").eval()
    clip_model.device = torch.device(f"cuda:{rank}")
    if skip_summaries:
        qwen, processor = None, None
    else:
        qwen, processor = _load_summarizer(qwen_path, rank)

    shard_path = shard_paths[rank]
    shard_db = shard_dbs[rank]
    conn = connect(shard_db)
    initialize(conn, create_fts=False)
    existing = {row[0] for row in conn.execute("SELECT video_id FROM videos")}
    groups = json.loads(Path(shard_path).read_text(encoding="utf-8"))
    if base_db:
        conn.execute("ATTACH DATABASE ? AS base_memory", (base_db,))
        with conn:
            for group in groups:
                row = group[0]
                video_id = str(row.get("videoID") or Path(row["video_name"]).stem)
                if float(row["duration"]) >= long_video_threshold or video_id in existing:
                    continue
                for table in ("videos", "frames", "events", "event_frames", "subtitle_chunks", "edges"):
                    conn.execute(f"INSERT INTO main.{table} SELECT * FROM base_memory.{table} WHERE video_id=?", (video_id,))
                existing.add(video_id)
        conn.execute("DETACH DATABASE base_memory")

    for group in tqdm(groups, desc=f"GPU {rank} graph+summary", position=rank, leave=True):
        row = group[0]
        video_id = str(row.get("videoID") or Path(row["video_name"]).stem)
        if video_id in existing:
            continue
        video_path = Path(video_root) / row["video_name"]
        duration = float(row["duration"])
        sample_stride = long_video_stride if duration >= long_video_threshold else 1
        frames, frame_ids, frame_times = _load_video_at_stride(video_path, sample_stride)
        features = _encode_frames(frames, clip_model)
        subtitle_path = Path(subtitle_root) / f"{video_id}.srt"
        cues = parse_srt(subtitle_path, duration) if subtitle_path.is_file() else []
        graph = build_event_graph(
            features, frame_ids, frame_times, cues, clip_model,
            duration_sec=duration, penalty=penalty,
            min_event_samples=min_event_samples,
            boundary_stride=max(1, boundary_stride // sample_stride),
        )
        summaries = None
        if not skip_summaries:
            summaries = {}
            for node in graph["nodes"]:
                summaries[node["event_id"]] = _summarize_event(qwen, processor, frames, node)
        with conn:
            _insert_graph(conn, video_id, row["video_name"], duration, sample_stride, len(cues),
                          frames, graph, summaries, clip_model)
        existing.add(video_id)
        LOG.info("video=%s stride=%ds frames=%d events=%d edges=%d summaries=%d",
                 video_id, sample_stride, len(features), len(graph["nodes"]), len(graph["edges"]),
                 0 if summaries is None else len(summaries))
        del frames, features, graph, summaries
        torch.cuda.empty_cache()
    conn.close()
    del qwen, processor, clip_model
    torch.cuda.empty_cache()


def merge_shards(shard_dbs: list[Path], output_db: Path, manifest: dict) -> None:
    if output_db.exists():
        output_db.unlink()
    conn = connect(output_db)
    initialize(conn)
    for i, shard in enumerate(shard_dbs):
        conn.execute(f"ATTACH DATABASE ? AS shard{i}", (str(shard),))
    with conn:
        record_metadata(conn, manifest)
        for i, _shard in enumerate(shard_dbs):
            alias = f"shard{i}"
            for table in ("videos", "frames", "events", "event_frames", "subtitle_chunks", "edges"):
                conn.execute(f"INSERT INTO main.{table} SELECT * FROM {alias}.{table}")
        conn.execute(
            "INSERT INTO event_fts(video_id,event_id,summary_text,subtitle_text) "
            "SELECT video_id,event_id,summary_text,subtitle_text FROM events"
        )
    for i, _shard in enumerate(shard_dbs):
        conn.execute(f"DETACH DATABASE shard{i}")
    conn.execute("PRAGMA optimize")
    conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-path", default="VideoMME/val_qa_gpt4o_2024_11_20.json")
    parser.add_argument("--video-root", default="VideoMME/videos")
    parser.add_argument("--subtitle-root", default="VideoMME/subtitle/subtitle")
    parser.add_argument("--output-db", required=True)
    parser.add_argument("--clip-model", default="openai/clip-vit-large-patch14-336")
    parser.add_argument("--qwen-model", default="/mnt/d/hpq/models/Qwen3-VL-8B-Instruct")
    parser.add_argument("--pelt-penalty", type=float, default=5.0)
    parser.add_argument("--min-event-samples", type=int, default=5)
    parser.add_argument("--boundary-stride", type=int, default=5)
    parser.add_argument("--shard-dir", required=True)
    parser.add_argument("--long-video-threshold", type=float, default=1200.0)
    parser.add_argument("--long-video-stride", type=int, default=1)
    parser.add_argument("--base-db", default="", help="Reuse videos shorter than the long-video threshold from an existing SQLite memory database")
    parser.add_argument("--skip-summaries", action="store_true",
                        help="Store the 1 FPS event graph without running the optional Qwen event summarizer")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    rows = json.loads(Path(args.label_path).read_text(encoding="utf-8"))
    groups = _group_rows(rows)
    world_size = min(torch.cuda.device_count(), 4)
    if world_size < 1:
        parser.error("No visible CUDA device")
    shard_dir = Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    shards: list[list[list[dict]]] = [[] for _ in range(world_size)]
    for index, group in enumerate(groups):
        shards[index % world_size].append(group)
    shard_paths, shard_dbs = [], []
    for rank, shard in enumerate(shards):
        shard_path = shard_dir / f"videos_gpu{rank}.json"
        shard_path.write_text(json.dumps(shard, ensure_ascii=False), encoding="utf-8")
        shard_paths.append(str(shard_path))
        shard_dbs.append(shard_dir / f"memory_gpu{rank}.sqlite")
    mp.spawn(
        _worker,
        args=(world_size, shard_paths, [str(p) for p in shard_dbs], args.video_root, args.subtitle_root,
              args.clip_model, args.qwen_model, args.pelt_penalty, args.min_event_samples,
              args.boundary_stride, args.long_video_threshold, args.long_video_stride, args.base_db,
              args.skip_summaries),
        nprocs=world_size,
    )
    output_db = Path(args.output_db)
    output_db.parent.mkdir(parents=True, exist_ok=True)
    merge_shards(shard_dbs, output_db, {
        "schema_version": 1,
        "source_annotations": str(Path(args.label_path).resolve()),
        "sampling_fps": 1,
        "pelt_penalty": args.pelt_penalty,
        "min_event_samples": args.min_event_samples,
        "boundary_stride_sec": args.boundary_stride,
        "long_video_threshold_sec": args.long_video_threshold,
        "long_video_stride_sec": args.long_video_stride,
        "base_database": str(Path(args.base_db).resolve()) if args.base_db else None,
        "clip_model": args.clip_model,
        "summary_model": "none" if args.skip_summaries else "qwen3_vl_8b",
        "summary_prompt_version": "event_summary_v1",
    })
    logging.info("Merged %d video memories into %s", len(groups), output_db)


if __name__ == "__main__":
    main()
