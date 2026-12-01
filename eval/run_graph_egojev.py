#!/usr/bin/env python3
"""Build a per-video event graph, select frames jointly, then answer VideoMME."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.run_egojev_selection import (
    COARSE_COUNT, FRAME_BUDGET, MODEL_PATH, REFINED_WINDOWS, VIDEO_ROOT,
    WINDOW_COUNT, _decode, _readout, check_gpus, combine_coarse_fine,
    groups, normalize, quantile_times, sha, write_json,
)

LABELS = ROOT / "VideoMME/val_qa_gpt4o_2024_11_20.json"
SUBTITLES = ROOT / "VideoMME/subtitle/subtitle"
CLIP = ROOT / "models/clip-vit-large-patch14-336"
SUBDIVISIONS = COARSE_COUNT * WINDOW_COUNT
GRAPH_WEIGHT = 0.30
NEARBY_SECONDS = 2.0
DUPLICATE_COSINE = 0.97


def event_prior(nodes, scores, duration):
    """Project event relevance onto the coarse timeline by overlap."""
    edges = np.linspace(0.0, duration, COARSE_COUNT + 1)
    scores = np.asarray(scores)
    weights = np.exp(8.0 * (scores - scores.max()))
    density = np.full(COARSE_COUNT, 0.05)
    for node, weight in zip(nodes, weights):
        overlap = np.minimum(edges[1:], node["end_sec"]) - np.maximum(edges[:-1], node["start_sec"])
        density += weight * np.maximum(overlap, 0.0) / np.diff(edges)
    return normalize(density)


def refinement_windows(visual, graph):
    visual_mass = visual.reshape(WINDOW_COUNT, -1).sum(axis=1)
    graph_mass = graph.reshape(WINDOW_COUNT, -1).sum(axis=1)
    joint_mass = (1 - GRAPH_WEIGHT) * visual_mass + GRAPH_WEIGHT * graph_mass
    windows = [int(visual_mass.argmax())]
    if np.ptp(graph_mass) > 1e-3 and int(graph_mass.argmax()) not in windows:
        windows.append(int(graph_mass.argmax()))
    for window in np.argsort(-joint_mass, kind="stable"):
        if len(windows) == REFINED_WINDOWS:
            break
        if int(window) not in windows:
            windows.append(int(window))
    return windows


def graph_context(nodes, edges, scores):
    ranked = sorted(range(len(nodes)), key=lambda idx: (-scores[idx], idx))
    if len(ranked) == 1:
        return []
    seed = ranked[0]
    neighbors = {
        edge["target"] for edge in edges
        if edge["source"] == seed and edge["relation"] == "temporal_adjacent"
    }
    linked = next((idx for idx in ranked if idx in neighbors), None)
    context = [seed]
    if linked is not None:
        context.append(linked)
    return (context + [idx for idx in ranked if idx not in context])[:4]


def event_times(nodes, context, probability, duration):
    edges = np.linspace(0.0, duration, len(probability) + 1)
    times = []
    for index in context:
        node = nodes[index]
        start = max(0.0, min(duration, node["start_sec"]))
        end = max(start, min(duration, node["end_sec"]))
        left = np.maximum(edges[:-1], start)
        right = np.minimum(edges[1:], end)
        mass = probability * np.maximum(right - left, 0)
        best = int(mass.argmax())
        times.append((left[best] + right[best]) / 2 if mass[best] > 0 else (start + end) / 2)
    return times


def choose_frames(reader, fps, duration, probability, context_times, coverage, clip):
    from PIL import Image
    from frame_select_v2 import _encode_frames

    budget = min(FRAME_BUDGET, len(reader))
    slots = min(coverage, budget)
    anchors = (np.arange(slots) + 0.5) * duration / slots
    reserve = list(anchors) + list(context_times[:budget - slots])
    remaining = budget - len(reserve)
    targets = quantile_times(probability, remaining, duration) if remaining else []
    alternatives = quantile_times(probability, 2 * budget, duration)
    # A uniform backfill keeps the budget attainable even for very sharp distributions.
    uniform = np.linspace(0, len(reader) - 1, min(len(reader), 2 * budget), dtype=int)
    times = np.concatenate([reserve, targets, alternatives, uniform / fps])
    frame_ids = list(dict.fromkeys(np.rint(times * fps).astype(int).clip(0, len(reader) - 1).tolist()))

    features = []
    for start in range(0, len(frame_ids), 24):
        images = []
        for pixels in reader.get_batch(frame_ids[start:start + 24]).asnumpy():
            image = Image.fromarray(pixels)
            image.thumbnail((384, 384))
            images.append(image)
        features.extend(_encode_frames(images, clip, batch_size=24))
    kept = []
    deferred = []
    for idx, frame in enumerate(frame_ids):
        near = [other for other in kept if abs(frame - frame_ids[other]) <= NEARBY_SECONDS * fps]
        if any(float(features[idx] @ features[other]) >= DUPLICATE_COSINE for other in near):
            deferred.append(idx)
        else:
            kept.append(idx)
        if len(kept) == budget:
            break
    if len(kept) < budget:
        kept.extend(deferred[:budget - len(kept)])
    return sorted(frame_ids[idx] for idx in kept), len(deferred)


def build_graph(reader, video_id, duration, fps, clip):
    from PIL import Image
    from frame_select_v2 import _encode_frames
    from multimodal_memory import build_event_graph
    from subtitle_utils import parse_srt

    stride = 30 if duration >= 1200 else 1
    if stride == 1:
        timestamps = np.arange(max(1, int(duration)), dtype=float)
        ids = (timestamps * fps).astype(int).clip(0, len(reader) - 1)
    else:
        ids = np.arange(0, len(reader), max(1, round(fps * stride)))
        timestamps = ids / fps
    vectors = []
    for start in range(0, len(ids), 32):
        images = [Image.fromarray(frame) for frame in reader.get_batch(ids[start:start + 32].tolist()).asnumpy()]
        vectors.append(_encode_frames(images, clip, batch_size=32))
    subtitle = SUBTITLES / f"{video_id}.srt"
    cues = parse_srt(subtitle, duration) if subtitle.is_file() else []
    return build_event_graph(
        np.concatenate(vectors), ids, timestamps, cues, clip, duration_sec=duration,
        penalty=5.0, min_event_samples=5, boundary_stride=max(1, 5 // stride),
    )


def select_question(row, reader, fps, duration, graph, coarse_images, model, processor, tokenizer, device, clip):
    from frame_select_v2 import _deterministic_query_feature
    from multimodal_memory import retrieve_frames

    question = row["question"]
    options = row["options"]
    texts = [question, *row.get("entity_keywords", [])]
    vectors, _ = clip.get_pooled_features(texts, None)
    query = _deterministic_query_feature(vectors[:1], list(vectors[1:].split(1))).cpu().numpy()
    evidence = retrieve_frames(graph, query, evidence_only=True)
    nodes = graph["nodes"]
    prior = event_prior(nodes, evidence["event_scores"], duration)
    coarse = _readout(model, processor, tokenizer, question, options, coarse_images, device)
    windows = refinement_windows(coarse, prior)
    fine = {}
    for window in windows:
        starts = np.arange(COARSE_COUNT) + window * COARSE_COUNT
        images, _, _ = _decode(
            reader, fps, duration,
            starts * duration / SUBDIVISIONS, (starts + 1) * duration / SUBDIVISIONS,
        )
        fine[window] = _readout(model, processor, tokenizer, question, options, images, device)
    visual = combine_coarse_fine(coarse, fine)
    probability = normalize((1 - GRAPH_WEIGHT) * visual + GRAPH_WEIGHT * np.repeat(prior / WINDOW_COUNT, WINDOW_COUNT))
    context = graph_context(nodes, graph["edges"], evidence["event_scores"])
    coverage = 12 if row["video_duration_type"] == "short" else 8
    frames, deferred = choose_frames(
        reader, fps, duration, probability, event_times(nodes, context, probability, duration), coverage, clip,
    )
    if len(frames) != min(FRAME_BUDGET, len(reader)):
        raise RuntimeError(f"Incomplete frame budget for {row['question_id']}")
    return {
        **row, "frame_idx": frames, "retrieved_subtitles": evidence["retrieved_subtitles"],
        "graph_egojev": {
            "event_count": len(nodes), "context_event_ids": context, "refined_windows": windows,
            "coarse": coarse.tolist(), "graph_prior": prior.tolist(), "joint_probability": probability.tolist(),
            "deferred_near_duplicates": deferred, "coverage_targets": coverage,
        },
    }


def restore_shard(path, shard):
    """Validate completed video records before reusing them in a new run."""
    restored = []
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            # An interrupted write may leave a partial final line.
            if not line.endswith("\n"):
                break
            batch = json.loads(line)
            if index >= len(shard) or not isinstance(batch, list) or [
                (row["videoID"], row["question_id"]) for row in batch
            ] != [(row["videoID"], row["question_id"]) for row in shard[index]]:
                raise ValueError(f"Checkpoint does not match video shard: {path}:{index + 1}")
            if any(not row.get("frame_idx") or len(row["frame_idx"]) > FRAME_BUDGET
                   or "graph_egojev" not in row or "retrieved_subtitles" not in row for row in batch):
                raise ValueError(f"Incomplete selected evidence: {path}:{index + 1}")
            restored.append(line)
    return restored


def worker(rank, shards, output, gpu_ids, completed):
    if completed[rank] == len(shards[rank]):
        return
    import torch
    from decord import VideoReader, cpu
    from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration
    from encoder import CLIPDoubleTower

    torch.cuda.set_device(rank)
    torch.set_grad_enabled(False)
    device = torch.device(f"cuda:{rank}")
    clip = CLIPDoubleTower(str(CLIP))
    clip.clip.to(device).eval()
    clip.device = device
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map=str(device),
        attn_implementation="sdpa", local_files_only=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    with (Path(output) / f"worker_{rank}.jsonl").open("a", encoding="utf-8", buffering=1) as handle:
        for index, rows in enumerate(shards[rank][completed[rank]:], completed[rank] + 1):
            video_id = rows[0]["videoID"]
            reader = VideoReader(str(VIDEO_ROOT / rows[0]["video_name"]), ctx=cpu(0), num_threads=1)
            fps = float(reader.get_avg_fps())
            if fps <= 0 or len(reader) == 0:
                raise ValueError(f"Invalid video {video_id}")
            duration = len(reader) / fps
            graph = build_graph(reader, video_id, duration, fps, clip)
            coarse_images, _, _ = _decode(reader, fps, duration, np.arange(COARSE_COUNT))
            selected = [
                select_question(row, reader, fps, duration, graph, coarse_images, model, processor, tokenizer, device, clip)
                for row in rows
            ]
            handle.write(json.dumps(selected, ensure_ascii=False) + "\n")
            print(f"[GPU {gpu_ids[rank]}] {index}/{len(shards[rank])} videos | {video_id} | {len(graph['nodes'])} events", flush=True)
            del reader, coarse_images, graph, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", required=True, help="Comma-separated physical GPU IDs")
    parser.add_argument("--resume-from", type=Path, help="Reuse completed selections from an earlier run")
    args = parser.parse_args()

    from eval.run_egojev_experiment import evaluate, now, snapshot_evaluator

    gpu_ids = [int(value) for value in args.gpus.split(",")]
    if len(gpu_ids) != 4 or len(set(gpu_ids)) != 4:
        parser.error("Specify four distinct GPUs")
    check_gpus(gpu_ids)
    output = args.output.resolve()
    rows = json.loads(LABELS.read_text(encoding="utf-8"))
    order = {row["question_id"]: index for index, row in enumerate(rows)}
    if len(order) != len(rows) or len(rows) != 2700:
        raise ValueError("Expected exactly 2700 unique VideoMME questions")
    video_groups = groups(rows)
    shards = [video_groups[rank::len(gpu_ids)] for rank in range(len(gpu_ids))]
    manifest = {
        "source_annotation": str(LABELS), "source_sha256": sha(LABELS),
        "graph": {"source": "original videos and SRT", "long_stride_seconds": 30, "pelt_penalty": 5.0},
        "selection": {"graph_weight": GRAPH_WEIGHT, "coverage_targets": {"short": 12, "other": 8},
                      "budget": FRAME_BUDGET, "nearby_seconds": NEARBY_SECONDS,
                      "duplicate_cosine": DUPLICATE_COSINE},
        "answer_model": MODEL_PATH,
    }
    restored = [[] for _ in shards]
    if args.resume_from:
        source = args.resume_from.resolve()
        old_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        if any(old_manifest.get(key) != value for key, value in manifest.items()):
            raise ValueError(f"Checkpoint configuration does not match: {source}")
        for rank, shard in enumerate(shards):
            path = source / f"worker_{rank}.jsonl"
            if path.exists():
                restored[rank] = restore_shard(path, shard)
        manifest["resumed_from"] = str(source)
    completed = [len(records) for records in restored]
    output.mkdir(parents=True, exist_ok=False)
    for rank, records in enumerate(restored):
        with (output / f"worker_{rank}.jsonl").open("w", encoding="utf-8") as handle:
            handle.writelines(records)
    state = {"status": "selecting", "started_at_utc": now(), "gpus": gpu_ids,
             "videos": len(video_groups), "questions": len(rows), "pid": os.getpid(),
             "resumed_videos": sum(completed)}
    state_file = output / "status.json"
    write_json(state_file, state)
    write_json(output / "manifest.json", manifest)
    print(f"Selection: restored {sum(completed)}/{len(video_groups)} videos; GPUs {gpu_ids}", flush=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    os.environ["HF_HUB_OFFLINE"] = "1"

    try:
        import torch.multiprocessing as mp

        if any(done < len(shard) for done, shard in zip(completed, shards)):
            mp.spawn(worker, args=(shards, str(output), gpu_ids, completed), nprocs=len(shards), join=True)
        selected = []
        for rank in range(len(shards)):
            with (output / f"worker_{rank}.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    selected.extend(json.loads(line))
        if len(selected) != len(rows) or {row["question_id"] for row in selected} != order.keys():
            raise RuntimeError("Selection output does not match the full question set")
        selected.sort(key=lambda row: order[row["question_id"]])
        annotation = output / "val_qa_selected.json"
        write_json(annotation, selected)
        state.update(status="evaluating", annotation=str(annotation), annotation_sha256=sha(annotation))
        write_json(state_file, state)
        check_gpus(gpu_ids)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        with tempfile.TemporaryDirectory(prefix="graph-egojev-eval-") as directory:
            evaluator = Path(directory)
            snapshot_evaluator(evaluator)
            with (output / "experiment.log").open("w", encoding="utf-8", buffering=1) as log:
                report = evaluate(annotation, output / "evaluation", gpu_ids, evaluator, None, log, port=port)
        write_json(output / "report.json", report)
        state.update(status="completed", completed_at_utc=now(), report=str(output / "report.json"),
                     accuracy_percent=report["accuracy_percent"], overall_accuracy_percent=report["overall_accuracy_percent"])
        write_json(state_file, state)
    except BaseException as exc:
        state.update(status="failed", error=str(exc), finished_at_utc=now())
        write_json(state_file, state)
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
