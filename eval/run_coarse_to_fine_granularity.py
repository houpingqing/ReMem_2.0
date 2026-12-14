#!/usr/bin/env python3
"""Full-video 1 FPS localization followed by granularity-aware fine sampling."""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import run_adaptive_e1 as e1
from eval.run_adaptive_e1_evaluation import write_json

CLIP_NAME = "openai/clip-vit-large-patch14-336"
COARSE_FPS = 1.0
ROI_COUNT = 4
VISUAL_COSINE = 0.97
NEAR_DUPLICATE_SECONDS = 2.0
FRAME_BUDGET = 32
SCORE_TOP_POOL = 150


def now():
    return datetime.now(timezone.utc).isoformat()


def _group_rows(rows):
    grouped = OrderedDict()
    for row in rows:
        key = str(row.get("videoID") or Path(row["video_name"]).stem)
        grouped.setdefault(key, []).append(row)
    return list(grouped.values())


def _score_fine_candidates(query, features, times, granularity, duration, device):
    """ReMem S score over fine candidates, using the repository's graph scorer."""
    import torch
    import torch.nn.functional as F
    from frame_select import build_memory_graph, graph_reasoning

    pooled = torch.as_tensor(np.asarray(features), dtype=torch.float32, device=device)
    pooled = F.normalize(pooled, p=2, dim=-1)
    q = torch.as_tensor(np.asarray(query), dtype=torch.float32, device=device).reshape(1, -1)
    q = F.normalize(q, p=2, dim=-1)
    cosine = F.cosine_similarity(q, pooled, dim=-1)
    nodes, adjacency = build_memory_graph(pooled, K=None, alpha=0.5)
    importance = graph_reasoning(q, nodes, adjacency)
    weighted = torch.sum((pooled @ nodes.T) * importance.reshape(1, -1), dim=1)
    alpha = 1.0 - 0.5 * float(granularity) * np.exp(-1e-4 * float(duration))
    scores = alpha * cosine + (1.0 - alpha) * weighted
    return pooled, scores.detach().float().cpu().numpy()


def _deduplicate_by_score(ids, times, features, scores):
    """Greedy temporal visual NMS; keep the higher-S representative."""
    order = sorted(range(len(ids)), key=lambda i: (-float(scores[i]), int(ids[i])))
    kept = []
    for idx in order:
        duplicate = any(
            abs(float(times[idx]) - float(times[old])) <= NEAR_DUPLICATE_SECONDS
            and float(features[idx] @ features[old]) >= VISUAL_COSINE
            for old in kept
        )
        if not duplicate:
            kept.append(idx)
    return kept


def _cluster_budget(ids, times, pooled, scores, budget):
    """Run the original FINCH budget allocator on the de-duplicated candidates."""
    import torch
    from frame_select import finch_cluster

    n = len(ids)
    if n <= budget:
        chosen = list(range(n))
    else:
        count = min(SCORE_TOP_POOL, n)
        top = torch.as_tensor(np.argsort(scores)[-count:][::-1].copy(), dtype=torch.long, device=pooled.device)
        candidate = finch_cluster(pooled[top], top, torch.as_tensor(scores, device=pooled.device)[top], budget)
        chosen = [int(x) for x in candidate.detach().cpu().tolist()]
        chosen = sorted(set(chosen), key=lambda i: (-float(scores[i]), int(ids[i])))[:budget]
        if len(chosen) < budget:
            chosen_set = set(chosen)
            for idx in np.argsort(scores)[::-1].tolist():
                if idx not in chosen_set:
                    chosen.append(int(idx))
                    chosen_set.add(int(idx))
                if len(chosen) == budget:
                    break
    return sorted(chosen, key=lambda i: float(times[i]))


def _process_video(rank, group, model, out_dir):
    import torch
    from frame_select_v2 import _deterministic_query_feature, _encode_frames, _load_video_at_stride
    from multimodal_memory import build_event_graph, retrieve_frames
    from subtitle_utils import parse_srt

    video_id = str(group[0].get("videoID") or Path(group[0]["video_name"]).stem)
    video_path = e1.VIDEO_ROOT / group[0]["video_name"]
    duration = float(group[0]["duration"])
    frames, coarse_ids, coarse_times = _load_video_at_stride(video_path, 1)
    coarse_features = _encode_frames(frames, model, batch_size=64)
    del frames
    subtitle_path = e1.SUBTITLE_ROOT / f"{video_id}.srt"
    cues = parse_srt(subtitle_path, duration) if subtitle_path.is_file() else []
    graph = build_event_graph(
        coarse_features, coarse_ids, coarse_times, cues, model,
        duration_sec=duration, penalty=5.0, min_event_samples=5, boundary_stride=5,
    )

    query_rows = []
    all_fine_ids = set()
    raw_images_by_id = {}
    for row in group:
        q_feature, _ = model.get_pooled_features(row["question"], None)
        entity_features = [model.get_pooled_features(k, None)[0] for k in row.get("entity_keywords", [])]
        query = _deterministic_query_feature(q_feature, entity_features).detach().float().cpu().numpy().reshape(-1)
        query /= max(float(np.linalg.norm(query)), 1e-12)
        retrieval = retrieve_frames(graph, query, frame_budget=FRAME_BUDGET)
        ranked_events = e1._top_event_ids(graph, np.asarray(retrieval["event_scores"]))[:ROI_COUNT]
        regions = [
            (float(graph["nodes"][event_id]["start_sec"]), float(graph["nodes"][event_id]["end_sec"]), int(event_id))
            for event_id in ranked_events
        ]
        density = e1.density_for_granularity(float(row.get("granularity", 0.5)))
        step = 1.0 / max(density, 1e-9)
        requested = []
        for start, end, _ in regions:
            # Fine samples are decoded from the source video at timestamps
            # within query-retrieved event intervals, not selected B0 indices.
            target_times = np.arange(start, end + 1e-9, step, dtype=np.float64)
            if len(target_times) == 0:
                target_times = np.asarray([start], dtype=np.float64)
            decoded, ids, actual_times, _ = e1._load_video_at_times(video_path, target_times.tolist())
            requested.extend((int(fid), float(t), image) for fid, t, image in zip(ids, actual_times, decoded))
        unique = {}
        for fid, t, image in requested:
            unique.setdefault(fid, t)
            raw_images_by_id.setdefault(fid, image)
        fine_rows = sorted(unique.items(), key=lambda x: (x[1], x[0]))
        if not fine_rows:
            raise ValueError(f"No fine candidates for {row['question_id']} ({video_id})")
        all_fine_ids.update(fid for fid, _ in fine_rows)
        query_rows.append((row, query, retrieval, regions, density, fine_rows))

    # Encode the union of fine source-frame IDs once per video and reuse it
    # across the three questions associated with that video.
    encoded_by_id = {}
    ordered_ids = sorted(all_fine_ids)
    for start in range(0, len(ordered_ids), 96):
        batch_ids = ordered_ids[start:start + 96]
        batch = [raw_images_by_id[fid].convert("RGB") for fid in batch_ids]
        vectors = _encode_frames(batch, model, batch_size=32)
        encoded_by_id.update({fid: vec for fid, vec in zip(batch_ids, vectors)})
    del raw_images_by_id

    output = []
    for row, query, retrieval, regions, density, fine_rows in query_rows:
        ids = [fid for fid, _ in fine_rows]
        times = np.asarray([t for _, t in fine_rows], dtype=np.float64)
        vectors = np.stack([encoded_by_id[fid] for fid in ids]).astype(np.float32)
        pooled, scores = _score_fine_candidates(
            query, vectors, times, float(row.get("granularity", 0.5)), duration, model.device,
        )
        kept = _deduplicate_by_score(ids, times, vectors, scores)
        dedup_ids = [ids[i] for i in kept]
        dedup_times = times[kept]
        dedup_pooled = pooled[kept]
        dedup_vectors = vectors[kept]
        dedup_scores = scores[kept]
        selected = _cluster_budget(
            dedup_ids, dedup_times, dedup_pooled, dedup_scores, FRAME_BUDGET,
        )
        result = dict(row)
        result["frame_idx"] = [int(dedup_ids[i]) for i in selected]
        result["selected_events"] = retrieval["selected_events"]
        result["retrieved_subtitles"] = retrieval["retrieved_subtitles"]
        result["retrieved_event_summaries"] = retrieval["retrieved_event_summaries"]
        result["coarse_to_fine"] = {
            "coarse_fps": COARSE_FPS,
            "coarse_frame_count": len(coarse_ids),
            "roi_event_ids": [event_id for _, _, event_id in regions],
            "roi_intervals_sec": [{"start": start, "end": end} for start, end, _ in regions],
            "granularity": float(row.get("granularity", 0.5)),
            "fine_sampling_fps": float(density),
            "fine_candidate_count": len(ids),
            "deduplicated_candidate_count": len(dedup_ids),
            "removed_duplicate_count": len(ids) - len(dedup_ids),
            "visual_cosine_threshold": VISUAL_COSINE,
            "near_duplicate_seconds": NEAR_DUPLICATE_SECONDS,
            "frame_budget": FRAME_BUDGET,
            "selected_frame_count": len(selected),
            "selection_score": "frame_select.py ReMem S score; deterministic query fusion",
            "cluster_allocator": "frame_select.py FINCH",
        }
        output.append(result)
    print(f"[{now()}] GPU {rank} completed video={video_id} questions={len(group)} "
          f"coarse_frames={len(coarse_ids)} fine_union={len(all_fine_ids)}", flush=True)
    del graph, coarse_features, encoded_by_id
    torch.cuda.empty_cache()
    return output


def worker(rank, shard_groups, out_dir):
    import torch
    from encoder import CLIPDoubleTower

    torch.cuda.set_device(rank)
    torch.set_grad_enabled(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = CLIPDoubleTower(model_name=CLIP_NAME)
    model.clip.to(torch.device(f"cuda:{rank}")).eval()
    model.device = torch.device(f"cuda:{rank}")
    part = []
    part_path = Path(out_dir) / f"part{rank}.json"
    log_path = Path(out_dir) / f"worker{rank}.log"
    with log_path.open("w", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        for index, group in enumerate(shard_groups[rank], 1):
            part.extend(_process_video(rank, group, model, Path(out_dir)))
            if index % 5 == 0:
                write_json(part_path, part)
            print(f"[{now()}] GPU {rank} video-group={index}/{len(shard_groups[rank])}", flush=True)
        write_json(part_path, part)
    del model
    torch.cuda.empty_cache()


def main():
    import argparse
    import torch.multiprocessing as mp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpus", required=True)
    args = parser.parse_args()
    out = (ROOT / args.output).resolve()
    if ROOT not in out.parents:
        raise ValueError("Output must stay inside project")
    out.mkdir(parents=True, exist_ok=False)
    state = {"status": "preflight", "stage": "coarse-to-fine all-question selection",
             "runner_pid": os.getpid(), "started_at_utc": now()}
    write_json(out / "status.json", state)
    try:
        rows = json.loads(e1.BASELINE_ANNOTATION.read_text())
        expected = {str(row["question_id"]) for row in rows}
        acceptance = json.loads((e1.BASELINE_ANNOTATION.parent / "acceptance.json").read_text())
        if len(rows) != 2700 or not acceptance.get("passed"):
            raise ValueError("Frozen B0 annotation gate failed")
        gpu_ids = [int(x) for x in args.gpus.split(",")]
        report = e1._parse_gpu_report(e1._gpu_report())
        busy = [g for g in gpu_ids if g not in report or int(report[g][2]) > 512 or int(report[g][3]) > 10]
        if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids) or busy:
            raise RuntimeError(f"Requested GPUs are occupied or invalid: {busy}")
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
        groups = _group_rows(rows)
        groups.sort(key=lambda g: str(g[0]["videoID"]))
        shards = [[] for _ in gpu_ids]
        for index, group in enumerate(groups):
            shards[index % len(shards)].append(group)
        manifest = {
            "scope": "all 2700 VideoMME questions; coarse-to-fine selection applied to every question",
            "baseline_annotation": str(e1.BASELINE_ANNOTATION),
            "baseline_sha256": hashlib.sha256(e1.BASELINE_ANNOTATION.read_bytes()).hexdigest(),
            "gpus": args.gpus,
            "coarse_pass": "decode original video at fixed 1 FPS; build dynamic PELT event graph; query-rank events",
            "roi_rule": f"top {ROI_COUNT} query-relevant event intervals from coarse graph; no B0-frame anchors",
            "fine_sampling_rule": "decode original video inside retrieved intervals at fps=0.1+0.9*granularity",
            "dedup_rule": f"greedy S-ranked NMS; CLIP cosine >= {VISUAL_COSINE} within {NEAR_DUPLICATE_SECONDS} sec",
            "score_and_cluster": "frame_select.py ReMem S equation, deterministic query fusion, FINCH cluster allocator",
            "frame_budget_max": FRAME_BUDGET,
            "coarse_event_parameters": {"pelt_penalty": 5.0, "min_event_samples": 5, "boundary_stride_sec": 5},
            "project_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        }
        write_json(out / "manifest.json", manifest)
        state.update(status="selecting", question_count=2700, video_count=len(groups))
        write_json(out / "status.json", state)
        mp.spawn(worker, args=(shards, str(out)), nprocs=len(gpu_ids))
        merged = []
        for rank in range(len(gpu_ids)):
            merged.extend(json.loads((out / f"part{rank}.json").read_text()))
        merged.sort(key=lambda row: str(row["question_id"]))
        if len(merged) != 2700 or {str(row["question_id"]) for row in merged} != expected:
            raise ValueError("Selected annotation IDs do not match the frozen 2700-row B0 set")
        selected = out / "val_qa_selected.json"
        write_json(selected, merged)
        manifest["selected_annotation"] = str(selected)
        manifest["selected_annotation_sha256"] = hashlib.sha256(selected.read_bytes()).hexdigest()
        write_json(out / "manifest.json", manifest)
        state.update(status="selection_passed", completed_at_utc=now())
        write_json(out / "status.json", state)
    except BaseException as error:
        traceback.print_exc()
        state.update(status="failed", error=str(error), completed_at_utc=now())
        write_json(out / "status.json", state)
        raise


if __name__ == "__main__":
    main()
