#!/usr/bin/env python3
"""Granularity-density selection with candidate-pool visual NMS on all 2700 rows."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import traceback
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import run_adaptive_e1 as e1
from eval import run_adaptive_e1c as e1c
from eval.run_adaptive_e1_evaluation import write_json

THRESHOLD = 0.97
TIME_RADIUS = 2.0
WINDOW_RADIUS = 15.0
WINDOW_COUNT = 4


def windows_for(frame_ids, fps, duration):
    ids = sorted(set(map(int, frame_ids)))
    if not ids:
        return []
    anchors = [ids[i] for i in np.linspace(0, len(ids) - 1, min(WINDOW_COUNT, len(ids)), dtype=int)]
    raw = sorted((max(0., i / fps - WINDOW_RADIUS), min(duration, i / fps + WINDOW_RADIUS)) for i in anchors)
    merged = []
    for start, end in raw:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def candidates_for(row, fps, frame_count, duration, windows):
    step = 1.0 / max(e1.density_for_granularity(float(row.get("granularity", .5))), 1e-9)
    selected = set(map(int, row["frame_idx"]))
    by_window = []
    for start, end in windows:
        ids = set()
        t = start
        while t <= end + 1e-8:
            fid = min(frame_count - 1, max(0, int(round(t * fps))))
            # Rounding a sample time to a frame can move it just outside the
            # window (for example, 45.9776s -> frame 1102 at 23.976fps).
            # Keep candidates according to their decoded frame timestamp.
            if start <= fid / fps <= end:
                ids.add(fid)
            t += step
        ids.update(i for i in selected if start <= i / fps <= end)
        ids = {i for i in ids if 0 <= i < frame_count}
        by_window.append(ids)
    return by_window


def event_score_at(row, time_sec):
    events = row.get("selected_events") or []
    if not events:
        return 0.0
    containing = [e for e in events if float(e.get("start_sec", 0)) <= time_sec <= float(e.get("end_sec", 0))]
    if containing:
        return max(float(e.get("score", 0)) for e in containing)
    nearest = min(events, key=lambda e: min(
        abs(time_sec - float(e.get("start_sec", 0))),
        abs(time_sec - float(e.get("end_sec", 0))),
    ))
    return float(nearest.get("score", 0))


def worker(rank, shards, out):
    with (Path(out) / f"worker{rank}.log").open("w", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            select_shard(rank, shards[rank], Path(out))
        except BaseException:
            traceback.print_exc()
            raise


def select_shard(rank, groups, out):
    from decord import VideoReader, cpu
    from PIL import Image
    import torch
    from encoder import CLIPDoubleTower
    from frame_select_v2 import _deterministic_query_feature, _encode_frames

    torch.cuda.set_device(rank)
    torch.set_grad_enabled(False)
    model = CLIPDoubleTower("openai/clip-vit-large-patch14-336")
    model.device = torch.device(f"cuda:{rank}")
    model.clip.to(model.device).eval()
    result = []
    for gi, group in enumerate(groups, 1):
        video = e1.VIDEO_ROOT / group[0]["video_name"]
        reader = VideoReader(str(video), ctx=cpu(0), num_threads=1)
        fps, frame_count = float(reader.get_avg_fps()), len(reader)
        if fps <= 0 or frame_count <= 0:
            raise ValueError(f"Invalid video stream: {video}")
        duration = frame_count / fps
        row_data, all_ids = [], set()
        for row in group:
            windows = windows_for(row["frame_idx"], fps, duration)
            pools = candidates_for(row, fps, frame_count, duration, windows)
            row_data.append((row, windows, pools))
            all_ids.update(set().union(*pools) if pools else set())
        ids = sorted(all_ids)
        features = {}
        for start in range(0, len(ids), 96):
            batch_ids = ids[start:start + 96]
            images = [Image.fromarray(frame).convert("RGB") for frame in reader.get_batch(batch_ids).asnumpy()]
            encoded = _encode_frames(images, model, batch_size=32)
            features.update({fid: feature for fid, feature in zip(batch_ids, encoded)})
        print(f"[{datetime.now(timezone.utc).isoformat()}] GPU {rank} video {gi}/{len(groups)} "
              f"{group[0]['videoID']} questions={len(group)} candidate_frames={len(ids)}", flush=True)
        for row, windows, pools in row_data:
            q, _ = model.get_pooled_features(row["question"], None)
            keywords = [model.get_pooled_features(k, None)[0] for k in row.get("entity_keywords", [])]
            query = _deterministic_query_feature(q, keywords).detach().float().cpu().numpy().reshape(-1)
            query /= max(float(np.linalg.norm(query)), 1e-12)
            original = list(map(int, row["frame_idx"]))
            new_ids = set(original)
            before, after = 0, 0
            kept_by_window = []
            window_debug = []
            selected_by_window = []
            for window_index, window_ids in enumerate(pools):
                before += len(window_ids)
                window = windows[window_index]
                if not window_ids:
                    selected_by_window.append(set())
                    continue
                scores = {
                    fid: .65 * float(np.clip((features[fid] @ query + 1) / 2, 0, 1))
                    + .35 * event_score_at(row, fid / fps)
                    for fid in window_ids
                }
                # Greedy, relevance-ranked visual NMS. Each window keeps exactly
                # the number of B0 frames it originally contributed.
                baseline_here = {fid for fid in original if window[0] <= fid / fps <= window[1]}
                quota = len(baseline_here)
                if quota == 0:
                    selected_by_window.append(set())
                    window_debug.append({"matched_window": window, "quota": 0, "candidate_count": len(window_ids)})
                    continue
                ranked = sorted(window_ids, key=lambda fid: (-scores[fid], fid))
                kept, retained = [], []
                for fid in ranked:
                    time_sec = fid / fps
                    duplicate = any(
                        abs(time_sec - old / fps) <= TIME_RADIUS
                        and float(features[fid] @ features[old]) >= THRESHOLD
                        for old in retained
                    )
                    if duplicate:
                        continue
                    kept.append(fid)
                    retained.append(fid)
                    if len(kept) == quota:
                        break
                if len(kept) < quota:
                    for fid in sorted(baseline_here, key=lambda f: (-scores.get(f, 0), f)):
                        if fid not in kept:
                            kept.append(fid)
                        if len(kept) == quota:
                            break
                after += len(kept)
                window_debug.append({
                    "matched_window": window, "quota": quota,
                    "baseline_ids": sorted(baseline_here), "kept_ids": sorted(kept),
                    "kept_count": len(kept), "added_in_window": len(set(kept) - baseline_here),
                })
                selected_by_window.append(set(kept))
            covered_original = {
                fid for fid in original
                if any(start <= fid / fps <= end for start, end in windows)
            }
            # Preserve all B0 frames outside local windows; inside each window,
            # keep exactly its original quota. This construction conserves the
            # budget directly and avoids restoring removed anchors on top of
            # already-added candidates.
            new_ids = set(original) - covered_original
            for kept in selected_by_window:
                new_ids.update(kept)
            budget_repaired = False
            updated = dict(row)
            updated["frame_idx"] = sorted(new_ids)
            if len(updated["frame_idx"]) != len(original):
                raise ValueError(
                    f"Frame budget changed for {row['question_id']}: "
                    f"original={len(original)} selected={len(updated['frame_idx'])} "
                    f"per_window_kept={[len(x) for x in selected_by_window]} "
                    f"window_quotas={[sum(a <= fid / fps <= b for fid in original) for a, b in windows]} "
                    f"outside={sorted(set(original) - set().union(*(set(x['baseline_ids']) for x in window_debug if 'baseline_ids' in x)))} "
                    f"debug={window_debug}"
                )
            updated["density_dedup"] = {
                "fps": e1.density_for_granularity(float(row.get("granularity", .5))),
                "visual_cosine_threshold": THRESHOLD, "temporal_radius_sec": TIME_RADIUS,
                "candidate_count_before_dedup": before, "candidate_count_after_dedup": after,
                "baseline_frame_count": len(original),
                "changed_frame_count": len(set(updated["frame_idx"]) ^ set(original)) // 2,
                "budget_repaired": budget_repaired,
                "windows": [{"start_sec": a, "end_sec": b} for a, b in windows],
            }
            result.append(updated)
        print(f"[{datetime.now(timezone.utc).isoformat()}] GPU {rank} completed "
              f"{group[0]['videoID']}", flush=True)
    write_json(out / f"part{rank}.json", result)


def main():
    import argparse
    import hashlib
    import subprocess
    import torch.multiprocessing as mp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpus", required=True)
    args = parser.parse_args()
    out = (ROOT / args.output).resolve()
    if ROOT not in out.parents:
        raise ValueError("Output must stay inside project")
    out.mkdir(parents=True, exist_ok=False)
    state = {"status": "preflight", "stage": "all-question density plus dedup",
             "runner_pid": os.getpid(), "started_at_utc": datetime.now(timezone.utc).isoformat()}
    write_json(out / "status.json", state)
    with (out / "selection.log").open("w", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            rows = json.loads(e1.BASELINE_ANNOTATION.read_text())
            ids = {str(r["question_id"]) for r in rows}
            if len(rows) != 2700 or not json.loads((e1.BASELINE_ANNOTATION.parent / "acceptance.json").read_text()).get("passed"):
                raise ValueError("Frozen B0 annotation gate failed")
            gpu_ids = [int(x) for x in args.gpus.split(",")]
            report = e1._parse_gpu_report(e1._gpu_report())
            if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids) or any(
                g not in report or int(report[g][2]) > 512 or int(report[g][3]) > 10 for g in gpu_ids
            ):
                raise RuntimeError("Requested GPU is occupied")
            os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
            groups = e1c.group_rows(rows)
            groups.sort(key=lambda g: str(g[0]["videoID"]))
            shards = [[] for _ in gpu_ids]
            for i, group in enumerate(groups):
                shards[i % len(shards)].append(group)
            manifest = {
                "scope": "all 2700 VideoMME questions",
                "baseline_annotation": str(e1.BASELINE_ANNOTATION),
                "baseline_sha256": hashlib.sha256(e1.BASELINE_ANNOTATION.read_bytes()).hexdigest(),
                "gpus": args.gpus, "density_rule": "fps=0.1+0.9*granularity",
                "visual_cosine_threshold": THRESHOLD, "temporal_radius_sec": TIME_RADIUS,
                "local_window_rule": "four evenly spaced B0 frame anchors, radius 15 sec",
                "frame_budget": 32, "score_rule": ".65*CLIP(question+entities, frame)+.35*selected_event_score",
                "project_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            }
            write_json(out / "manifest.json", manifest)
            state.update(status="selecting", question_count=2700, video_count=len(groups))
            write_json(out / "status.json", state)
            mp.spawn(worker, args=(shards, str(out)), nprocs=len(gpu_ids))
            merged = []
            for rank in range(len(gpu_ids)):
                merged.extend(json.loads((out / f"part{rank}.json").read_text()))
            merged.sort(key=lambda r: str(r["question_id"]))
            if len(merged) != 2700 or {str(r["question_id"]) for r in merged} != ids:
                raise ValueError("All-question selection IDs do not match B0")
            selected = out / "val_qa_selected.json"
            write_json(selected, merged)
            manifest["selected_annotation"] = str(selected)
            manifest["selected_annotation_sha256"] = hashlib.sha256(selected.read_bytes()).hexdigest()
            write_json(out / "manifest.json", manifest)
            state.update(status="selection_passed", completed_at_utc=datetime.now(timezone.utc).isoformat())
            write_json(out / "status.json", state)
        except BaseException as error:
            traceback.print_exc()
            state.update(status="failed", error=str(error), completed_at_utc=datetime.now(timezone.utc).isoformat())
            write_json(out / "status.json", state)
            raise


if __name__ == "__main__":
    main()
