#!/usr/bin/env python3
"""Run E2 local replacement and deduplication on E1c development windows."""
import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import run_adaptive_e1 as e1, run_adaptive_e1c as e1c
from eval import run_adaptive_e1_evaluation as metrics
from eval.rerank_local_evidence import (
    DUPLICATE_COS, DUPLICATE_SECONDS, MIN_GAIN, VARIANTS, evidence_scores, rerank, window_for,
)

B0 = e1.BASELINE_ANNOTATION.parent


def read(path):
    return json.loads(Path(path).read_text())


def index(rows):
    out = {str(r["question_id"]): r for r in rows}
    if len(out) != len(rows):
        raise ValueError("Duplicate question IDs")
    return out


def model_input(row):
    # Include both kinds of text evidence used by the frozen adapter.
    return (row["frame_idx"], row["video_name"], row["question"], row["options"],
            row.get("retrieved_subtitles", []), row.get("retrieved_event_summaries", []))


def worker(rank, paths, out):
    with (Path(out) / f"worker{rank}.log").open("a", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            select_shard(rank, read(paths[rank]), Path(out))
        except BaseException:
            traceback.print_exc()
            raise


def select_shard(rank, rows, out):
    from decord import VideoReader, cpu
    from PIL import Image
    import torch
    from encoder import CLIPDoubleTower
    from frame_select_v2 import _deterministic_query_feature, _encode_frames, _load_video_at_stride
    from multimodal_memory import build_event_graph, retrieve_frames
    from subtitle_utils import parse_srt

    torch.cuda.set_device(rank)
    torch.set_grad_enabled(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = CLIPDoubleTower("openai/clip-vit-large-patch14-336")
    model.device = torch.device(f"cuda:{rank}")
    model.clip.to(model.device).eval()
    output = {variant: [] for variant in VARIANTS}
    for group in e1c.group_rows(rows):
        first = group[0]
        video = e1.VIDEO_ROOT / first["video_name"]
        duration = float(first["duration"])
        print(f"[{metrics.now()}] video={first['videoID']} ({len(group)} questions)", flush=True)
        decoded, ids, times = _load_video_at_stride(video, e1.LONG_VIDEO_STRIDE)
        x = _encode_frames(decoded, model, batch_size=32)
        del decoded
        srt = e1.SUBTITLE_ROOT / f"{first['videoID']}.srt"
        graph = build_event_graph(
            x, ids, times, parse_srt(srt, duration) if srt.is_file() else [], model,
            duration_sec=duration, penalty=5.0, min_event_samples=5, boundary_stride=1,
        )
        sparse = {int(fid): (float(t), f) for fid, t, f in zip(ids, times, x)}
        reader = VideoReader(str(video), ctx=cpu(0), num_threads=1)
        fps = float(reader.get_avg_fps())
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid FPS: {video}")
        dense_cache = {}
        for row in group:
            qid = str(row["question_id"])
            original = [int(round(float(f))) for f in row["frame_idx"]]
            if original != sorted(set(original)) or not (1 <= len(original) <= 32):
                raise ValueError(f"Unexpected B0 frame sequence for {qid}")
            if min(original) < 0 or max(original) >= len(reader):
                raise ValueError(f"B0 frame index outside video for {qid}")
            windows = row["_windows"]
            occupied = {window_for(f / fps, windows) for f in original}
            eligible = [w for i, w in enumerate(windows) if i in occupied]
            missing = [f for f in original if f not in sparse]
            if missing:
                images = [Image.fromarray(im) for im in reader.get_batch(missing).asnumpy()]
                extra = _encode_frames(images, model, batch_size=32)
                sparse.update({f: (f / fps, x) for f, x in zip(missing, extra)})
            features = {f: sparse[f] for f in original}
            local = set()
            local_duration = sum(hi - lo for lo, hi in eligible)
            for lo, hi in eligible:
                di, dt, dx = e1._dense_window_features(video, lo, hi, row["_fps"], model, dense_cache)
                for f, t, vec in zip(di, dt, dx):
                    local.add(int(f))
                    features.setdefault(int(f), (float(t), vec))
            seed = e1.question_seed(qid)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            q, _ = model.get_pooled_features(row["question"], None)
            keywords = [model.get_pooled_features(kw, None)[0] for kw in row.get("entity_keywords", [])]
            query = _deterministic_query_feature(q, keywords).detach().float().cpu().numpy()
            scores = retrieve_frames(graph, query, frame_budget=32)["event_scores"]
            evidence = evidence_scores(graph, query, scores, features)
            original_set = set(original)
            for variant in VARIANTS:
                candidates = local
                removed_duplicates = 0
                if variant == "dedup":
                    # Suppress redundant dense candidates before they compete for
                    # a same-window replacement. Keep B0 frames as protected anchors.
                    candidates, removed_duplicates = _deduplicate_candidate_pool(
                        local, original_set, windows, evidence,
                    )
                frames, swaps = rerank(original, candidates, windows, evidence, dedup=False)
                times = [evidence[f][0] for f in frames]
                in_windows = sum(window_for(t, windows) is not None for t in times)
                result = {k: v for k, v in row.items() if not k.startswith("_")}
                result["frame_idx"] = frames if swaps else row["frame_idx"]
                result["e1_diagnostics"] = dict(
                    candidate_fps=len(local) / local_duration if local_duration else 0.0,
                    requested_candidate_fps=row["_fps"], selected_local_window_count=in_windows,
                    selected_new_local_count=len(set(frames) - original_set),
                    selected_outside_windows_count=len(times) - in_windows,
                    selected_temporal_span_sec=times[-1] - times[0], global_anchor_count=len(ids),
                    candidate_count=len(features), encoded_frame_count=len(features),
                    eligible_windows=eligible, swaps=swaps,
                    dense_candidates_before_dedup=len(local),
                    dense_candidates_removed_as_duplicates=removed_duplicates,
                    near_time_pairs_2s=sum(b - a <= 2 for a, b in zip(times, times[1:])),
                    nearby_visual_duplicate_pairs=sum(
                        abs(evidence[f][0] - evidence[g][0]) <= DUPLICATE_SECONDS
                        and float(evidence[f][2] @ evidence[g][2]) >= DUPLICATE_COS
                        for i, f in enumerate(frames) for g in frames[i + 1:]
                    ),
                )
                output[variant].append(result)
            print(f"[{metrics.now()}] completed {len(output['replace'])}/{len(rows)} question={qid} "
                  f"A={len(output['replace'][-1]['e1_diagnostics']['swaps'])} "
                  f"B={len(output['dedup'][-1]['e1_diagnostics']['swaps'])}", flush=True)
    metrics.write_json(out / f"part{rank}.json", output)


def _deduplicate_candidate_pool(local, protected, windows, evidence):
    """Score ordered NMS on dense candidates, before replacement ranking."""
    by_window = {}
    for fid in local:
        if fid in protected:
            continue
        time, score, feature = evidence[fid]
        window = window_for(time, windows)
        if window is not None:
            by_window.setdefault(window, []).append((fid, time, score, feature))
    kept = set()
    removed = 0
    for window, candidates in by_window.items():
        retained = []
        for item in sorted(candidates, key=lambda value: (-value[2], value[1], value[0])):
            fid, time, score, feature = item
            duplicate = any(
                abs(time - old_time) <= DUPLICATE_SECONDS
                and float(feature @ old_feature) >= DUPLICATE_COS
                for _, old_time, _, old_feature in retained
            )
            if duplicate:
                removed += 1
            else:
                retained.append(item)
                kept.add(fid)
    return kept, removed


def idle_gpus(spec, timeout=300):
    until = time.monotonic() + timeout
    while True:
        try:
            e1c.check_gpus(spec)
            # The CUDA driver can briefly report zero utilization before worker
            # teardown finishes. Require a sustained idle reading.
            time.sleep(2)
            return e1c.check_gpus(spec)
        except RuntimeError as error:
            if time.monotonic() >= until:
                raise
            print(f"[{metrics.now()}] waiting for GPUs: {error}", flush=True)
            time.sleep(10)


def score_variant(out, variant, rows, b0_rows, reference, prior, config, gpus, selection_manifest):
    annot = index(rows)
    full = {}
    sources = {}
    changed = []
    for qid, row in annot.items():
        if model_input(row) == model_input(b0_rows[qid]):
            full[qid], sources[qid] = reference[qid], "B0"
        elif qid in prior and model_input(row) == model_input(prior[qid][0]):
            full[qid], sources[qid] = prior[qid][1], "A"
        else:
            changed.append(row)
    target = out / variant
    metrics.write_json(target / "val_qa_selected.json", rows)
    if changed:
        attempt = target / "changed_only"
        ids = sorted(str(r["question_id"]) for r in changed)
        metrics.write_json(attempt / "status.json", {"status": "selection_passed", "question_count": len(ids)})
        # Use the existing proven scoped evaluator; only the question subset changes.
        metrics.write_json(attempt / "config.json", {**config, "question_ids": ids})
        metrics.write_json(attempt / "manifest.json", selection_manifest)
        metrics.write_json(attempt / "adaptive/val_qa_selected.json", changed)
        selected_gpus = ",".join(gpus.split(",")[:len(ids)])
        for retry in range(3):
            idle_gpus(selected_gpus)
            output_name = "evaluation" if retry == 0 else f"evaluation_retry{retry}"
            print(f"[{metrics.now()}] evaluating {variant}: {len(ids)} new inferences, {len(full)} reused", flush=True)
            proc = subprocess.run([
                sys.executable, str(ROOT / "eval/run_adaptive_e1_evaluation.py"),
                "--attempt-dir", str(attempt), "--variant", "adaptive",
                "--output-name", output_name, "--gpus", selected_gpus,
            ], cwd=ROOT, stdout=sys.stdout, stderr=sys.stderr)
            if proc.returncode == 0:
                break
            error = read(attempt / output_name / "status.json").get("error", "")
            if retry == 2 or not (error.startswith(("Physical GPU ", "GPU ")) and "busy" in error):
                proc.check_returncode()
            print(f"[{metrics.now()}] transient GPU preflight rejection: {error}", flush=True)
            time.sleep(5)
        partial = read(attempt / output_name / "report.json")
        results = metrics.read_samples(Path(partial["samples"]), len(ids))
        if set(results) != set(ids) or set(results) & full.keys():
            raise ValueError("Wrong partial inference IDs")
        full.update(results)
        sources.update(dict.fromkeys(ids, "new"))
    if set(full) != set(reference):
        raise ValueError("Missing full-scope predictions")
    report = {
        "inference_sources": dict(Counter(sources.values())),
        "changed_from_b0_count": sum(source != "B0" for source in sources.values()),
        "metrics_percent": metrics.scoped_metrics(full, reference, annot),
        "mean_dense_candidates_before_dedup": float(np.mean([
            r["e1_diagnostics"]["dense_candidates_before_dedup"] for r in rows
        ])),
        "mean_dense_candidates_removed_as_duplicates": float(np.mean([
            r["e1_diagnostics"]["dense_candidates_removed_as_duplicates"] for r in rows
        ])),
        "mean_near_time_pairs": float(np.mean([r["e1_diagnostics"]["near_time_pairs_2s"] for r in rows])),
        "mean_visual_duplicate_pairs": (
            float(np.mean([r["e1_diagnostics"]["nearby_visual_duplicate_pairs"] for r in rows]))
            if all(r["e1_diagnostics"].get("nearby_visual_duplicate_pairs") is not None for r in rows)
            else None
        ),
    }
    metrics.write_json(target / "predictions.json", {
        qid: {"prediction": full[qid], "source": sources[qid]} for qid in sorted(full)
    })
    metrics.write_json(target / "report.json", report)
    return report, {qid: (annot[qid], full[qid]) for qid in full}


def run(args, output, state):
    import torch.multiprocessing as mp

    source = (ROOT / args.e1c).resolve()
    config = read(source / "config.json")
    selection = read(source / "status.json")
    if (config["stage"], config["scope"], selection["status"]) != ("E1c", "dev", "selection_passed"):
        raise ValueError("Expected the completed E1c development selection")
    base = index(read(e1.BASELINE_ANNOTATION))
    acceptance = read(B0 / "acceptance.json")
    ref_path = Path(acceptance["new_samples"])
    if not acceptance["passed"] or metrics.sha(ref_path) != acceptance["new_samples_sha256"]:
        raise ValueError("Frozen B0 sample verification failed")
    cached = metrics.read_samples(ref_path)
    e1c_rows = index(read(source / "adaptive/val_qa_selected.json"))
    if set(e1c_rows) != set(config["question_ids"]) or len(e1c_rows) != 624:
        raise ValueError("E1c development scope does not match")
    rows = []
    dev_videos = set(config["split"]["dev_video_ids"])
    for qid, previous in sorted(e1c_rows.items()):
        row = base[qid]
        if row["video_duration_type"] != "long" or row["videoID"] not in dev_videos:
            raise ValueError(f"Question outside long development scope: {qid}")
        if any(previous[k] != row[k] for k in ("question", "video_name", "granularity", "entity_keywords")):
            raise ValueError(f"E1c and B0 question input differs: {qid}")
        diag = previous["e1_diagnostics"]
        windows = [(w["start_sec"], w["end_sec"]) for w in diag["coarse_windows"]]
        density = e1.density_for_granularity(row["granularity"])
        if abs(density - diag["density_fps"]) > 1e-9 or not windows or any(
            lo >= hi or (i > 0 and windows[i - 1][1] > lo + 1e-9)
            for i, (lo, hi) in enumerate(windows)
        ):
            raise ValueError(f"Invalid E1c windows or density: {qid}")
        rows.append({**row, "_windows": windows, "_fps": density})
    groups = e1c.group_rows(rows)
    if args.smoke:
        # Smoke uses complete videos and covers both granularity extremes.
        picks = []
        for g in (0.1, 0.9):
            picks.append(min((group for group in groups if group not in picks),
                             key=lambda group: min(abs(row["granularity"] - g) for row in group)))
        groups = picks
    wanted = {str(row["question_id"]) for group in groups for row in group}
    reference = {qid: cached[qid] for qid in sorted(wanted)}
    gpus = idle_gpus(args.gpus)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    shards = [[] for _ in gpus]
    for i, group in enumerate(groups):
        shards[i % len(shards)].extend(group)
    paths = []
    for rank, shard in enumerate(shards):
        path = output / f"input.shard{rank}.json"
        metrics.write_json(path, shard)
        paths.append(str(path))
    manifest = {
        "project_commit": metrics.command("git", "rev-parse", "HEAD"), "e1c_selection": str(source),
        "e1c_annotation_sha256": metrics.sha(source / "adaptive/val_qa_selected.json"),
        "b0_annotation_sha256": metrics.sha(e1.BASELINE_ANNOTATION),
        "b0_samples_sha256": metrics.sha(ref_path), "runner_sha256": metrics.sha(Path(__file__)),
        "reranker_sha256": metrics.sha(ROOT / "eval/rerank_local_evidence.py"),
        "cuda_visible_devices": args.gpus, "question_ids": sorted(wanted), "min_gain": MIN_GAIN,
        "duplicate_seconds": DUPLICATE_SECONDS, "duplicate_cosine": DUPLICATE_COS,
    }
    metrics.write_json(output / "manifest.json", manifest)
    state.update(status="selecting", question_count=len(wanted))
    metrics.write_json(output / "status.json", state)
    print(f"[{metrics.now()}] selecting {len(wanted)} questions across {len(groups)} videos", flush=True)
    mp.spawn(worker, args=(paths, str(output)), nprocs=len(gpus))
    results = {variant: [] for variant in VARIANTS}
    for rank in range(len(gpus)):
        for variant, part in read(output / f"part{rank}.json").items():
            results[variant].extend(part)
    for variant in VARIANTS:
        e1c._validate(results[variant], wanted)
        if any(model_input(row)[1:] != model_input(base[str(row["question_id"])])[1:]
               for row in results[variant]):
            raise ValueError("Non-frame model input changed")
        results[variant].sort(key=lambda row: str(row["question_id"]))
    reports, paired = {}, {}
    for variant in VARIANTS:
        state.update(status=f"evaluating_{variant}")
        metrics.write_json(output / "status.json", state)
        reports[variant], paired[variant] = score_variant(
            output, variant, results[variant], base, reference, paired.get("replace", {}), config, args.gpus, manifest
        )
    a = {qid: r[1] for qid, r in paired["replace"].items()}
    b = {qid: r[1] for qid, r in paired["dedup"].items()}
    b_report = reports["dedup"]["metrics_percent"]
    high = b_report["g_high_0_7"]
    gate = not args.smoke and b_report["long"]["delta_pp"] > 0 and high.get("delta_pp", 0) > 0
    metrics.write_json(output / "comparison.json", {
        "scope": "smoke" if args.smoke else "long-development",
        "question_count": len(wanted), "variants": reports,
        "dedup_vs_replace_transitions": metrics.transitions(a, b),
        "dedup_beats_replace": metrics.metric(list(b.values())) > metrics.metric(list(a.values())),
        "accuracy_gate_passed": gate, "holdout_started": False,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1c", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if ROOT not in output.parents:
        raise ValueError("Output must be inside the project")
    output.mkdir(parents=True, exist_ok=False)
    state = dict(stage="E2", status="preflight", runner_pid=os.getpid(), started_at_utc=metrics.now())
    with (output / "run.log").open("w", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            run(args, output, state)
            state.update(status="completed", completed_at_utc=metrics.now())
        except BaseException as error:
            traceback.print_exc()
            state.update(status="failed", error=str(error), completed_at_utc=metrics.now())
        metrics.write_json(output / "status.json", state)
    return 0 if state["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
