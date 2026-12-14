#!/usr/bin/env python3
"""Build a VideoMME frame annotation using EgoJev VLM decision readout."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASELINE = ROOT / "results/adaptive_granularity_v1/B0/val_qa_selected.json"
ACCEPTANCE = ROOT / "results/adaptive_granularity_v1/B0/acceptance.json"
VIDEO_ROOT = ROOT / "VideoMME/videos"
MODEL_PATH = "/mnt/d/hpq/models/Qwen3-VL-8B-Instruct"
COARSE_COUNT = 32
WINDOW_COUNT = 4
REFINED_WINDOWS = 3
FRAME_BUDGET = 32
THUMBNAIL_MAX_PIXELS = 224 * 224


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def groups(rows: list[dict]) -> list[list[dict]]:
    by_video: OrderedDict[str, list[dict]] = OrderedDict()
    for row in rows:
        key = str(row.get("videoID") or Path(row["video_name"]).stem)
        by_video.setdefault(key, []).append(row)
    return list(by_video.values())


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = np.maximum(values, 0.0)
    total = float(values.sum())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Cannot normalize an empty or invalid probability vector")
    return values / total


def combine_coarse_fine(coarse: np.ndarray, fine_by_window: dict[int, np.ndarray]) -> np.ndarray:
    """Apply EgoJev's window-mass-preserving refinement and geometric fusion."""
    coarse = normalize(coarse)
    per_window = COARSE_COUNT // WINDOW_COUNT
    fine_per_window = COARSE_COUNT
    fine = np.zeros(WINDOW_COUNT * fine_per_window, dtype=np.float64)
    for window in range(WINDOW_COUNT):
        c0, c1 = window * per_window, (window + 1) * per_window
        f0, f1 = window * fine_per_window, (window + 1) * fine_per_window
        window_mass = float(coarse[c0:c1].sum())
        if window in fine_by_window:
            local = normalize(fine_by_window[window])
            fine[f0:f1] = local * window_mass
        else:
            # Preserve coarse-bin structure, splitting each bin across its four children.
            fine[f0:f1] = np.repeat(coarse[c0:c1] / (fine_per_window // per_window),
                                    fine_per_window // per_window)
    parent = np.repeat(coarse, WINDOW_COUNT)
    fused = np.sqrt(np.maximum(parent, 0.0) * np.maximum(fine, 0.0))
    return normalize(fused)


def quantile_times(probabilities: np.ndarray, budget: int, duration: float) -> np.ndarray:
    p = normalize(probabilities)
    cumulative = np.r_[0.0, np.cumsum(p)]
    cumulative[-1] = 1.0
    levels = (np.arange(budget) + 0.5) / budget
    bins = np.searchsorted(cumulative[1:], levels, side="left")
    fraction = (levels - cumulative[bins]) / p[bins]
    return (bins + fraction) * duration / len(p)


def _gpu_report() -> dict[int, tuple[int, int, int]]:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    result = {}
    for line in output.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 4:
            result[int(parts[0])] = (int(parts[1]), int(parts[2]), int(parts[3]))
    return result


def check_gpus(gpu_ids: list[int], allow_shared: bool = False) -> None:
    report = _gpu_report()
    busy = {gpu: report.get(gpu) for gpu in gpu_ids
            if gpu not in report or report[gpu][2] < 32768 or (not allow_shared and (report[gpu][0] > 512 or report[gpu][1] > 10))}
    if busy:
        raise RuntimeError(f"Requested GPUs lack available capacity (used MiB, utilization %, free MiB): {busy}")


def _decode(reader, fps: float, duration: float, starts: np.ndarray, ends: np.ndarray | None = None):
    from PIL import Image

    if ends is None:
        times = (np.asarray(starts, dtype=np.float64) + 0.5) * duration / len(starts)
    else:
        starts = np.asarray(starts, dtype=np.float64)
        ends = np.asarray(ends, dtype=np.float64)
        times = starts + (ends - starts) * 0.5
    ids = np.rint(times * fps).astype(np.int64)
    ids = np.clip(ids, 0, len(reader) - 1)
    unique_ids = sorted(set(map(int, ids.tolist())))
    decoded = reader.get_batch(unique_ids).asnumpy()
    by_id = {fid: Image.fromarray(frame).convert("RGB") for fid, frame in zip(unique_ids, decoded)}
    return [by_id[int(fid)] for fid in ids], ids, ids.astype(np.float64) / fps


def _readout(model, processor, tokenizer, question, options, images, device, *,
             segment_times=None, selection_instruction="Which segment shows the visual evidence needed to answer the question?"):
    import torch
    from qwen_vl_utils import process_vision_info

    labels = list(range(1, len(images) + 1))
    option_text = "\n".join(str(x) for x in (options or []))
    content = []
    for index, (label, image) in enumerate(zip(labels, images)):
        timestamp = f" (at {segment_times[index]:.1f}s)" if segment_times is not None else ""
        content.extend([
            {"type": "text", "text": f"Segment {label}{timestamp}:\n"},
            {"type": "image", "image": image, "max_pixels": THUMBNAIL_MAX_PIXELS,
             "min_pixels": 56 * 56},
        ])
    content.append({
        "type": "text",
        "text": (
            "\nQuestion: " + question + "\nOptions:\n" + option_text +
            "\n" + selection_instruction + " Choose exactly one segment number in brackets."
        ),
    })
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        processor_kwargs={"enable_thinking": False},
    )
    text += "Segment: ["
    prefix = tokenizer.encode(text, add_special_tokens=False)
    continuations = []
    for label in labels:
        full = tokenizer.encode(text + f"{label}]", add_special_tokens=False)
        if full[:len(prefix)] != prefix:
            raise ValueError("Segment label changes the tokenized assistant prefix")
        continuations.append(tuple(full[len(prefix):]))

    image_inputs, video_inputs = process_vision_info(messages, image_patch_size=16)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        return_tensors="pt", do_resize=False,
    ).to(device)
    prompt_length = inputs.input_ids.shape[-1]
    scores = {}

    with torch.inference_mode():
        output = model(**inputs, use_cache=True, logits_to_keep=1)
        cache = output.past_key_values

        def score_suffixes(logits, suffixes, depth, score, pos):
            log_probs = logits[0, -1].float().log_softmax(dim=-1)
            branches = {}
            for index, tokens in suffixes:
                branches.setdefault(tokens[depth], []).append((index, tokens))
            token_scores = log_probs[list(branches)].tolist()
            for (token, branch), token_score in zip(branches.items(), token_scores):
                total = score + token_score
                if len(branch[0][1]) == depth + 1:
                    scores[branch[0][0]] = total
                    continue
                step = model(
                    input_ids=inputs.input_ids.new_tensor([[token]]),
                    past_key_values=cache,
                    cache_position=inputs.input_ids.new_tensor([pos]),
                    use_cache=True,
                    logits_to_keep=1,
                )
                score_suffixes(step.logits, branch, depth + 1, total, pos + 1)
                cache.crop(pos)

        try:
            score_suffixes(output.logits, list(enumerate(continuations)), 0, 0.0, prompt_length)
        finally:
            # Break the recursive closure so the video prompt's GPU cache dies on return.
            del score_suffixes

    ordered = np.asarray([scores[i] for i in range(len(labels))])
    return normalize(np.exp(ordered - ordered.max()))


def _select_question(row, video_path, model, processor, tokenizer, device, reader, fps, duration):
    coarse_starts = np.arange(COARSE_COUNT, dtype=np.float64)
    coarse_images, coarse_ids, coarse_times = _decode(reader, fps, duration, coarse_starts)
    pc = _readout(model, processor, tokenizer, str(row["question"]), row.get("options"),
                     coarse_images, device)
    coarse_per_window = COARSE_COUNT // WINDOW_COUNT
    window_mass = np.asarray([
        pc[i * coarse_per_window:(i + 1) * coarse_per_window].sum()
        for i in range(WINDOW_COUNT)
    ])
    refined = sorted(range(WINDOW_COUNT), key=lambda w: (-float(window_mass[w]), w))[:REFINED_WINDOWS]
    fine_probs = {}
    for window in range(WINDOW_COUNT):
        starts = np.arange(COARSE_COUNT, dtype=np.float64) + window * COARSE_COUNT
        # Map each local fine bin to a position in the full video timeline.
        bin_starts = starts * duration / (WINDOW_COUNT * COARSE_COUNT)
        bin_ends = (starts + 1.0) * duration / (WINDOW_COUNT * COARSE_COUNT)
        segment_ids = np.rint(((bin_starts + bin_ends) * 0.5) * fps).astype(np.int64)
        segment_ids = np.clip(segment_ids, 0, len(reader) - 1)
        if window not in refined:
            continue
        unique_ids = sorted(set(map(int, segment_ids.tolist())))
        frames = reader.get_batch(unique_ids).asnumpy()
        from PIL import Image
        image_by_id = {fid: Image.fromarray(frame).convert("RGB") for fid, frame in zip(unique_ids, frames)}
        images = [image_by_id[int(fid)] for fid in segment_ids]
        fine_probs[window] = _readout(
            model, processor, tokenizer, str(row["question"]), row.get("options"),
            images, device,
        )
    pstar = combine_coarse_fine(pc, fine_probs)
    budget = min(FRAME_BUDGET, len(reader))
    targets = np.clip(np.rint(quantile_times(pstar, budget, duration) * fps), 0, len(reader) - 1)
    # Resolve source-frame rounding collisions locally while keeping frame order.
    chosen = []
    for i, target in enumerate(targets):
        lower = chosen[-1] + 1 if chosen else 0
        upper = len(reader) - (budget - i)
        chosen.append(min(max(int(target), lower), upper))
    return chosen, {
        "coarse_window_mass": [float(x) for x in window_mass],
        "refined_windows": refined,
        "coarse_probabilities": [float(x) for x in pc],
        "fine_window_probabilities": {str(k): [float(x) for x in v] for k, v in fine_probs.items()},
        "fused_probabilities": [float(x) for x in pstar],
        "selected_timestamps_sec": [round(float(fid / fps), 3) for fid in chosen],
        "frame_budget": FRAME_BUDGET,
    }


def _worker(rank: int, gpu_ids: list[int], shards: list[list[list[dict]]], output: str) -> None:
    import torch
    import torch.multiprocessing as mp
    from decord import VideoReader, cpu
    from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    processor = AutoProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map=f"cuda:{rank}",
        attn_implementation="sdpa", local_files_only=True,
    ).eval()
    part_path = Path(output) / f"part{rank}.json"
    diag_path = Path(output) / f"diagnostics{rank}.jsonl"
    selected_rows = []
    total_videos = len(shards[rank])
    with diag_path.open("w", encoding="utf-8", buffering=1) as diag:
        for index, group in enumerate(shards[rank], 1):
            video_name = str(group[0].get("video_name") or f"{group[0]['videoID']}.mp4")
            video_path = VIDEO_ROOT / video_name
            reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
            fps = float(reader.get_avg_fps())
            if fps <= 0 or len(reader) <= 0:
                raise ValueError(f"Invalid video: {video_path}")
            duration = len(reader) / fps
            for row in group:
                frame_idx, debug = _select_question(
                    row, video_path, model, processor, tokenizer, device, reader, fps, duration,
                )
                updated = dict(row)
                updated["frame_idx"] = frame_idx
                selected_rows.append(updated)
                diag.write(json.dumps({"question_id": row["question_id"], **debug}, ensure_ascii=False) + "\n")
            part_path.write_text(json.dumps(selected_rows, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"[GPU {gpu_ids[rank]}] video={group[0]['videoID']} questions={len(group)} "
                  f"progress={index}/{total_videos}", flush=True)
            del reader
            torch.cuda.empty_cache()
    del model, processor, tokenizer
    torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt-dir", required=True)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--max-videos", type=int, default=0,
                        help="Diagnostic subset only; zero processes the full 900-video set")
    parser.add_argument("--allow-shared-gpus", action="store_true")
    args = parser.parse_args()
    attempt = (ROOT / args.attempt_dir).resolve()
    out = attempt / "selection"
    if ROOT not in attempt.parents or out.exists():
        raise ValueError("Selection output must be new and remain inside the project")
    gpu_ids = [int(x) for x in args.gpus.split(",")]
    if not gpu_ids or len(gpu_ids) != len(set(gpu_ids)):
        raise ValueError("GPU IDs must be unique")
    check_gpus(gpu_ids, args.allow_shared_gpus)
    acceptance = json.loads(ACCEPTANCE.read_text())
    baseline = json.loads(BASELINE.read_text())
    if not acceptance.get("passed") or len(baseline) != 2700:
        raise RuntimeError("Frozen B0 acceptance gate failed")
    out.mkdir(parents=True)
    all_groups = groups(baseline)
    if args.max_videos:
        all_groups = all_groups[:args.max_videos]
    shards = [[] for _ in gpu_ids]
    for i, group in enumerate(all_groups):
        shards[i % len(shards)].append(group)
    manifest = {
        "stage": "EgoJev selection",
        "baseline_annotation": str(BASELINE), "baseline_sha256": sha(BASELINE),
        "baseline_acceptance": str(ACCEPTANCE), "baseline_acceptance_sha256": sha(ACCEPTANCE),
        "model": MODEL_PATH, "gpus": gpu_ids, "scope_video_count": len(all_groups),
        "question_count": sum(map(len, all_groups)), "coarse_segments": COARSE_COUNT,
        "windows": WINDOW_COUNT, "refined_windows": REFINED_WINDOWS,
        "answer_frame_budget": FRAME_BUDGET, "thumbnail_max_pixels": THUMBNAIL_MAX_PIXELS,
        "label_assignment": "numeric labels 1-32, full continuation including closing bracket",
        "fusion": "normalized geometric mean sqrt(Pc[parent] * Pf[fine])",
        "frame_placement": "32 midpoint probability quantiles; unique source frames",
        "gold_answer_used_by_selector": False,
        "project_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }
    write_json(out / "manifest.json", manifest)
    write_json(out / "status.json", {"status": "selecting", "stage": "VLM coarse-to-fine localization",
                                      "question_count": manifest["question_count"],
                                      "video_count": len(all_groups), "gpus": gpu_ids})
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"
    try:
        mp = __import__("torch.multiprocessing", fromlist=["spawn"])
        mp.spawn(_worker, args=(gpu_ids, shards, str(out)), nprocs=len(gpu_ids), join=True)
        merged = []
        for rank in range(len(gpu_ids)):
            part = out / f"part{rank}.json"
            if part.exists():
                merged.extend(json.loads(part.read_text()))
        expected_ids = {str(row["question_id"]) for group in all_groups for row in group}
        if len(merged) != len(expected_ids) or {str(r["question_id"]) for r in merged} != expected_ids:
            raise RuntimeError("Selected annotation rows differ from the requested question set")
        original_by_id = {str(row["question_id"]): row for row in baseline}
        for row in merged:
            old = original_by_id[str(row["question_id"])]
            for key, value in old.items():
                if key != "frame_idx" and row.get(key) != value:
                    raise RuntimeError(f"Selector changed frozen annotation field {key}: {row['question_id']}")
            if not row.get("frame_idx") or len(row["frame_idx"]) > FRAME_BUDGET:
                raise RuntimeError(f"Invalid frame budget for {row['question_id']}")
        baseline_order = {str(row["question_id"]): i for i, row in enumerate(baseline)}
        merged.sort(key=lambda row: baseline_order[str(row["question_id"])])
        selected_path = out / "val_qa_selected.json"
        write_json(selected_path, merged)
        manifest["selected_annotation"] = str(selected_path)
        manifest["selected_annotation_sha256"] = sha(selected_path)
        write_json(out / "manifest.json", manifest)
        write_json(out / "status.json", {"status": "selection_passed", "stage": "VLM coarse-to-fine localization",
                                          "question_count": len(merged), "video_count": len(all_groups),
                                          "selected_annotation": str(selected_path)})
        print(f"Selection passed: {len(merged)} questions -> {selected_path}", flush=True)
        return 0
    except BaseException as error:
        write_json(out / "status.json", {"status": "failed", "error": str(error)})
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
