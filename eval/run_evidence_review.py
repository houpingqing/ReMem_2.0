#!/usr/bin/env python3
"""A+: review existing E2-A candidate swaps without generating new candidates."""
import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import run_adaptive_e1_evaluation as metrics
from eval import run_adaptive_e1c as e1c
from eval import run_evidence_rerank as e2
from eval.rerank_local_evidence import window_for

PROMPT = """Compare the two still images as possible evidence for the video question below.
Do not answer the video question or guess what occurs between these images.
Pick an image only if it has clearer, directly visible evidence that helps distinguish the options.
If both images are similarly useful, neither is useful, or the claim requires motion, sequence,
or counting across the video that you cannot verify in either image, select U.
Reply with exactly one letter: A (first image), B (second image), or U (uncertain/tie).

Question: {question}
Options:
{options}"""
MIN_GRANULARITY = 0.7
REVIEW_MAX_PIXELS = 336 * 336


def judge_request(row, swap, images):
    key = f"{row['question_id']}:{swap['old']}:{swap['new']}"
    order = ("new", "old") if hashlib.sha256(key.encode()).digest()[0] & 1 else ("old", "new")
    content = []
    for label, name in zip("AB", order):
        content.extend([{"type": "text", "text": f"Image {label} at {swap[name + '_sec']:.2f} seconds:"},
                        {"type": "image", "image": images[name]}])
    content.append({"type": "text", "text": PROMPT.format(
        question=row["question"], options="\n".join(row["options"]))})
    return [{"role": "user", "content": content}], order


def parse_vote(text, order):
    match = re.fullmatch(r"([ABU])\.?", text.strip(), flags=re.IGNORECASE)
    return order["AB".index(match[1].upper())] if match and match[1].upper() in "AB" else "uncertain"


def apply_votes(row, baseline, swaps, decisions):
    original = {int(f) for f in baseline["frame_idx"]}
    expected = (original - {s["old"] for s in swaps}) | {s["new"] for s in swaps}
    if expected != set(row["frame_idx"]) or len(swaps) != len(decisions):
        raise ValueError(f"Recorded swaps do not reconstruct A: {row['question_id']}")
    kept = [s for s, decision in zip(swaps, decisions) if decision == "new"]
    selected = (original - {s["old"] for s in kept}) | {s["new"] for s in kept}
    if len(selected) != len(original):
        raise ValueError(f"Frame budget changed for {row['question_id']}")
    return sorted(selected), kept


def review_worker(rank, groups, out):
    from decord import VideoReader, cpu
    from PIL import Image
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    with (Path(out) / f"review{rank}.log").open("w", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        torch.cuda.set_device(rank)
        device = f"cuda:{rank}"
        print(f"Loading review model on CUDA rank {rank}", flush=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            metrics.MODEL, torch_dtype=torch.bfloat16, device_map={"": device}, local_files_only=True,
        ).eval()
        processor = AutoProcessor.from_pretrained(metrics.MODEL, local_files_only=True)
        records = {}
        total = sum(len(g) for g in groups[rank])
        for group in groups[rank]:
            reader = VideoReader(str(e2.e1.VIDEO_ROOT / group[0]["video_name"]), ctx=cpu(0), num_threads=1)
            fps = float(reader.get_avg_fps())
            for row in group:
                qid = str(row["question_id"])
                swaps = row["e1_diagnostics"]["swaps"]
                frame_ids = sorted({s[k] for s in swaps for k in ("old", "new")})
                pixels = {f: Image.fromarray(im).convert("RGB")
                          for f, im in zip(frame_ids, reader.get_batch(frame_ids).asnumpy())}
                votes = []
                for swap in swaps:
                    images = {k: pixels[swap[k]] for k in ("old", "new")}
                    messages, order = judge_request(row, swap, images)
                    ordered = [images[k] for k in order]
                    # Preserve aspect ratio. The same pixel budget applies to both sides.
                    for i, frame in enumerate(ordered):
                        if frame.width * frame.height > REVIEW_MAX_PIXELS:
                            scale = (REVIEW_MAX_PIXELS / (frame.width * frame.height)) ** 0.5
                            size = tuple(max(28, round(d * scale)) for d in frame.size)
                            ordered[i] = frame.resize(size, Image.Resampling.LANCZOS)
                    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                          processor_kwargs={"enable_thinking": False})
                    inputs = processor(text=[prompt], images=ordered, return_tensors="pt").to(device)
                    with torch.inference_mode():
                        ids = model.generate(**inputs, max_new_tokens=6, do_sample=False, temperature=None,
                                             top_p=None, top_k=None)
                    answer = processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:],
                                                    skip_special_tokens=True)[0]
                    votes.append({"old": swap["old"], "new": swap["new"], "order": order,
                                  "response": answer, "decision": parse_vote(answer, order)})
                records[qid] = {"fps": fps, "votes": votes}
                print(f"[{metrics.now()}] reviewed {len(records)}/{total} {qid} "
                      f"{dict(Counter(v['decision'] for v in votes))}", flush=True)
        metrics.write_json(Path(out) / f"review{rank}.json", records)


def wait_gpus(spec, max_gpus):
    candidates = [int(x) for x in spec.split(",")]
    if not candidates or len(candidates) != len(set(candidates)) or not set(candidates) <= {0, 1, 2, 3}:
        raise ValueError("Only use physical GPUs from 0,1,2,3")
    until = time.monotonic() + 4 * 3600
    while True:
        report = e2.e1._parse_gpu_report(e2.e1._gpu_report())
        idle = [g for g in candidates if g in report and int(report[g][2]) <= 512 and int(report[g][3]) <= 10]
        if idle:
            spec = ",".join(map(str, idle[:max_gpus]))
            try:
                e1c.check_gpus(spec)
                time.sleep(2)
                e1c.check_gpus(spec)
                return spec
            except RuntimeError:
                pass
        if time.monotonic() >= until:
            raise RuntimeError("No authorized GPU became available in four hours")
        print(f"[{metrics.now()}] waiting for an idle physical GPU from {candidates}", flush=True)
        time.sleep(30)


def run(args, out, state):
    import torch.multiprocessing as mp

    source = (ROOT / args.source).resolve()
    manifest = e2.read(source / "manifest.json")
    baseline = e2.index(e2.read(e2.e1.BASELINE_ANNOTATION))
    acceptance = e2.read(e2.B0 / "acceptance.json")
    baseline_path = Path(acceptance["new_samples"])
    if (not acceptance["passed"] or metrics.sha(baseline_path) != acceptance["new_samples_sha256"]
            or metrics.sha(e2.e1.BASELINE_ANNOTATION) != manifest["b0_annotation_sha256"]
            or e2.read(source / "status.json")["status"] != "completed"):
        raise ValueError("A or B0 verification failed")
    reference = metrics.read_samples(baseline_path)
    a_path = source / "replace/val_qa_selected.json"
    predictions_path = source / "replace/predictions.json"
    a_rows = e2.index(e2.read(a_path))
    a_predictions = {qid: item["prediction"] for qid, item in e2.read(predictions_path).items()}
    config = e2.read(Path(manifest["e1c_selection"]) / "config.json")
    expected = set(config["question_ids"])
    if not (len(expected) == 624 and expected == set(a_rows) == set(a_predictions) == set(manifest["question_ids"])):
        raise ValueError("A development scope differs from E1c")
    high = [qid for qid in sorted(expected) if float(a_rows[qid]["granularity"]) >= MIN_GRANULARITY]
    if len(high) != 159:
        raise ValueError("High granularity scope differs from the frozen proposal")
    review = [qid for qid in high if a_rows[qid]["e1_diagnostics"]["swaps"]]
    if args.smoke:
        review = review[:3]
    report_ids = review if args.smoke else sorted(expected)
    a_predictions = {qid: a_predictions[qid] for qid in report_ids}
    prior = {qid: (a_rows[qid], a_predictions[qid]) for qid in report_ids}
    reference = {qid: reference[qid] for qid in report_ids}
    if any(e2.model_input(a_rows[q])[1:] != e2.model_input(baseline[q])[1:] for q in report_ids):
        raise ValueError("A changed model inputs other than frame indices")
    metadata = {
        "project_commit": metrics.command("git", "rev-parse", "HEAD"), "stage": "A+",
        "source": str(source), "a_annotation_sha256": metrics.sha(a_path),
        "a_predictions_sha256": metrics.sha(predictions_path), "b0_samples_sha256": metrics.sha(baseline_path),
        "runner_sha256": metrics.sha(Path(__file__)), "prompt": PROMPT,
        "granularity_min": MIN_GRANULARITY, "review_max_pixels": REVIEW_MAX_PIXELS,
        "report_question_ids": report_ids, "review_question_ids": review,
    }
    metrics.write_json(out / "manifest.json", metadata)
    state.update(status="waiting_for_gpu", question_count=len(report_ids), review_count=len(review),
                 pair_count=sum(len(a_rows[q]["e1_diagnostics"]["swaps"]) for q in review))
    metrics.write_json(out / "status.json", state)
    groups = e1c.group_rows([a_rows[q] for q in review])
    gpus = wait_gpus(args.gpus, min(len(groups), 1 if args.smoke else 4))
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    shards = [[] for _ in gpus.split(",")]
    for i, group in enumerate(groups):
        shards[i % len(shards)].append(group)
    state.update(status="reviewing", review_gpus=gpus)
    metrics.write_json(out / "status.json", state)
    mp.spawn(review_worker, args=(shards, str(out)), nprocs=len(shards))
    records = {}
    for rank in range(len(shards)):
        part = e2.read(out / f"review{rank}.json")
        if records.keys() & part.keys():
            raise ValueError("Review shards overlapped")
        records.update(part)
    if set(records) != set(review):
        raise ValueError("Review IDs differ")
    rows = []
    vote_counts = Counter()
    for qid in report_ids:
        row = dict(a_rows[qid])
        if qid in records:
            record = records[qid]
            diag = dict(row["e1_diagnostics"])
            swaps, votes = diag["swaps"], record["votes"]
            if [(s["old"], s["new"]) for s in swaps] != [(v["old"], v["new"]) for v in votes]:
                raise ValueError(f"Votes do not match swap inputs: {qid}")
            decisions = [v["decision"] for v in votes]
            vote_counts.update(decisions)
            frames, kept = apply_votes(row, baseline[qid], swaps, decisions)
            if frames != row["frame_idx"]:
                row["frame_idx"] = frames
                fps = record["fps"]
                times = [f / fps for f in frames]
                count = sum(window_for(t, diag["eligible_windows"]) is not None for t in times)
                if count != diag["selected_local_window_count"]:
                    raise ValueError(f"Review changed the within-window budget: {qid}")
                diag.update(swaps=kept, selected_new_local_count=len(kept),
                            selected_temporal_span_sec=times[-1] - times[0],
                            near_time_pairs_2s=sum(b-a <= 2 for a, b in zip(times, times[1:])),
                            nearby_visual_duplicate_pairs=None)
                row["e1_diagnostics"] = diag
        rows.append(row)
    e1c._validate(rows, set(report_ids))
    metrics.write_json(out / "review_votes.json", records)
    need_eval = [row for row in rows if all(e2.model_input(row) != e2.model_input(old)
                for old in (baseline[str(row["question_id"])], a_rows[str(row["question_id"])]))]
    state.update(status="evaluating", changed_inference_count=len(need_eval))
    metrics.write_json(out / "status.json", state)
    gpus = wait_gpus(args.gpus, min(len(need_eval), 1 if args.smoke else 4)) if need_eval else gpus
    report, paired = e2.score_variant(out, "review", rows, baseline, reference, prior, config, gpus, metadata)
    actual = {qid: pair[1] for qid, pair in paired.items()}
    vs_a = metrics.scoped_metrics(actual, a_predictions, e2.index(rows))
    gate = not args.smoke and vs_a["g_high_0_7"]["delta_pp"] > 0 and vs_a["long"]["delta_pp"] >= 0
    metrics.write_json(out / "comparison.json", {
        "scope": "smoke" if args.smoke else "long-development",
        "reviewed_questions": len(review), "pair_decisions": dict(vote_counts),
        "changed_from_a_count": sum(e2.model_input(row) != e2.model_input(a_rows[str(row["question_id"])]) for row in rows),
        "vs_b0": report, "vs_a": vs_a, "accuracy_gate_passed": gate, "holdout_started": False,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = (ROOT / args.output).resolve()
    if ROOT not in out.parents:
        raise ValueError("Output must be inside project")
    out.mkdir(parents=True, exist_ok=False)
    state = {"stage": "A+", "started_at_utc": metrics.now(), "runner_pid": os.getpid(), "status": "preflight"}
    metrics.write_json(out / "status.json", state)
    with (out / "run.log").open("w", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            run(args, out, state)
            state.update(status="completed", completed_at_utc=metrics.now())
        except Exception as error:
            traceback.print_exc()
            state.update(status="failed", error=str(error), completed_at_utc=metrics.now())
        metrics.write_json(out / "status.json", state)
    return 0 if state["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
