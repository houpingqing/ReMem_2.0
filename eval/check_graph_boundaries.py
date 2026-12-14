#!/usr/bin/env python3
"""Compare video event boundaries without running question answering."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.run_graph_egojev import (
    CLIP, LABELS, LONG_THRESHOLD_SECONDS, VIDEO_ROOT, build_graph, write_json,
)


def make_preview(reader, fps, boundaries, output):
    candidates = boundaries[1:-1]
    if not candidates:
        return []
    indices = np.unique(np.linspace(0, len(candidates) - 1, min(6, len(candidates)), dtype=int))
    reviewed = [candidates[index] for index in indices]
    offsets = (-12, -4, 4, 12)
    frame_ids = [max(0, min(len(reader) - 1, round((t + delta) * fps)))
                 for t in reviewed for delta in offsets]
    frames = reader.get_batch(frame_ids).asnumpy()
    sheet = Image.new("RGB", (640, 110 * len(reviewed)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, timestamp in enumerate(reviewed):
        for col, offset in enumerate(offsets):
            image = Image.fromarray(frames[row * len(offsets) + col])
            image.thumbnail((160, 90))
            sheet.paste(image, (160 * col, 110 * row))
            draw.text((160 * col + 3, 110 * row + 91), f"{timestamp:.1f}s {offset:+d}s", fill="black")
    sheet.save(output)
    return reviewed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video-ids", nargs="+", required=True)
    args = parser.parse_args()

    from decord import VideoReader, cpu
    import torch
    from encoder import CLIPDoubleTower

    lookup = {row["videoID"]: row for row in json.loads(LABELS.read_text())}
    rows = [lookup[video_id] for video_id in args.video_ids]
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_grad_enabled(False)
    device = torch.device("cuda:0")
    clip = CLIPDoubleTower(str(CLIP))
    clip.clip.to(device).eval()
    clip.device = device
    results = []
    for row in rows:
        video_id = row["videoID"]
        reader = VideoReader(str(VIDEO_ROOT / row["video_name"]), ctx=cpu(0), num_threads=1)
        fps = float(reader.get_avg_fps())
        duration = len(reader) / fps
        old = build_graph(reader, video_id, duration, fps, clip, "legacy")
        new = build_graph(reader, video_id, duration, fps, clip, "long-context")
        old_starts = [node["start_sec"] for node in old["nodes"]]
        new_starts = [node["start_sec"] for node in new["nodes"]]
        if duration >= LONG_THRESHOLD_SECONDS:
            assert new_starts[0] == 0 and new["nodes"][-1]["end_sec"] == duration
            assert all(left["end_sec"] == right["start_sec"]
                       for left, right in zip(new["nodes"], new["nodes"][1:]))
            reviewed = make_preview(reader, fps, [*new_starts, duration], args.output / f"{video_id}.jpg")
        else:
            assert old_starts == new_starts and old["edges"] == new["edges"]
            reviewed = []
        results.append({
            "video_id": video_id, "duration_type": row["video_duration_type"], "duration_sec": duration,
            "legacy_events": len(old_starts), "context_events": len(new_starts),
            "legacy_starts_sec": old_starts, "context_starts_sec": new_starts, "preview_sec": reviewed,
        })
        write_json(args.output / "report.json", results)
        print(f"{video_id} {row['video_duration_type']} {duration:.0f}s: {len(old_starts)} -> {len(new_starts)}", flush=True)


if __name__ == "__main__":
    main()
