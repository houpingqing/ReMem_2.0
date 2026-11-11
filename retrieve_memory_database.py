"""Query a persisted event graph and write question-specific frame/evidence annotations."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from encoder import CLIPDoubleTower
from memory_database import connect, lexical_event_scores, load_video_graph
from multimodal_memory import retrieve_frames


def _unit(x):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    return x / max(float(np.linalg.norm(x)), 1e-12)


def _deterministic_query_feature(question, entities):
    q = np.asarray(question, dtype=np.float32)
    if len(entities) == 0:
        return _unit(q)
    entities = np.asarray(entities, dtype=np.float32)
    q_unit = _unit(q)
    entity_norms = entities / np.maximum(np.linalg.norm(entities, axis=1, keepdims=True), 1e-12)
    scores = entity_norms @ q_unit
    weights = np.exp((scores - scores.max()) * 10.0)
    weights /= weights.sum()
    entity_memory = weights @ entity_norms
    return _unit(0.5 * q_unit + 0.5 * entity_memory)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-path", required=True)
    parser.add_argument("--database", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--clip-model", default="openai/clip-vit-large-patch14-336")
    parser.add_argument("--num-frames", type=int, default=32)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    clip_model = CLIPDoubleTower(model_name=args.clip_model)
    clip_model.clip.to(device).eval()
    clip_model.device = device
    conn = connect(args.database, readonly=True)
    rows = json.loads(Path(args.label_path).read_text(encoding="utf-8"))
    texts = []
    spans = []
    for row in rows:
        start = len(texts)
        keywords = [str(keyword) for keyword in row.get("entity_keywords", [])]
        texts.append(row["question"])
        texts.extend(keywords)
        spans.append((start, len(keywords)))
    text_features = []
    for start in tqdm(range(0, len(texts), 128), desc="Encoding questions/entities"):
        features, _ = clip_model.get_pooled_features(texts[start : start + 128], None)
        text_features.append(features.detach().float().cpu().numpy())
    text_features = np.concatenate(text_features, axis=0)
    graphs = {}
    output = []
    for row_index, row in enumerate(tqdm(rows, desc="SQLite graph retrieval")):
        video_id = str(row.get("videoID") or Path(row["video_name"]).stem)
        if video_id not in graphs:
            graphs[video_id] = load_video_graph(conn, video_id)
        graph = graphs[video_id]
        q_start, keyword_count = spans[row_index]
        query_feature = _deterministic_query_feature(
            text_features[q_start], text_features[q_start + 1 : q_start + 1 + keyword_count]
        )
        lexical = lexical_event_scores(conn, video_id, row["question"])
        for node in graph["nodes"]:
            node["lexical_score"] = lexical.get(int(node["event_id"]), 0.0)
        retrieval = retrieve_frames(graph, query_feature, frame_budget=args.num_frames)
        result = dict(row)
        result["frame_idx"] = retrieval["frame_idx"]
        result["selected_events"] = retrieval["selected_events"]
        result["retrieved_event_summaries"] = retrieval["retrieved_event_summaries"]
        result["retrieved_subtitles"] = retrieval["retrieved_subtitles"]
        video_record = conn.execute(
            "SELECT duration_sec,sample_stride_sec,frame_count,event_count,subtitle_count "
            "FROM videos WHERE video_id=?", (video_id,)
        ).fetchone()
        edge_count = conn.execute("SELECT COUNT(*) FROM edges WHERE video_id=?", (video_id,)).fetchone()[0]
        result["memory_graph_summary"] = {
            "event_nodes": int(video_record["event_count"]),
            "typed_edges": int(edge_count),
            "subtitle_cues": int(video_record["subtitle_count"]),
            "subtitle_matched": int(video_record["subtitle_count"]) > 0,
            "frame_budget": args.num_frames,
            "frame_sample_stride_sec": int(video_record["sample_stride_sec"]),
            "database_backed": True,
            "query_expansion": "cosine_softmax_entity_mean_v1",
        }
        output.append(result)
    conn.close()
    out = Path(args.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("Wrote %d annotations to %s", len(output), out)


if __name__ == "__main__":
    main()
