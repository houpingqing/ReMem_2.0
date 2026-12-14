"""Event-level visual/subtitle memory graph for VideoMME ReMem experiments."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from event_boundary import detect_event_boundaries
from subtitle_utils import align_cues_to_intervals, searchable_subtitle_text


def _unit_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values[None, :]
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def _subtitle_chunks(cues: list[dict], max_words: int = 48) -> list[dict]:
    """Group adjacent speech cues into short text chunks with time attributes."""
    chunks: list[dict] = []
    words: list[str] = []
    start = end = None

    def flush() -> None:
        nonlocal words, start, end
        if words:
            chunks.append({"start_sec": float(start), "end_sec": float(end), "text": " ".join(words)})
        words, start, end = [], None, None

    for cue in cues:
        text = searchable_subtitle_text([cue], max_chars=400)
        if not text:
            continue
        cue_words = text.split()
        if words and len(words) + len(cue_words) > max_words:
            flush()
        if start is None:
            start = cue["start_sec"]
        end = cue["end_sec"]
        while cue_words:
            capacity = max_words - len(words)
            words.extend(cue_words[:capacity])
            cue_words = cue_words[capacity:]
            if len(words) >= max_words:
                flush()
                if cue_words:
                    start, end = cue["start_sec"], cue["end_sec"]
    flush()
    return chunks


def _encode_text_batches(clip_model, texts: list[str], batch_size: int = 64) -> np.ndarray:
    vectors = []
    for start in range(0, len(texts), batch_size):
        text_features, _ = clip_model.get_pooled_features(texts[start : start + batch_size], None)
        if hasattr(text_features, "detach"):
            text_features = text_features.detach().float().cpu().numpy()
        vectors.append(np.asarray(text_features, dtype=np.float32))
    if not vectors:
        return np.empty((0, 0), dtype=np.float32)
    return _unit_rows(np.concatenate(vectors, axis=0))


def build_event_graph(
    frame_features: np.ndarray,
    frame_ids: Iterable[int],
    frame_times_sec: Iterable[float],
    subtitle_cues: Iterable[dict],
    clip_model,
    *,
    duration_sec: float,
    penalty: float = 5.0,
    min_event_samples: int = 5,
    boundary_stride: int = 5,
    visual_neighbors: int = 3,
    subtitle_neighbors: int = 2,
    boundary_offsets: list[int] | None = None,
) -> dict:
    """Build event nodes with subtitle/frame data as attributes, not nodes."""
    features = _unit_rows(np.asarray(frame_features))
    ids = np.asarray(list(frame_ids), dtype=np.int64)
    times = np.asarray(list(frame_times_sec), dtype=np.float64)
    if features.ndim != 2 or len(features) != len(ids) or len(ids) != len(times):
        raise ValueError("features, frame_ids and frame_times_sec must have matching lengths")
    if len(ids) == 0:
        raise ValueError("cannot build a graph for a video with no sampled frames")
    if np.any(np.diff(times) < 0):
        raise ValueError("frame features and timestamps must be in chronological order")

    bounds = boundary_offsets
    if bounds is None:
        bounds = detect_event_boundaries(
            features, penalty=penalty, min_size=min_event_samples, temporal_stride=boundary_stride,
        )
    elif not bounds or bounds[0] != 0 or bounds[-1] != len(times) or any(
        left >= right for left, right in zip(bounds, bounds[1:])
    ):
        raise ValueError("Event offsets must partition the frame sequence")
    intervals = []
    event_ranges = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        start_sec = float(times[start])
        end_sec = float(min(duration_sec, times[end - 1] + 1.0))
        if boundary_offsets is not None:
            start_sec = float((times[start - 1] + times[start]) / 2) if start else 0.0
            end_sec = float((times[end - 1] + times[end]) / 2) if end < len(times) else duration_sec
        if end_sec <= start_sec:
            end_sec = min(float(duration_sec), start_sec + 1.0)
        intervals.append((start_sec, end_sec))
        event_ranges.append((start, end, start_sec, end_sec))

    cues_by_event = align_cues_to_intervals(subtitle_cues, intervals)
    nodes = []
    flat_chunks = []
    for event_id, ((start, end, start_sec, end_sec), cues) in enumerate(zip(event_ranges, cues_by_event)):
        event_feature = _unit_rows(features[start:end].mean(axis=0))[0]
        chunks = _subtitle_chunks(cues)
        node = {
            "event_id": event_id,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "frame_positions": list(range(start, end)),
            "frame_ids": ids[start:end].astype(int).tolist(),
            "visual_feature": event_feature,
            "subtitle_cues": cues,
            "subtitle_text": searchable_subtitle_text(cues, max_chars=6000),
            "subtitle_chunks": chunks,
            "subtitle_feature": None,
        }
        node["_chunk_start"] = len(flat_chunks)
        flat_chunks.extend(chunks)
        nodes.append(node)

    chunk_features = _encode_text_batches(clip_model, [x["text"] for x in flat_chunks])
    for node in nodes:
        start = node.pop("_chunk_start")
        end = start + len(node["subtitle_chunks"])
        node["subtitle_chunk_features"] = chunk_features[start:end]
        if end > start:
            node["subtitle_feature"] = _unit_rows(chunk_features[start:end].mean(axis=0))[0]

    edges = []

    def add_undirected(left: int, right: int, relation: str, weight: float) -> None:
        if left == right or weight <= 0:
            return
        edges.append({"source": left, "target": right, "relation": relation, "weight": float(weight)})
        edges.append({"source": right, "target": left, "relation": relation, "weight": float(weight)})

    for i in range(len(nodes) - 1):
        gap = max(0.0, nodes[i + 1]["start_sec"] - nodes[i]["end_sec"])
        add_undirected(i, i + 1, "temporal_adjacent", float(np.exp(-gap / 5.0)))

    visual = np.stack([node["visual_feature"] for node in nodes])
    visual_sim = visual @ visual.T
    for i in range(len(nodes)):
        candidates = np.argsort(visual_sim[i])[::-1]
        added = 0
        for j in candidates:
            if i == j:
                continue
            add_undirected(i, int(j), "visual_similar", max(0.0, float(visual_sim[i, j])))
            added += 1
            if added >= visual_neighbors:
                break

    with_subtitles = [i for i, node in enumerate(nodes) if node["subtitle_feature"] is not None]
    if len(with_subtitles) > 1:
        subtitle_matrix = np.stack([nodes[i]["subtitle_feature"] for i in with_subtitles])
        subtitle_sim = subtitle_matrix @ subtitle_matrix.T
        for local_i, event_i in enumerate(with_subtitles):
            candidates = np.argsort(subtitle_sim[local_i])[::-1]
            added = 0
            for local_j in candidates:
                if local_i == local_j:
                    continue
                event_j = with_subtitles[int(local_j)]
                add_undirected(event_i, event_j, "subtitle_similar", max(0.0, float(subtitle_sim[local_i, local_j])))
                added += 1
                if added >= subtitle_neighbors:
                    break

    # Deduplicate undirected duplicates while keeping the strongest edge.
    unique = {}
    for edge in edges:
        key = (min(edge["source"], edge["target"]), max(edge["source"], edge["target"]), edge["relation"])
        unique[key] = max(unique.get(key, 0.0), edge["weight"])
    edges = []
    for (left, right, relation), weight in unique.items():
        edges.extend(
            [
                {"source": left, "target": right, "relation": relation, "weight": weight},
                {"source": right, "target": left, "relation": relation, "weight": weight},
            ]
        )

    return {"nodes": nodes, "edges": edges, "frame_features": features, "frame_ids": ids, "frame_times_sec": times}


def _ppr(graph: dict, seed: np.ndarray, relation_weights: dict, steps: int = 3, restart: float = 0.6) -> np.ndarray:
    count = len(graph["nodes"])
    if count <= 1:
        return np.ones(count, dtype=np.float64)
    transition = np.zeros((count, count), dtype=np.float64)
    for edge in graph["edges"]:
        weight = edge["weight"] * relation_weights.get(edge["relation"], 1.0)
        transition[edge["source"], edge["target"]] += max(0.0, weight)
    row_sum = transition.sum(axis=1, keepdims=True)
    transition = np.divide(transition, row_sum, out=np.zeros_like(transition), where=row_sum > 0)
    dangling = (row_sum[:, 0] == 0)
    transition[dangling] = seed
    score = seed.copy()
    for _ in range(max(0, steps)):
        score = restart * seed + (1.0 - restart) * (transition.T @ score)
        total = score.sum()
        if total > 0:
            score /= total
    return score


def retrieve_frames(
    graph: dict,
    query_feature: np.ndarray,
    *,
    frame_budget: int = 32,
    relation_weights: dict | None = None,
    ppr_steps: int = 3,
    restart: float = 0.6,
    max_subtitle_chunks: int = 12,
    max_subtitle_chars: int = 2400,
    evidence_only: bool = False,
) -> dict:
    """Retrieve query-relevant events, frames and subtitle attributes."""
    if frame_budget < 1:
        raise ValueError("frame_budget must be positive")
    q = _unit_rows(np.asarray(query_feature, dtype=np.float32))[0]
    nodes = graph["nodes"]
    frame_features = graph["frame_features"]
    visual_event = np.array([float(node["visual_feature"] @ q) for node in nodes])
    visual_event = np.clip((visual_event + 1.0) / 2.0, 0.0, 1.0)
    subtitle_event = np.zeros(len(nodes), dtype=np.float64)
    summary_event = np.zeros(len(nodes), dtype=np.float64)
    lexical_event = np.asarray([float(node.get("lexical_score", 0.0)) for node in nodes], dtype=np.float64)
    has_subtitle = np.zeros(len(nodes), dtype=bool)
    for i, node in enumerate(nodes):
        if node["subtitle_feature"] is not None:
            subtitle_event[i] = np.clip((float(node["subtitle_feature"] @ q) + 1.0) / 2.0, 0.0, 1.0)
            has_subtitle[i] = True
        if node.get("summary_feature") is not None:
            summary_event[i] = np.clip((float(node["summary_feature"] @ q) + 1.0) / 2.0, 0.0, 1.0)
    seed_score = np.where(
        has_subtitle,
        0.42 * visual_event + 0.33 * summary_event + 0.20 * subtitle_event + 0.05 * lexical_event,
        0.58 * visual_event + 0.37 * summary_event + 0.05 * lexical_event,
    )
    seed = np.maximum(seed_score, 1e-8)
    seed /= seed.sum()
    weights = relation_weights or {"temporal_adjacent": 0.45, "visual_similar": 0.30, "subtitle_similar": 0.25}
    graph_score = _ppr(graph, seed, weights, steps=ppr_steps, restart=restart)
    combined_event = np.where(
        has_subtitle,
        0.38 * visual_event + 0.27 * summary_event + 0.15 * subtitle_event + 0.05 * lexical_event + 0.15 * graph_score,
        0.50 * visual_event + 0.30 * summary_event + 0.05 * lexical_event + 0.15 * graph_score,
    )

    ranked_events = sorted(range(len(nodes)), key=lambda i: (-combined_event[i], nodes[i]["start_sec"]))
    top_events = ranked_events[: min(8, len(ranked_events))]
    retrieved_event_summaries = [
        {
            "event_id": int(event_id),
            "start_sec": float(nodes[event_id]["start_sec"]),
            "end_sec": float(nodes[event_id]["end_sec"]),
            "text": str(nodes[event_id].get("summary_text") or ""),
            "score": float(combined_event[event_id]),
        }
        for event_id in top_events
        if nodes[event_id].get("summary_text")
    ][:6]
    subtitle_candidates = []
    for event_id in top_events:
        node = nodes[event_id]
        vectors = node["subtitle_chunk_features"]
        for chunk_idx, chunk in enumerate(node["subtitle_chunks"]):
            if len(vectors):
                relevance = float(np.clip((vectors[chunk_idx] @ q + 1.0) / 2.0, 0.0, 1.0))
            else:
                relevance = float(combined_event[event_id])
            subtitle_candidates.append(
                {
                    "event_id": event_id,
                    "start_sec": chunk["start_sec"],
                    "end_sec": chunk["end_sec"],
                    "text": chunk["text"],
                    "score": relevance,
                }
            )
    subtitle_candidates.sort(key=lambda x: (-x["score"], x["start_sec"]))
    retrieved_subtitles = []
    chars = 0
    for cue in subtitle_candidates:
        cost = len(cue["text"])
        if len(retrieved_subtitles) >= max_subtitle_chunks or chars + cost > max_subtitle_chars:
            continue
        retrieved_subtitles.append(cue)
        chars += cost

    evidence = {
        "retrieved_event_summaries": retrieved_event_summaries,
        "retrieved_subtitles": retrieved_subtitles,
        "event_scores": [float(x) for x in combined_event],
    }
    if evidence_only:
        return evidence

    frame_query = np.clip((frame_features @ q + 1.0) / 2.0, 0.0, 1.0)
    frame_event_score = np.zeros(len(frame_features), dtype=np.float64)
    for i, node in enumerate(nodes):
        frame_event_score[node["frame_positions"]] = combined_event[i]
    frame_score = 0.65 * frame_query + 0.35 * frame_event_score

    selected_positions = []
    selected_set = set()
    # Reserve one frame for each of the highest scoring events before filling
    # the remaining budget globally, reducing single-event overconcentration.
    for event_id in ranked_events[:frame_budget]:
        positions = nodes[event_id]["frame_positions"]
        if positions:
            best = max(positions, key=lambda pos: (frame_score[pos], -pos))
            if best not in selected_set:
                selected_positions.append(best)
                selected_set.add(best)
    for position in np.argsort(frame_score)[::-1]:
        position = int(position)
        if position not in selected_set:
            selected_positions.append(position)
            selected_set.add(position)
        if len(selected_positions) >= min(frame_budget, len(frame_features)):
            break
    selected_positions = sorted(selected_positions[:frame_budget])

    selected_events = []
    selected_event_ids = sorted({
        next(i for i, node in enumerate(nodes) if pos in node["frame_positions"])
        for pos in selected_positions
    })
    for event_id in selected_event_ids:
        node = nodes[event_id]
        selected_events.append(
            {
                "event_id": event_id,
                "start_sec": node["start_sec"],
                "end_sec": node["end_sec"],
                "score": float(combined_event[event_id]),
                "frame_ids": [int(graph["frame_ids"][pos]) for pos in node["frame_positions"]],
                "subtitle_text": node["subtitle_text"][:800],
                "summary_text": str(node.get("summary_text") or ""),
            }
        )

    return {
        "frame_positions": selected_positions,
        "frame_idx": [int(graph["frame_ids"][pos]) for pos in selected_positions],
        "frame_scores": [float(frame_score[pos]) for pos in selected_positions],
        "selected_events": selected_events,
        **evidence,
    }
