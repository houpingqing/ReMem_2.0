"""Question-time coarse-to-fine frame selection over a persisted ReMem graph."""

from __future__ import annotations

from collections import defaultdict, OrderedDict
from pathlib import Path

import numpy as np

from memory_database import connect, load_video_graph
from multimodal_memory import retrieve_frames


class RuntimeGranularitySelector:
    """Retrieve graph events, sample the source video locally, and return <=32 PIL frames."""

    def __init__(self, database, video_root, device, clip_model_name="openai/clip-vit-large-patch14-336",
                 frame_budget=32, roi_count=4, visual_cosine=0.97, duplicate_seconds=2.0):
        import torch
        from encoder import CLIPDoubleTower

        self.database = Path(database).expanduser().resolve()
        self.video_root = Path(video_root).expanduser().resolve()
        if not self.database.is_file():
            raise FileNotFoundError(f"Runtime ReMem graph database not found: {self.database}")
        self.conn = connect(self.database, readonly=True)
        self.device = torch.device(device)
        self.frame_budget = int(frame_budget)
        self.roi_count = int(roi_count)
        self.visual_cosine = float(visual_cosine)
        self.duplicate_seconds = float(duplicate_seconds)
        self.graph_cache = OrderedDict()
        self.graph_cache_size = 2
        self.clip = CLIPDoubleTower(model_name=clip_model_name)
        self.clip.clip.to(self.device).eval()
        self.clip.device = self.device

        metadata = {
            row["key"]: row["value"]
            for row in self.conn.execute("SELECT key,value FROM metadata WHERE key IN ('sampling_fps','clip_model')")
        }
        if metadata and metadata.get("sampling_fps") not in ("1", "1.0"):
            raise ValueError(f"Expected a 1 FPS runtime graph; database metadata says {metadata['sampling_fps']}")

    @staticmethod
    def density(granularity):
        value = min(1.0, max(0.0, float(granularity)))
        return 0.1 + 0.9 * value

    def _graph(self, video_id):
        if video_id in self.graph_cache:
            self.graph_cache.move_to_end(video_id)
            return self.graph_cache[video_id]
        record = self.conn.execute(
            "SELECT sample_stride_sec FROM videos WHERE video_id=?", (video_id,)
        ).fetchone()
        if record is None:
            raise KeyError(f"Video {video_id} is absent from runtime graph database")
        if int(record["sample_stride_sec"]) != 1:
            raise ValueError(
                f"Video {video_id} graph uses {record['sample_stride_sec']}s sampling; runtime selector requires 1s"
            )
        graph = load_video_graph(self.conn, video_id)
        self.graph_cache[video_id] = graph
        while len(self.graph_cache) > self.graph_cache_size:
            self.graph_cache.popitem(last=False)
        return graph

    def _window_frame_ids(self, reader, video_path, windows, fps):
        actual_fps = float(reader.get_avg_fps())
        if not np.isfinite(actual_fps) or actual_fps <= 0 or not len(reader):
            raise ValueError(f"Invalid video FPS: {video_path}")
        candidates = set()
        for start, end in windows:
            step = 1.0 / max(float(fps), 1e-9)
            times = np.arange(float(start), float(end) + 1e-9, step, dtype=np.float64)
            if not len(times):
                times = np.asarray([start], dtype=np.float64)
            ids = np.rint(times * actual_fps).astype(np.int64)
            ids = np.clip(ids, 0, len(reader) - 1)
            candidates.update(ids.tolist())
        return candidates, actual_fps

    @staticmethod
    def _decode(reader, frame_ids):
        from PIL import Image

        return [Image.fromarray(image).convert("RGB")
                for image in reader.get_batch(frame_ids).asnumpy()]

    def _score(self, query, vectors, granularity, duration):
        import torch
        import torch.nn.functional as F
        from frame_select import build_memory_graph, graph_reasoning

        pooled = torch.as_tensor(np.asarray(vectors), dtype=torch.float32, device=self.device)
        pooled = F.normalize(pooled, p=2, dim=-1)
        q = torch.as_tensor(np.asarray(query), dtype=torch.float32, device=self.device).reshape(1, -1)
        q = F.normalize(q, p=2, dim=-1)
        cosine = F.cosine_similarity(q, pooled, dim=-1)
        nodes, adjacency = build_memory_graph(pooled, K=None, alpha=0.5)
        importance = graph_reasoning(q, nodes, adjacency)
        weighted = torch.sum((pooled @ nodes.T) * importance.reshape(1, -1), dim=1)
        alpha = 1.0 - 0.5 * float(granularity) * np.exp(-1e-4 * float(duration))
        scores = alpha * cosine + (1.0 - alpha) * weighted
        return pooled, scores.detach().float().cpu().numpy()

    def _deduplicate(self, rows, vectors, scores):
        order = sorted(range(len(rows)), key=lambda i: (-float(scores[i]), rows[i][0]))
        kept = []
        nearby = defaultdict(list)
        bucket_width = max(self.duplicate_seconds, 1e-9)
        for idx in order:
            _, timestamp = rows[idx]
            bucket = int(timestamp // bucket_width)
            if any(
                abs(timestamp - rows[old][1]) <= self.duplicate_seconds
                and float(vectors[idx] @ vectors[old]) >= self.visual_cosine
                for neighbor in (bucket - 1, bucket, bucket + 1)
                for old in nearby.get(neighbor, ())
            ):
                continue
            kept.append(idx)
            nearby[bucket].append(idx)
        return kept

    def _cluster_budget(self, pooled, scores, timestamps, budget):
        import torch
        from frame_select import finch_cluster

        n = len(scores)
        if budget <= 0:
            return []
        if n <= budget:
            return sorted(range(n), key=lambda i: timestamps[i])
        count = min(150, n)
        top = torch.as_tensor(np.argsort(scores)[-count:][::-1].copy(), dtype=torch.long, device=self.device)
        selected = finch_cluster(
            pooled[top], top, torch.as_tensor(scores, device=self.device)[top], budget
        ).detach().cpu().tolist()
        selected = sorted(set(map(int, selected)), key=lambda i: (-float(scores[i]), timestamps[i]))[:budget]
        if len(selected) < budget:
            for idx in np.argsort(scores)[::-1].tolist():
                if idx not in selected:
                    selected.append(int(idx))
                if len(selected) >= budget:
                    break
        return sorted(selected, key=lambda i: timestamps[i])

    def select(self, doc, annotation, video_path):
        """Return sampled source images and compact per-question selection diagnostics."""
        import torch
        from decord import VideoReader, cpu
        from frame_select_v2 import _deterministic_query_feature, _encode_frames

        video_id = str(doc.get("videoID") or Path(video_path).stem)
        graph = self._graph(video_id)
        query_texts = [str(doc["question"])] + [
            str(item) for item in annotation.get("entity_keywords", [])
        ]
        with torch.inference_mode():
            text_features, _ = self.clip.get_pooled_features(query_texts, None)
        text_features = text_features.detach().float()
        question_feature = text_features[:1]
        entity_features = [text_features[i : i + 1] for i in range(1, len(text_features))]
        query = _deterministic_query_feature(question_feature, entity_features)
        query = query.detach().float().cpu().numpy().reshape(-1)
        query /= max(float(np.linalg.norm(query)), 1e-12)

        retrieval = retrieve_frames(graph, query, frame_budget=self.frame_budget)
        event_order = sorted(
            range(len(graph["nodes"])),
            key=lambda i: (-float(retrieval["event_scores"][i]), float(graph["nodes"][i]["start_sec"])),
        )[:self.roi_count]
        windows = [
            (float(graph["nodes"][i]["start_sec"]), float(graph["nodes"][i]["end_sec"]))
            for i in event_order
        ]
        granularity = float(annotation.get("granularity", 0.5))
        density = self.density(granularity)
        reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        local_ids, source_fps = self._window_frame_ids(reader, video_path, windows, density)
        indexed = {int(fid): feature for fid, feature in zip(graph["frame_ids"], graph["frame_features"])
                   if 0 <= int(fid) < len(reader)}
        local_only = sorted(local_ids - indexed.keys())
        features = dict(indexed)
        with torch.inference_mode():
            for start in range(0, len(local_only), 32):
                ids = local_only[start : start + 32]
                features.update(zip(ids, _encode_frames(self._decode(reader, ids), self.clip, batch_size=32)))
        frame_ids = sorted(features)
        candidate_rows = [(fid, fid / source_fps) for fid in frame_ids]
        vectors = np.stack([features[fid] for fid in frame_ids])
        pooled, scores = self._score(
            query, vectors, granularity, float(annotation.get("duration", doc.get("duration_sec", 0)))
        )
        kept = self._deduplicate(candidate_rows, vectors, scores)
        # Reserve coverage across the timeline using deduplicated index frames.
        # The remaining slots are allocated from the joint candidate pool.
        coverage_bins = max(1, self.frame_budget // 4)
        span = max(len(reader), 1)
        anchors = {}
        for i in kept:  # Descending relevance.
            fid = frame_ids[i]
            if fid in indexed:
                anchors.setdefault(min(coverage_bins - 1, fid * coverage_bins // span), i)
        coverage = set(anchors.values())
        remaining = sorted(i for i in kept if i not in coverage)
        chosen = self._cluster_budget(
            pooled[remaining], scores[remaining], [candidate_rows[i][1] for i in remaining],
            self.frame_budget - len(coverage),
        )
        selected_ids = sorted(frame_ids[i] for i in coverage.union(remaining[j] for j in chosen))
        output = self._decode(reader, selected_ids)
        info = {
            "video_id": video_id,
            "granularity": granularity,
            "fine_sampling_fps": density,
            "roi_intervals_sec": windows,
            "candidate_count": len(candidate_rows),
            "local_candidate_count": len(local_ids),
            "deduplicated_count": len(kept),
            "coverage_frame_count": len(coverage),
            "selected_local_only_count": sum(fid not in indexed for fid in selected_ids),
            "selected_frame_ids": selected_ids,
            "retrieved_subtitles": retrieval["retrieved_subtitles"],
        }
        return output, info

    def close(self):
        self.conn.close()
