"""Build question-specific VideoMME evidence from the video and transcript."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product
import re

import numpy as np

from frame_select_v2 import _deterministic_query_feature
from multimodal_memory import _encode_text_batches, _unit_rows
from subtitle_utils import searchable_subtitle_text

from eval.run_egojev_selection import FRAME_BUDGET, _readout


WINDOW_LIMIT = 4
FRAMES_PER_WINDOW = 8
SUBTITLE_LIMIT = 12
SUBTITLE_CHAR_LIMIT = 2400
STOP_WORDS = frozenset(
    "a an and are as at be been by can did do does for from had has have he her him how i "
    "in is it its of on or she so than that the their them then there these they this those "
    "to was were what when where which who will with would you your video".split()
)


def _terms(text):
    return [word for word in re.findall(r"[^\W_]+", text.casefold()) if word not in STOP_WORDS]


def _relative(scores):
    if not len(scores):
        return scores
    low, high = np.median(scores), np.max(scores)
    return np.clip((scores - low) / max(float(high - low), 1e-6), 0.0, 1.0)


@dataclass
class TranscriptIndex:
    chunks: list[dict]
    embeddings: np.ndarray
    terms: list[Counter]
    lengths: np.ndarray
    idf: dict

    @classmethod
    def build(cls, cues, clip):
        chunks = []
        end_index = 0
        next_start = -1.0
        for start_index, cue in enumerate(cues):
            start = cue["start_sec"]
            if start < next_start:
                continue
            end_index = max(end_index, start_index + 1)
            while end_index < len(cues) and cues[end_index]["start_sec"] < start + 15:
                end_index += 1
            text = searchable_subtitle_text(cues[start_index:end_index], max_chars=450)
            if not text:
                continue
            chunks.append({"start_sec": start, "end_sec": cues[end_index - 1]["end_sec"], "text": text})
            next_start = start + 7.5
        terms = [Counter(_terms(chunk["text"])) for chunk in chunks]
        frequency = Counter(term for chunk in terms for term in chunk)
        idf = {
            term: float(np.log1p((len(chunks) - count + 0.5) / (count + 0.5)))
            for term, count in frequency.items()
        }
        return cls(chunks, _encode_text_batches(clip, [chunk["text"] for chunk in chunks]),
                   terms, np.array([sum(chunk.values()) for chunk in terms]), idf)

    def score(self, query, feature):
        if not self.chunks:
            return np.empty(0), np.empty(0)
        normalizer = 1.2 * (0.25 + 0.75 * self.lengths / max(float(self.lengths.mean()), 1.0))
        lexical = np.zeros(len(self.chunks))
        for term in set(_terms(query)) & self.idf.keys():
            counts = np.fromiter((chunk[term] for chunk in self.terms), dtype=float)
            lexical += self.idf[term] * 2.2 * counts / (counts + normalizer)
        semantic = _relative(self.embeddings @ feature)
        if np.any(lexical):
            return 0.55 * semantic + 0.45 * _relative(lexical), lexical
        return semantic, lexical


@dataclass(frozen=True)
class QuestionPlan:
    kind: str
    anchors: tuple[str, ...] = ()
    relation: str | None = None


def plan_question(question, task_type):
    # Protect the text inside quoted event names when looking for a temporal connector.
    quoted = tuple(re.findall(r'["“]([^"”]+)["”]', question))
    if len(quoted) >= 2 and re.search(r"\bbetween\b", question, re.I):
        return QuestionPlan("temporal", quoted[:2], "between")
    between = re.search(r"\bbetween\s+(.{6,}?)\s+and\s+(.{6,}?)(?:[?;]|$)", question, re.I | re.S)
    if between and task_type.startswith("Temporal"):
        return QuestionPlan("temporal", tuple(part.strip() for part in between.groups()), "between")
    enumerated = re.split(r"(?:^|\n|\s)(?:[①②③④⑤⑥]|\([a-fA-F1-6]\)|[1-6][.)])\s*", question)
    if len(enumerated) >= 3 and re.search(r"\b(order|sequence|chronolog\w*)\b", enumerated[0], re.I):
        return QuestionPlan("temporal", tuple(part.strip(" \n.;") for part in enumerated[1:5]))
    relation = re.search(r"\b(before|after)\b\s+([^,?;]{6,})(?=[,?;]|$)", question, re.I)
    if relation and (task_type.startswith("Temporal") or re.search(r"\b(what|which)\b", question, re.I)):
        return QuestionPlan("temporal", (relation[2].strip(),), relation[1].lower())
    if task_type.startswith("Temporal") or re.search(r"\b(chronolog\w*|sequence of events)\b", question, re.I):
        return QuestionPlan("temporal")
    if task_type == "Information Synopsis" or re.search(r"\b(main theme|main topic|throughout the video)\b", question, re.I):
        return QuestionPlan("overview")
    return QuestionPlan("detail")


@dataclass(frozen=True)
class Hit:
    time: float
    score: float
    lexical: float = 0.0
    corroborated: bool = False


def _distinct_hits(times, scores, *, limit, spacing, lexical=None):
    peaks = []
    for idx in np.argsort(-scores, kind="stable"):
        time = float(times[idx])
        if all(abs(time - hit.time) >= spacing for hit in peaks):
            peaks.append(Hit(time, float(scores[idx]), float(lexical[idx]) if lexical is not None else 0.0))
            if len(peaks) == limit:
                break
    return peaks


def _visual_scores(graph, feature):
    scores = _relative(graph["frame_features"] @ feature)
    nodes = graph["nodes"]
    event_scores = _relative(np.stack([node["visual_feature"] for node in nodes]) @ feature)
    for node, score in zip(nodes, event_scores):
        positions = node["frame_positions"]
        scores[positions] = 0.85 * scores[positions] + 0.15 * score
    return scores


def _find_anchors(plan, features, graph, transcript, subtitle_times, duration, *, adaptive=False):
    choices = []
    for query, feature in zip(plan.anchors, features):
        scores, lexical = transcript.score(query, feature)
        if adaptive:
            visual_times = graph["frame_times_sec"]
            visual_scores = _visual_scores(graph, feature)
            radius = min(15.0, max(3.0, duration / 18))
            hits = _distinct_hits(visual_times, visual_scores, limit=3, spacing=radius)
            words = set(_terms(query))
            for hit in _distinct_hits(subtitle_times, scores, limit=4, spacing=radius, lexical=lexical):
                nearby = np.abs(visual_times - hit.time) <= radius
                subtitle_index = int(np.argmin(np.abs(subtitle_times - hit.time)))
                matched = words & transcript.terms[subtitle_index].keys()
                confirmed = (len(matched) >= min(2, len(words)) and bool(matched)
                             and np.any(nearby) and float(visual_scores[nearby].max()) >= 0.7)
                hits.append(Hit(hit.time, hit.score * 0.85 + 0.3 * confirmed,
                                hit.lexical, bool(confirmed)))
            hits = sorted(hits, key=lambda hit: -hit.score)[:3]
        elif np.any(lexical):
            # Give an explicit event phrase priority over a similar-looking shot.
            supported = np.flatnonzero(lexical >= 0.6 * lexical.max())
            hits = _distinct_hits(subtitle_times[supported], scores[supported], limit=3, spacing=12,
                                  lexical=lexical[supported])
        else:
            hits = _distinct_hits(graph["frame_times_sec"], _visual_scores(graph, feature),
                                  limit=3, spacing=min(12, duration / 6))
        if hits:
            choices.append(hits)
    if not choices:
        return []
    combinations = list(product(*choices))
    if plan.relation == "between" and len(choices) == 2:
        ordered = [pair for pair in combinations if pair[1].time - pair[0].time >= 5]
        if ordered:
            return list(max(ordered, key=lambda pair: sum(hit.score for hit in pair)))
    return list(max(combinations, key=lambda hits: sum(hit.score for hit in hits)
                    + 0.12 * sum(abs(left.time - right.time) >= 10
                                 for i, left in enumerate(hits) for right in hits[i + 1:])))


def _scope(plan, anchors, duration, *, adaptive=False):
    supported = all(hit.corroborated if adaptive else hit.lexical for hit in anchors)
    if len(anchors) == 2 and plan.relation == "between" and supported:
        begin, end = sorted(hit.time for hit in anchors)
        if end - begin >= 5:
            return max(0, begin - 8), min(duration, end + 8)
    if len(anchors) == 1 and supported:
        if plan.relation == "after":
            return max(0, anchors[0].time - 6), duration
        if plan.relation == "before":
            return 0.0, min(duration, anchors[0].time + 6)
    return 0.0, duration


def _centers(plan, anchors, scope, visual, subtitles, coarse, duration, *, adaptive=False):
    spacing = min(25.0, max(3.0, duration / 8))
    lower, upper = scope
    # A directional question needs evidence just before or after the landmark.
    shift = 0 if adaptive else {"before": -10, "after": 10}.get(plan.relation, 0)
    chosen = [
        Hit(min(max(hit.time + shift, lower), upper), 1.0, hit.lexical) for hit in anchors
    ]
    candidates = [hit for hit in sorted([*visual, *subtitles, *coarse], key=lambda hit: -hit.score)
                  if lower <= hit.time <= upper]
    if plan.kind == "overview":
        edges = np.linspace(0, duration, WINDOW_LIMIT + 1)
        for start, end in zip(edges[:-1], edges[1:]):
            local = [hit for hit in candidates if start <= hit.time < end]
            chosen.append(local[0] if local else Hit((start + end) / 2, 0.4))
        return chosen
    # Give each modality room in the candidate set; horizontal ranking cannot suppress a route.
    for route in (visual, subtitles, coarse):
        hit = next((hit for hit in route if lower <= hit.time <= upper and
                    all(abs(hit.time - other.time) >= spacing for other in chosen)), None)
        if hit is not None and len(chosen) < WINDOW_LIMIT:
            chosen.append(hit)
    for hit in candidates:
        if len(chosen) >= WINDOW_LIMIT:
            break
        if all(abs(hit.time - other.time) >= spacing for other in chosen):
            chosen.append(hit)
    return chosen[:WINDOW_LIMIT] or [Hit((lower + upper) / 2, 0.5)]


def _local_frames(centers, graph, frame_count, fps, duration, scope, *, sequence=False):
    ends = [node["end_sec"] for node in graph["nodes"]]
    step = min(2.0, max(0.25, duration / 32))
    buckets = []
    for hit in centers:
        event = min(int(np.searchsorted(ends, hit.time, side="right")), len(ends) - 1)
        node = graph["nodes"][event]
        start = max(scope[0], node["start_sec"] - 4, hit.time - 4 * step)
        end = min(scope[1], node["end_sec"] + 4, hit.time + 4 * step)
        if sequence:
            # Include the transition across an event boundary and the landmark itself.
            start = max(0.0, hit.time - 4 * step)
            end = min(duration, hit.time + 4 * step)
            times = np.r_[np.linspace(start, hit.time, 4, endpoint=False),
                          np.linspace(hit.time, end, 4)]
        else:
            times = np.linspace(start, max(start, end), FRAMES_PER_WINDOW)
        buckets.append(np.unique(np.rint(times * fps).astype(int).clip(0, frame_count - 1)).tolist())
    return buckets


def _coverage_budget(row, plan, anchors, visual, subtitles, coarse, duration):
    base = {"short": 16, "medium": 12, "long": 8}[row["video_duration_type"]]
    task = row.get("task_type", "")
    whole_clip = plan.kind == "overview" or (
        task == "Counting Problem" and not plan.anchors and not re.search(
            r"\b(?:before|after|while|when|at the (?:start|end))\b", row["question"], re.I
        )
    )
    radius = min(30.0, max(4.0, duration / 24))
    consensus = bool(coarse and any(
        route and abs(coarse[0].time - route[0].time) <= radius for route in (visual, subtitles)
    ))
    uncertain = (len(anchors) != len(plan.anchors)
                 or any(not hit.corroborated for hit in anchors) or not consensus)
    if whole_clip:
        return max(16, min(24, base + 4))
    if uncertain:
        return min(24, base + 4)
    return base


def _assemble_frames(plan, centers, buckets, scores, frame_count, fps, duration, anchor_count, *,
                     coverage=None, sequence=False):
    budget = min(FRAME_BUDGET, frame_count)
    global_count = min(coverage if coverage is not None else (16 if plan.kind == "overview" else 8), budget)
    global_ids = np.rint((np.arange(global_count) + 0.5) * duration / global_count * fps).astype(int)
    selected = set(global_ids.clip(0, frame_count - 1).tolist())
    ranked = [sorted(bucket, key=lambda fid: (-scores[fid], fid)) for bucket in buckets]
    # Reserve separate evidence for each mentioned event before awarding extra frames by score.
    reserved = (budget - global_count) // len(ranked) if plan.kind == "overview" else 3
    if sequence:
        for center, bucket in zip(centers, ranked):
            anchor_frame = round(center.time * fps)
            # Reserve a frame on each side before filling by relevance.
            for side in (-1, 1):
                best = next((fid for fid in bucket if (fid - anchor_frame) * side > 0), None)
                if best is not None and len(selected) < budget:
                    selected.add(best)
            if len(selected) < budget:
                selected.add(min(bucket, key=lambda fid: (abs(fid - anchor_frame), -scores[fid])))
    for index, bucket in enumerate(ranked):
        quota = reserved if plan.kind == "overview" or index < anchor_count else 2
        for fid in [fid for fid in bucket if fid not in selected][:max(0, min(quota, budget - len(selected)))]:
            selected.add(fid)
    if not sequence and plan.relation in {"after", "before"} and anchor_count and len(selected) < budget:
        # The shifted window searches for the answer, while this frame marks the landmark itself.
        offset = 10 if plan.relation == "after" else -10
        landmark = round((centers[0].time - offset) * fps)
        selected.add(max(0, min(frame_count - 1, landmark)))
    local = sorted(scores, key=lambda fid: (-scores[fid], fid))
    backfill = np.linspace(0, frame_count - 1, min(frame_count, budget * 2), dtype=int).tolist()
    for fid in [*local, *backfill]:
        if len(selected) == budget:
            break
        selected.add(fid)
    return sorted(selected)


def _assemble_subtitles(transcript, subtitle_times, scores, anchor_times, centers, scope):
    if not len(scores):
        return []
    lower, upper = scope
    in_scope = (subtitle_times >= lower) & (subtitle_times <= upper)
    available = np.flatnonzero(in_scope)
    preferred = []
    for time in [*anchor_times, *(hit.time for hit in centers)]:
        local = available[np.abs(subtitle_times[available] - time) <= 13]
        if len(local):
            preferred.append(int(local[np.argmax(scores[local])]))
    ordered = [*preferred, *sorted(available, key=lambda i: -scores[i])]
    selected = []
    used = set()
    chars = 0
    for idx in ordered:
        if idx in used:
            continue
        chunk = transcript.chunks[idx]
        start, end = chunk["start_sec"], chunk["end_sec"]
        if any(max(0, min(end, item["end_sec"]) - max(start, item["start_sec"]))
               >= 0.55 * min(end - start, item["end_sec"] - item["start_sec"]) for item in selected):
            continue
        cost = len(chunk["text"])
        if chars + cost <= SUBTITLE_CHAR_LIMIT:
            selected.append({**chunk, "score": float(scores[idx])})
            used.add(idx)
            chars += cost
        if len(selected) >= SUBTITLE_LIMIT:
            break
    return sorted(selected, key=lambda chunk: chunk["start_sec"])


def select_question(row, reader, fps, duration, graph, transcript, coarse_images, model, processor, tokenizer, device, clip, *,
                    adaptive=False):
    from PIL import Image

    question, options = row["question"], row["options"]
    plan = plan_question(question, row.get("task_type", ""))
    keywords = row.get("entity_keywords") or []
    texts = [question, *keywords, *plan.anchors]
    vectors, _ = clip.get_pooled_features(texts, None)
    keyword_end = 1 + len(keywords)
    keyword_vectors = list(vectors[1:keyword_end].split(1)) if keywords else []
    query = _deterministic_query_feature(vectors[:1], keyword_vectors).cpu().numpy()
    query = _unit_rows(query)[0]
    anchor_features = _unit_rows(vectors[keyword_end:].detach().float().cpu().numpy())

    subtitle_times = np.array([(chunk["start_sec"] + chunk["end_sec"]) / 2 for chunk in transcript.chunks])
    subtitle_scores, lexical = transcript.score(question + " " + " ".join(keywords), query)
    visual_scores = _visual_scores(graph, query)
    spacing = min(24.0, max(2.0, duration / 10))
    visual = _distinct_hits(graph["frame_times_sec"], visual_scores, limit=8, spacing=spacing)
    subtitles = _distinct_hits(subtitle_times, subtitle_scores, limit=8, spacing=spacing, lexical=lexical)
    coarse_scores = _readout(model, processor, tokenizer, question, options, coarse_images, device)
    coarse_times = (np.arange(len(coarse_scores)) + 0.5) / len(coarse_scores) * duration
    coarse = _distinct_hits(coarse_times, _relative(coarse_scores), limit=8, spacing=spacing)

    anchors = _find_anchors(plan, anchor_features, graph, transcript, subtitle_times, duration, adaptive=adaptive)
    scope = _scope(plan, anchors, duration, adaptive=adaptive)
    centers = _centers(plan, anchors, scope, visual, subtitles, coarse, duration, adaptive=adaptive)
    sequence = adaptive and (plan.kind == "temporal" or row.get("task_type") in {
        "Action Recognition", "Action Reasoning",
    })
    coverage = _coverage_budget(row, plan, anchors, visual, subtitles, coarse, duration) if adaptive else None
    buckets = _local_frames(centers, graph, len(reader), fps, duration, scope, sequence=sequence)
    ids = sorted({fid for bucket in buckets for fid in bucket})
    images = [Image.fromarray(frame) for frame in reader.get_batch(ids).asnumpy()]
    local_scores = _readout(
        model, processor, tokenizer, question, options, images, device,
        segment_times=[fid / fps for fid in ids],
        selection_instruction="Which frame best distinguishes the answer choices with visible evidence?",
    )
    local_semantic = np.interp(np.array(ids) / fps, graph["frame_times_sec"], visual_scores)
    scores = 0.75 * _relative(local_scores) + 0.25 * local_semantic
    frames = _assemble_frames(plan, centers, buckets, dict(zip(ids, scores)), len(reader), fps, duration, len(anchors),
                              coverage=coverage, sequence=sequence)
    if len(frames) != min(FRAME_BUDGET, len(reader)):
        raise RuntimeError(f"Incomplete evidence frame budget for {row['question_id']}")
    frame_times = [fid / fps for fid in frames]
    hints = [{
        "start_sec": frame_times[0], "end_sec": frame_times[-1],
        "text": "Frame timestamps in image order (seconds): " + ", ".join(f"{t:.1f}" for t in frame_times),
    }]
    return {
        **row, "frame_idx": frames, "retrieved_event_summaries": hints,
        "retrieved_subtitles": _assemble_subtitles(transcript, subtitle_times, subtitle_scores,
                                                  [hit.time for hit in anchors], centers, scope),
        "graph_egojev": {
            "strategy": "question-evidence", "event_count": len(graph["nodes"]), "question_kind": plan.kind,
            "relation": plan.relation, "anchor_queries": list(plan.anchors),
            "anchor_seconds": [hit.time for hit in anchors], "search_range_seconds": list(scope),
            "local_centers_seconds": [hit.time for hit in centers], "frame_timestamps_seconds": frame_times,
            **({"version": 2, "uniform_budget": coverage, "sequence_coverage": sequence,
                "anchors_confirmed": [hit.corroborated for hit in anchors]} if adaptive else {}),
        },
    }
