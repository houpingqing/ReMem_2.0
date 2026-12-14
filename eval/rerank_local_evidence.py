"""Deterministic same-window replacements of a frozen temporal backbone."""
import numpy as np

MIN_GAIN = 1e-6
DUPLICATE_SECONDS = 2.0
DUPLICATE_COS = 0.97
VARIANTS = ("replace", "dedup")


def window_for(time, windows):
    # Half-open intervals give shared endpoints exactly one owner.
    return next((i for i, (lo, hi) in enumerate(windows) if lo <= time < hi), None)


def rerank(original, local, windows, evidence, *, dedup=False):
    """evidence[fid] = (timestamp, old E1c relevance score, normalized CLIP vector)."""
    active = set(original)
    removable = set(original)
    added = []
    pairs = []
    for new in sorted(set(local) - active):
        time, score, _ = evidence[new]
        window = window_for(time, windows)
        if window is None:
            continue
        for old in original:
            old_time, old_score, _ = evidence[old]
            gain = score - old_score
            if window_for(old_time, windows) == window and gain > MIN_GAIN:
                pairs.append((-gain, new, old, window))
    for neg_gain, new, old, window in sorted(pairs):
        if new in active or old not in removable:
            continue
        time, score, feature = evidence[new]
        neighbors = [
            (float(feature @ evidence[other][2]), other)
            for other in sorted(active - {old})
            if abs(time - evidence[other][0]) <= DUPLICATE_SECONDS
        ]
        max_cos, nearest = max(neighbors, default=(None, None))
        if dedup and max_cos is not None and max_cos >= DUPLICATE_COS:
            continue
        old_time, old_score, old_feature = evidence[old]
        active.remove(old)
        active.add(new)
        removable.remove(old)
        added.append(dict(
            old=old, new=new, window=window, old_sec=old_time, new_sec=time,
            old_score=old_score, new_score=score, score_gain=-neg_gain,
            replaced_cosine=float(feature @ old_feature),
            max_nearby_retained_cosine=max_cos, nearby_frame=nearest,
        ))
    selected = sorted(active)
    assert len(selected) == len(original)
    assert {f for f in original if window_for(evidence[f][0], windows) is None} <= active
    for w in range(len(windows)):
        assert sum(window_for(evidence[f][0], windows) == w for f in original) == sum(
            window_for(evidence[f][0], windows) == w for f in selected
        )
    return selected, added


def evidence_scores(graph, query, event_scores, features):
    from eval import run_adaptive_e1 as e1

    q = np.asarray(query, dtype=np.float32).reshape(-1)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    result = {}
    for fid, (time, feature) in features.items():
        similarity = float(np.clip((feature @ q + 1.0) / 2.0, 0, 1))
        event = e1._event_for_time(graph, time)
        result[fid] = (time, 0.65 * similarity + 0.35 * float(event_scores[event]), feature)
    return result
