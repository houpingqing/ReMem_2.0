"""VideoStir-style PELT change points over pooled adjacent-frame shifts.

Frame features stay at 1 FPS for retrieval. Only the boundary signal is pooled
to a configurable stride so RBF-PELT remains tractable on long videos.
Returned boundaries are offsets into the original feature sequence, including
0 and N; each resulting interval is half-open.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


def detect_event_boundaries(
    frame_embeddings: Iterable[Iterable[float]] | np.ndarray,
    *,
    penalty: float = 5.0,
    min_size: int = 5,
    jump: int = 1,
    temporal_stride: int = 5,
    cost_model: str = "rbf",
) -> list[int]:
    """Apply adjacent-cosine shift detection followed by VideoStir's PELT.

    For each `temporal_stride` block, the maximum 1-FPS adjacent semantic
    shift is retained so brief transitions are not averaged away. Change
    points are mapped back to offsets in the full 1-FPS feature sequence.
    """
    embeddings = np.asarray(frame_embeddings, dtype=np.float64)
    if embeddings.ndim != 2:
        raise ValueError("frame_embeddings must be a 2D [num_frames, dim] array")
    if not np.isfinite(embeddings).all():
        raise ValueError("frame_embeddings must contain only finite values")
    if penalty < 0 or min_size < 1 or jump < 1 or temporal_stride < 1:
        raise ValueError("penalty must be non-negative; sizes and temporal_stride must be positive")

    count = len(embeddings)
    if count == 0:
        return [0]
    if count == 1:
        return [0, 1]

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / np.maximum(norms, np.finfo(np.float64).eps)
    adjacent_cosine = np.sum(normalized[:-1] * normalized[1:], axis=1)
    shifts = 1.0 - np.clip(adjacent_cosine, 0.0, 1.0)
    pooled_shifts = np.asarray(
        [shifts[start : start + temporal_stride].max() for start in range(0, len(shifts), temporal_stride)],
        dtype=np.float64,
    )
    series = np.concatenate(([0.0], pooled_shifts))[:, None]

    try:
        import ruptures as rpt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "VideoStir-style PELT segmentation requires `ruptures`; "
            "install it with `pip install ruptures==1.1.10`."
        ) from exc

    coarse_min_size = max(1, int(np.ceil(min_size / temporal_stride)))
    endpoints = rpt.Pelt(
        model=cost_model, jump=jump, min_size=coarse_min_size
    ).fit(series).predict(pen=penalty)
    internal = sorted(
        {
            min(int(index) * temporal_stride, count)
            for index in endpoints
            if 0 < index < len(series)
            and min(int(index) * temporal_stride, count) < count
        }
    )
    return [0, *internal, count]
