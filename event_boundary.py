"""VideoStir-style PELT change points over pooled adjacent-frame shifts.

Frame features stay at 1 FPS for retrieval. Only the boundary signal is pooled
to a configurable stride so RBF-PELT remains tractable on long videos.
Returned boundaries are offsets into the original feature sequence, including
0 and N; each resulting interval is half-open.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


def detect_context_boundaries(
    frame_embeddings: np.ndarray, *, context_samples: int = 3, min_contrast: float = 0.08,
) -> list[int]:
    """Find sustained changes between the visual context on either side."""
    count = len(frame_embeddings)
    if count < 2 * context_samples:
        return [0, count] if count else [0]
    features = np.array(frame_embeddings, dtype=np.float64, copy=True)
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    prefix = np.vstack([np.zeros(features.shape[1]), np.cumsum(features, axis=0)])
    candidates = np.arange(context_samples, count - context_samples + 1)
    before = prefix[candidates] - prefix[candidates - context_samples]
    after = prefix[candidates + context_samples] - prefix[candidates]
    norm = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
    contrast = np.clip(1 - (before * after).sum(axis=1) / np.maximum(norm, 1e-12), 0, 2)
    offsets = np.arange(context_samples)
    left_frames = features[candidates[:, None] - context_samples + offsets]
    right_frames = features[candidates[:, None] + offsets]
    pairwise_shift = 1 - left_frames @ right_frames.transpose(0, 2, 1)
    contrast = np.minimum(contrast, np.median(pairwise_shift, axis=(1, 2)))
    median = np.median(contrast)
    mad = np.median(np.abs(contrast - median))
    threshold = max(min_contrast, median + 2.5 * 1.4826 * mad)
    peaks = (contrast >= np.r_[contrast[0], contrast[:-1]]) & (
        contrast >= np.r_[contrast[1:], contrast[-1]]
    )
    peak_positions = np.flatnonzero(peaks & (contrast >= threshold))
    # Treat a contiguous flat peak as one change. Other peaks may be arbitrarily close.
    runs = np.split(peak_positions, np.flatnonzero(np.diff(peak_positions) > 1) + 1)
    boundaries = [int(candidates[run[len(run) // 2]]) for run in runs if len(run)]
    return [0, *boundaries, count]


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
