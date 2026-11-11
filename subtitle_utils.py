"""Read VideoMME SRT subtitles and align cues to temporal intervals."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Iterable


_TIME_RE = re.compile(
    r"(?P<h>\d{1,2}):(?P<m>\d{2}):(?P<s>\d{2})(?:[,.](?P<ms>\d{1,3}))?"
)
_TAG_RE = re.compile(r"<[^>]*>")
_SPACE_RE = re.compile(r"\s+")
_NON_SPEECH_RE = re.compile(r"^\[[^\]]+\]$")


def _to_seconds(value: str) -> float:
    match = _TIME_RE.search(value.strip())
    if match is None:
        raise ValueError(f"Invalid SRT timestamp: {value!r}")
    milliseconds = (match.group("ms") or "0").ljust(3, "0")[:3]
    return (
        int(match.group("h")) * 3600
        + int(match.group("m")) * 60
        + int(match.group("s"))
        + int(milliseconds) / 1000.0
    )


def _clean_text(value: str) -> str:
    value = html.unescape(_TAG_RE.sub(" ", value))
    return _SPACE_RE.sub(" ", value).strip()


def parse_srt(path: str | Path, duration: float | None = None) -> list[dict]:
    """Return cleaned, timed subtitle cues; malformed/empty cues are skipped."""
    content = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    cues: list[dict] = []
    for block in re.split(r"\r?\n\s*\r?\n", content.strip()):
        lines = block.splitlines()
        timing_idx = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timing_idx is None:
            continue
        start_raw, end_raw = lines[timing_idx].split("-->", maxsplit=1)
        try:
            start = _to_seconds(start_raw)
            end = _to_seconds(end_raw)
        except ValueError:
            continue
        text = _clean_text(" ".join(lines[timing_idx + 1 :]))
        if not text or end <= start:
            continue
        if duration is not None:
            if start >= duration:
                continue
            end = min(end, max(0.0, float(duration)))
        if end <= start:
            continue
        cue = {"start_sec": start, "end_sec": end, "text": text}
        if cues and cues[-1]["text"].casefold() == text.casefold() and cues[-1]["start_sec"] == start and cues[-1]["end_sec"] == end:
            continue
        cues.append(cue)
    cues.sort(key=lambda cue: (cue["start_sec"], cue["end_sec"]))
    return cues


def align_cues_to_intervals(
    cues: Iterable[dict], intervals: Iterable[tuple[float, float]]
) -> list[list[dict]]:
    """Attach each cue as an event attribute wherever its time overlaps."""
    ordered_cues = list(cues)
    aligned = []
    for start, end in intervals:
        aligned.append(
            [
                cue
                for cue in ordered_cues
                if cue["end_sec"] > start and cue["start_sec"] < end
            ]
        )
    return aligned


def searchable_subtitle_text(cues: Iterable[dict], max_chars: int = 1200) -> str:
    """Join speech-like captions for retrieval; preserve all cues separately."""
    parts = []
    seen = set()
    for cue in cues:
        text = _SPACE_RE.sub(" ", str(cue.get("text", ""))).strip()
        if not text or _NON_SPEECH_RE.fullmatch(text):
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        parts.append(text)
    return " ".join(parts)[:max_chars]
