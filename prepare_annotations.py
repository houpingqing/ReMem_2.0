#!/usr/bin/env python3
"""Create ReMem annotations from a Video-MME parquet file.

The output is the annotation JSON consumed by ``frame_select.py``.  The
question parser uses an OpenAI-compatible chat-completions API and can be
configured with command-line arguments, so different parser models/providers
can be compared without editing the source code.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import openai
import numpy as np
import pandas as pd
from decord import VideoReader, cpu
from tqdm import tqdm

from entity_extraction import classify_question as extract_entities
from granularity_analysis import classify_question as classify_granularity


def _parse_options(value: Any) -> list[str]:
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            value = [value]
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [str(item) for item in list(value)]


def _probe_duration(video_path: Path, cache: dict[str, float]) -> float:
    key = str(video_path)
    if key in cache:
        return cache[key]
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    reader = VideoReader(str(video_path), ctx=cpu(0))
    fps = float(reader.get_avg_fps())
    if fps <= 0:
        raise ValueError(f"Invalid FPS for video: {video_path}")
    duration = float(len(reader)) / fps
    cache[key] = duration
    return duration


def _parse_granularity(value: Any) -> float:
    text = str(value).strip()
    if text.startswith("```python"):
        text = text[len("```python") :].strip()
    text = text.strip("`").strip()
    match = re.search(r"(?<![\d.])(0(?:\.\d+)?|1(?:\.0+)?)(?![\d.])", text)
    if match is None:
        raise ValueError(f"Could not parse granularity from model output: {value!r}")
    score = float(match.group(1))
    return min(1.0, max(0.0, score))


def _normalize_keywords(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    keywords = [str(item).strip() for item in value if str(item).strip()]
    if not keywords:
        raise ValueError("Entity extraction returned no keywords")
    return keywords


def _json_safe(value: Any) -> Any:
    """Convert pandas/numpy values to ordinary JSON-compatible values."""
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return _json_safe(value.tolist())
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _atomic_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _load_existing(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Existing annotation file must contain a list: {path}")
    return {str(row["question_id"]): row for row in rows}


def _make_client(args: argparse.Namespace, api_key: str | None) -> openai.OpenAI:
    kwargs: dict[str, Any] = {
        "api_key": api_key or "EMPTY",
        "timeout": args.timeout,
        "max_retries": args.max_retries,
    }
    if args.base_url:
        kwargs["base_url"] = args.base_url
    return openai.OpenAI(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("VideoMME/test-00000-of-00001.parquet"))
    parser.add_argument("--output", type=Path, default=Path("VideoMME/val_qa.json"))
    parser.add_argument("--video-root", type=Path, default=Path("VideoMME/videos"))
    parser.add_argument("--model", default=os.getenv("REMEM_LLM_MODEL", "gpt-4o"))
    parser.add_argument("--base-url", default=os.getenv("REMEM_LLM_BASE_URL"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--extra-body-json", default=os.getenv("REMEM_EXTRA_BODY_JSON"))
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--parse-retries",
        type=int,
        default=2,
        help="Retry a question when the model returns malformed structured output",
    )
    parser.add_argument("--sleep", type=float, default=0.0, help="Sleep between questions, in seconds")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true", help="Ignore existing output and recompute it")
    args = parser.parse_args()

    if args.offset < 0 or (args.limit is not None and args.limit <= 0):
        raise ValueError("--offset must be non-negative and --limit must be positive")

    api_key = os.getenv(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key environment variable: {args.api_key_env}")

    extra_body = json.loads(args.extra_body_json) if args.extra_body_json else None
    dataframe = pd.read_parquet(args.input)
    records = dataframe.to_dict(orient="records")
    records = records[args.offset :]
    if args.limit is not None:
        records = records[: args.limit]

    existing = {} if args.overwrite else _load_existing(args.output)
    output_rows: list[dict[str, Any]] = []
    duration_cache: dict[str, float] = {}
    client = _make_client(args, api_key)

    progress = tqdm(records, desc="query parsing", unit="question")
    for row in progress:
        question_id = str(row["question_id"])
        source_fields = {key: _json_safe(value) for key, value in row.items()}
        saved = existing.get(question_id)
        if saved is not None and saved.get("granularity") is not None and saved.get("entity_keywords"):
            # Merge source fields first so resumed rows recover fields such as
            # answer/options that were not produced by older versions of this script.
            output_rows.append({**source_fields, **saved})
            progress.set_postfix_str(f"{question_id} resume")
            continue

        video_name = str(row.get("video_name") or f"{row['videoID']}.mp4")
        video_path = args.video_root / video_name
        question = str(row["question"])
        candidates = _parse_options(row["options"])
        duration = _probe_duration(video_path, duration_cache)

        for parse_attempt in range(args.parse_retries + 1):
            try:
                granularity = _parse_granularity(
                    classify_granularity(
                        question,
                        api_key=api_key,
                        model=args.model,
                        base_url=args.base_url,
                        extra_body=extra_body,
                        client=client,
                    )
                )
                keywords = _normalize_keywords(
                    extract_entities(
                        question,
                        candidates,
                        api_key=api_key,
                        model=args.model,
                        base_url=args.base_url,
                        extra_body=extra_body,
                        client=client,
                    )
                )
                break
            except ValueError as error:
                if parse_attempt >= args.parse_retries:
                    raise
                progress.set_postfix_str(
                    f"{question_id} format retry {parse_attempt + 1}/{args.parse_retries}"
                )
                time.sleep(1.0)

        annotation = {
            **source_fields,
            "question_id": question_id,
            "video_name": video_name,
            "question": question,
            "candidates": candidates,
            # Keep the numeric duration required by frame_select.py. Preserve
            # the original Video-MME duration bucket separately.
            "video_duration_type": source_fields.get("duration"),
            "duration": duration,
            "granularity": granularity,
            "entity_keywords": keywords,
        }
        output_rows.append(annotation)
        _atomic_write(args.output, output_rows)
        progress.set_postfix_str(question_id)
        if args.sleep > 0:
            time.sleep(args.sleep)

    _atomic_write(args.output, output_rows)
    print(f"Wrote {len(output_rows)} annotations to {args.output}")


if __name__ == "__main__":
    main()
