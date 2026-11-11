"""Adapt cached ReMem annotations to the V2 query schema.

This module deliberately performs no model/API calls. Existing GPT-4o
annotations remain the source of ``granularity`` and ``entity_keywords``;
optional V2 fields are preserved when present and left empty when absent.
"""

from __future__ import annotations

import math
from typing import Any


_QUESTION_TYPES = {"local_action", "long_range", "mixed"}
_EVIDENCE_MODALITIES = {"visual", "ocr", "subtitle", "asr"}


def _string_list(value: Any, field: str, question_id: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field} must be a string or list for question_id={question_id}")
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def adapt_cached_annotation(annotation: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize one existing annotation without re-parsing it."""
    if not isinstance(annotation, dict):
        raise TypeError("annotation must be a dictionary")

    question_id = str(annotation.get("question_id", "")).strip()
    if not question_id:
        raise ValueError("annotation is missing question_id")

    question = annotation.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"question must be a non-empty string for question_id={question_id}")

    candidates = annotation.get("candidates")
    if candidates is None:
        candidates = annotation.get("options")
    candidates = _string_list(candidates, "candidates", question_id)
    if not candidates:
        raise ValueError(f"candidates are empty for question_id={question_id}")

    try:
        granularity = float(annotation["granularity"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid granularity for question_id={question_id}") from error
    if not math.isfinite(granularity) or not 0.0 <= granularity <= 1.0:
        raise ValueError(f"granularity must be finite and in [0, 1] for question_id={question_id}")

    entity_keywords = _string_list(annotation.get("entity_keywords"), "entity_keywords", question_id)
    if not entity_keywords:
        raise ValueError(f"entity_keywords are empty for question_id={question_id}")

    question_type = annotation.get("question_type")
    if question_type is not None and question_type not in _QUESTION_TYPES:
        raise ValueError(f"unsupported question_type={question_type!r} for question_id={question_id}")

    evidence_modalities = _string_list(
        annotation.get("evidence_modalities", ["visual"]), "evidence_modalities", question_id
    )
    unknown_modalities = set(evidence_modalities) - _EVIDENCE_MODALITIES
    if unknown_modalities:
        raise ValueError(
            f"unsupported evidence modalities {sorted(unknown_modalities)} "
            f"for question_id={question_id}"
        )

    return {
        "schema_version": 2,
        "question_id": question_id,
        "question": question.strip(),
        "candidates": candidates,
        "granularity": granularity,
        # Preserve the current annotation/code convention; do not invert values.
        "granularity_direction": "high_is_local",
        "entity_keywords": entity_keywords,
        # These fields stay empty unless a future parser explicitly supplies them.
        "question_type": question_type,
        "action_keywords": _string_list(annotation.get("action_keywords"), "action_keywords", question_id),
        "temporal_cues": _string_list(annotation.get("temporal_cues"), "temporal_cues", question_id),
        "evidence_modalities": evidence_modalities,
        "parser_model": annotation.get("parser_model"),
    }
