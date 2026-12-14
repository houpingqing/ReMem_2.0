"""Restrict the frozen VideoMME task to the exact IDs in an E1c annotation."""
import json
import os
from pathlib import Path


def filter_questions(dataset):
    rows = json.loads(Path(os.environ["REMEM_VIDEOMME_ANNOTATION"]).read_text())
    expected = {str(row["question_id"]) for row in rows}
    scoped = dataset.filter(lambda doc: str(doc["question_id"]) in expected)
    if len(scoped) != len(expected) or {str(q) for q in scoped["question_id"]} != expected:
        raise ValueError("Dataset does not contain the exact E1c question set")
    if set(scoped["duration"]) != {"long"}:
        raise ValueError("E1c may only evaluate long-video questions")
    return scoped
