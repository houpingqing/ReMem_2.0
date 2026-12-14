"""SQLite persistence helpers for per-video ReMem event graphs."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np


SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    video_name TEXT NOT NULL,
    duration_sec REAL NOT NULL,
    sample_stride_sec INTEGER NOT NULL,
    frame_count INTEGER NOT NULL,
    event_count INTEGER NOT NULL,
    subtitle_count INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS frames (
    video_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    source_frame_id INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    feature BLOB NOT NULL,
    PRIMARY KEY (video_id, position),
    FOREIGN KEY (video_id) REFERENCES videos(video_id) ON DELETE CASCADE
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS events (
    video_id TEXT NOT NULL,
    event_id INTEGER NOT NULL,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    visual_feature BLOB NOT NULL,
    summary_text TEXT NOT NULL,
    summary_feature BLOB NOT NULL,
    subtitle_feature BLOB,
    subtitle_text TEXT NOT NULL,
    subtitle_cues_json TEXT NOT NULL,
    summary_model TEXT NOT NULL,
    summary_status TEXT NOT NULL,
    PRIMARY KEY (video_id, event_id),
    FOREIGN KEY (video_id) REFERENCES videos(video_id) ON DELETE CASCADE
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS event_frames (
    video_id TEXT NOT NULL,
    event_id INTEGER NOT NULL,
    frame_position INTEGER NOT NULL,
    source_frame_id INTEGER NOT NULL,
    PRIMARY KEY (video_id, event_id, frame_position),
    FOREIGN KEY (video_id, event_id) REFERENCES events(video_id, event_id) ON DELETE CASCADE
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS subtitle_chunks (
    video_id TEXT NOT NULL,
    event_id INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    text TEXT NOT NULL,
    feature BLOB NOT NULL,
    PRIMARY KEY (video_id, event_id, chunk_index),
    FOREIGN KEY (video_id, event_id) REFERENCES events(video_id, event_id) ON DELETE CASCADE
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS edges (
    video_id TEXT NOT NULL,
    source_event_id INTEGER NOT NULL,
    target_event_id INTEGER NOT NULL,
    relation TEXT NOT NULL,
    weight REAL NOT NULL,
    PRIMARY KEY (video_id, source_event_id, target_event_id, relation),
    FOREIGN KEY (video_id, source_event_id) REFERENCES events(video_id, event_id) ON DELETE CASCADE,
    FOREIGN KEY (video_id, target_event_id) REFERENCES events(video_id, event_id) ON DELETE CASCADE
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS events_video_time_idx ON events(video_id, start_sec, end_sec);
CREATE INDEX IF NOT EXISTS edges_source_relation_idx ON edges(video_id, source_event_id, relation);
CREATE INDEX IF NOT EXISTS edges_target_relation_idx ON edges(video_id, target_event_id, relation);
CREATE VIRTUAL TABLE IF NOT EXISTS event_fts USING fts5(
    video_id UNINDEXED, event_id UNINDEXED, summary_text, subtitle_text,
    tokenize='unicode61 remove_diacritics 2'
);
"""


def connect(path: str | Path, *, readonly: bool = False) -> sqlite3.Connection:
    path = Path(path)
    if readonly:
        conn = sqlite3.connect(
            f"file:{path.resolve()}?mode=ro", uri=True, timeout=60, check_same_thread=False
        )
    else:
        conn = sqlite3.connect(path, timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=60000")
    return conn


def initialize(conn: sqlite3.Connection, *, create_fts: bool = True) -> None:
    if create_fts:
        conn.executescript(SCHEMA)
    else:
        conn.executescript(SCHEMA.replace(
            "CREATE VIRTUAL TABLE IF NOT EXISTS event_fts USING fts5(\n"
            "    video_id UNINDEXED, event_id UNINDEXED, summary_text, subtitle_text,\n"
            "    tokenize='unicode61 remove_diacritics 2'\n"
            ");", ""
        ))


def pack_vector(vector) -> bytes:
    arr = np.asarray(vector, dtype="<f2").reshape(-1)
    return arr.tobytes()


def unpack_vector(blob) -> np.ndarray:
    if blob is None:
        return np.empty((0,), dtype=np.float32)
    return np.frombuffer(blob, dtype="<f2").astype(np.float32, copy=True)


def pack_matrix(matrix) -> list[bytes]:
    return [pack_vector(row) for row in np.asarray(matrix)]


def record_metadata(conn: sqlite3.Connection, values: dict) -> None:
    conn.executemany(
        "INSERT OR REPLACE INTO metadata(key,value) VALUES(?,?)",
        [(str(key), json.dumps(value, ensure_ascii=False, sort_keys=True)) for key, value in values.items()],
    )


def fts_expression(text: str) -> str:
    import re

    terms = re.findall(r"[\w']+", text, flags=re.UNICODE)
    terms = list(dict.fromkeys(term for term in terms if len(term) > 1))[:24]
    if not terms:
        return ""
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)


def lexical_event_scores(conn: sqlite3.Connection, video_id: str, query: str) -> dict[int, float]:
    expression = fts_expression(query)
    if not expression:
        return {}
    try:
        rows = conn.execute(
            "SELECT CAST(event_id AS INTEGER) AS event_id, bm25(event_fts) AS rank "
            "FROM event_fts WHERE event_fts MATCH ? AND video_id=? "
            "ORDER BY rank LIMIT 12",
            (expression, video_id),
        ).fetchall()
    except sqlite3.OperationalError:
        return {}
    return {int(row["event_id"]): 1.0 / (rank + 1) for rank, row in enumerate(rows)}


def load_video_graph(conn: sqlite3.Connection, video_id: str) -> dict:
    frames = conn.execute(
        "SELECT position,source_frame_id,timestamp_sec,feature FROM frames "
        "WHERE video_id=? ORDER BY position", (video_id,)
    ).fetchall()
    if not frames:
        raise KeyError(f"No frames stored for video_id={video_id}")
    frame_features = np.stack([unpack_vector(row["feature"]) for row in frames])
    frame_ids = np.asarray([row["source_frame_id"] for row in frames], dtype=np.int64)
    frame_times = np.asarray([row["timestamp_sec"] for row in frames], dtype=np.float64)

    event_rows = conn.execute(
        "SELECT * FROM events WHERE video_id=? ORDER BY event_id", (video_id,)
    ).fetchall()
    nodes = []
    for row in event_rows:
        event_id = int(row["event_id"])
        frame_rows = conn.execute(
            "SELECT frame_position FROM event_frames WHERE video_id=? AND event_id=? ORDER BY frame_position",
            (video_id, event_id),
        ).fetchall()
        chunk_rows = conn.execute(
            "SELECT start_sec,end_sec,text,feature FROM subtitle_chunks "
            "WHERE video_id=? AND event_id=? ORDER BY chunk_index", (video_id, event_id)
        ).fetchall()
        chunk_features = [unpack_vector(chunk["feature"]) for chunk in chunk_rows]
        subtitle_feature = unpack_vector(row["subtitle_feature"])
        summary_feature = unpack_vector(row["summary_feature"])
        nodes.append({
            "event_id": event_id,
            "start_sec": float(row["start_sec"]),
            "end_sec": float(row["end_sec"]),
            "frame_positions": [int(item["frame_position"]) for item in frame_rows],
            "frame_ids": [int(frame_ids[int(item["frame_position"])]) for item in frame_rows],
            "visual_feature": unpack_vector(row["visual_feature"]),
            "summary_text": row["summary_text"],
            "summary_feature": summary_feature if summary_feature.size else None,
            "subtitle_feature": subtitle_feature if subtitle_feature.size else None,
            "subtitle_text": row["subtitle_text"],
            "subtitle_cues": json.loads(row["subtitle_cues_json"]),
            "subtitle_chunks": [
                {"start_sec": float(chunk["start_sec"]), "end_sec": float(chunk["end_sec"]), "text": chunk["text"]}
                for chunk in chunk_rows
            ],
            "subtitle_chunk_features": np.stack(chunk_features) if chunk_features else np.empty((0, frame_features.shape[1]), dtype=np.float32),
        })
    edge_rows = conn.execute(
        "SELECT source_event_id,target_event_id,relation,weight FROM edges WHERE video_id=?",
        (video_id,),
    ).fetchall()
    edges = [
        {"source": int(row["source_event_id"]), "target": int(row["target_event_id"]),
         "relation": row["relation"], "weight": float(row["weight"])}
        for row in edge_rows
    ]
    return {"nodes": nodes, "edges": edges, "frame_features": frame_features,
            "frame_ids": frame_ids, "frame_times_sec": frame_times}
