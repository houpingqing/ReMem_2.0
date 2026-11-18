#!/usr/bin/env python3
"""Review authorized adaptive-granularity experiments every 30 minutes."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/adaptive_granularity_v1"
STATE = OUTPUT / "supervision_state.json"
INTERVAL = 30 * 60
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "stage": {"type": "string", "enum": ["B0", "E1", "E2", "E3", "E4", "E5", "E6"]},
        "status": {"type": "string", "enum": ["running", "waiting_resources", "needs_analysis", "blocked", "complete"]},
        "current_stage_dir": {"type": "string"},
        "summary": {"type": "string"}, "next_action": {"type": "string"},
    },
    "required": ["stage", "status", "current_stage_dir", "summary", "next_action"],
}


def timestamp(value=None):
    return datetime.fromtimestamp(time.time() if value is None else value, timezone.utc).isoformat()


def save(value):
    temporary = STATE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(STATE)


def log(message):
    print(f"[{timestamp()}] {message}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-review", action="store_true",
                        help="Perform one startup review before the first 30-minute interval")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT / "supervision.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another supervisor is already running")
    executable = shutil.which("codex")
    if not executable:
        raise SystemExit("Codex execution is unavailable")
    reviews = OUTPUT / "supervision_reviews"
    reviews.mkdir(exist_ok=True)
    schema = reviews / "review_schema.json"
    schema.write_text(json.dumps(SCHEMA))
    state = json.loads(STATE.read_text()) if STATE.exists() else {
        "stage": "B0", "current_stage_dir": str(OUTPUT / "B0"),
        "review_count": 0, "consecutive_execution_errors": 0,
    }
    state.update(supervisor_pid=os.getpid(), interval_seconds=INTERVAL,
                 supervisor_status="running", started_at_utc=timestamp())
    deadline = time.time() if args.initial_review else time.time() + INTERVAL
    state["next_check_at_utc"] = timestamp(deadline)
    save(state)
    log(f"Supervisor started, interval={INTERVAL}s, pid={os.getpid()}")
    while True:
        if (OUTPUT / "STOP_SUPERVISION").exists():
            state.update(supervisor_status="stopped", next_check_at_utc=None)
            save(state)
            log("Stop file detected; experiment workers are left running")
            return
        remaining = deadline - time.time()
        if remaining > 0:
            # Sleeping does not read experiment logs or poll GPU state.
            time.sleep(min(60, remaining))
            continue
        started = time.time()
        state.update(supervisor_status="reviewing", last_check_at_utc=timestamp(started),
                     next_check_at_utc=None)
        save(state)
        index = int(state.get("review_count", 0)) + 1
        prefix = reviews / f"review_{index:03d}"
        response_path = prefix.with_suffix(".json")
        review_log = prefix.with_suffix(".log")
        prompt = (ROOT / "eval/adaptive_supervision_prompt.md").read_text()
        prompt += "\n\n本轮检查状态：\n" + json.dumps(state, ensure_ascii=False, indent=2)
        log(f"Review {index} started at stage {state['stage']}")
        process = None
        try:
            with review_log.open("w") as stream:
                process = subprocess.Popen(
                    [executable, "exec", "-C", str(ROOT), "--sandbox", "danger-full-access",
                     "-c", 'approval_policy="never"', "--color", "never",
                     "--output-schema", str(schema), "-o", str(response_path), "-"],
                    stdin=subprocess.PIPE, stdout=stream, stderr=subprocess.STDOUT,
                    cwd=ROOT, start_new_session=True, text=True,
                )
                process.communicate(prompt, timeout=25 * 60)
                if process.returncode:
                    raise RuntimeError(f"Codex review exited with code {process.returncode}; see {review_log}")
            report = json.loads(response_path.read_text())
            if set(report) != set(SCHEMA["required"]):
                raise RuntimeError("Review response is missing required fields")
            for field in ("stage", "status"):
                if report[field] not in SCHEMA["properties"][field]["enum"]:
                    raise RuntimeError(f"Invalid review field: {field}")
            current = Path(report["current_stage_dir"]).resolve()
            if OUTPUT not in current.parents:
                raise RuntimeError("Review stage directory must be within the experiment output root")
            state.update(report)
            state.update(review_count=index, consecutive_execution_errors=0,
                         last_review_json=str(response_path), last_review_log=str(review_log))
            log(f"Review {index}: {report['stage']} {report['status']} — {report['summary']}")
            if report["status"] in {"blocked", "complete"}:
                state.update(supervisor_status=report["status"], next_check_at_utc=None)
                save(state)
                return
        except (Exception, KeyboardInterrupt) as error:
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
            errors = int(state.get("consecutive_execution_errors", 0)) + 1
            state.update(review_count=index, consecutive_execution_errors=errors,
                         last_error=str(error), last_review_log=str(review_log))
            log(f"Review {index} execution error: {error}")
            if errors >= 3:
                state.update(supervisor_status="blocked", next_check_at_utc=None)
                save(state)
                return
        deadline = max(started + INTERVAL, time.time())
        state.update(supervisor_status="waiting", next_check_at_utc=timestamp(deadline))
        save(state)


if __name__ == "__main__":
    main()
