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
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/adaptive_granularity_v1"
STATE = OUTPUT / "supervision_state.json"
INTERVAL = 30 * 60
REPAIR_EVENT = threading.Event()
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


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def watch_worker(process, receipt_path, receipt, status_path):
    """Track the actual child exit, independently of agent review lifetime."""
    code = process.wait()
    receipt.update(exit_code=code, finished_at_utc=timestamp(),
                   launch_status="exited" if code == 0 else "failed")
    write_json(receipt_path, receipt)
    abnormal = code != 0
    if status_path.exists():
        current = json.loads(status_path.read_text())
        if current.get("status") in {"preflight", "running", "selecting", "evaluating", "comparing"}:
            current.update(status="failed", completed_at_utc=timestamp(),
                           error=f"Worker exited with code {code} without a terminal stage result")
            write_json(status_path, current)
            abnormal = True
    else:
        abnormal = True
    log(f"Worker {process.pid} exited code={code}; receipt={receipt_path}")
    if abnormal:
        REPAIR_EVENT.set()


def launch_pending(state):
    """Launch jobs from the persistent supervisor, never inside a review session."""
    jobs = OUTPUT / "jobs"
    jobs.mkdir(exist_ok=True)
    for request_path in sorted(jobs.glob("*.request.json")):
        receipt_path = request_path.with_name(request_path.name.replace(".request.json", ".receipt.json"))
        if receipt_path.exists():
            continue
        request = json.loads(request_path.read_text())
        argv = request["argv"]
        interpreter = "/mnt/d/miniconda3/envs/remem/bin/python"
        if not isinstance(argv, list) or len(argv) < 2 or argv[0] != interpreter:
            raise ValueError("Launch requests must use the remem Python interpreter")
        script = Path(argv[1]).resolve()
        if ROOT not in script.parents or script.suffix != ".py" or not script.is_file():
            raise ValueError("Launch request must name an existing project Python script")
        stage_dir = Path(request["stage_dir"]).resolve()
        stdout = Path(request["stdout"]).resolve()
        if OUTPUT not in stage_dir.parents or OUTPUT not in stdout.parents:
            raise ValueError("Worker status and logs must stay in experiment outputs")
        status_path = stage_dir / "status.json"
        if stage_dir.exists():
            raise ValueError(f"Refusing to overwrite existing stage directory: {stage_dir}")
        stdout.parent.mkdir(parents=True, exist_ok=True)
        receipt = {"request": str(request_path), "launch_status": "starting", "requested_at_utc": timestamp()}
        with receipt_path.open("x") as handle:
            json.dump(receipt, handle)
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        try:
            with stdout.open("x") as stream:
                worker = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                          stdout=stream, stderr=subprocess.STDOUT,
                                          start_new_session=True)
            receipt.update(launch_status="launched", runner_pid=worker.pid,
                           launched_at_utc=timestamp(), stdout=str(stdout), status_path=str(status_path))
            write_json(receipt_path, receipt)
            state.update(stage=request["stage"], current_stage_dir=str(stage_dir),
                         status="running", last_job_receipt=str(receipt_path),
                         summary=f"Supervisor launched worker {worker.pid}; status: {status_path}")
            save(state)
            threading.Thread(target=watch_worker, args=(worker, receipt_path, receipt, status_path),
                             daemon=True).start()
            log(f"Launched detached worker {worker.pid}: {' '.join(argv)}")
        except Exception as error:
            receipt.update(launch_status="failed", error=str(error))
            write_json(receipt_path, receipt)
            raise


def reconcile_worker_status(stage_dir):
    status_path = Path(stage_dir) / "status.json"
    if not status_path.exists():
        return
    stage = json.loads(status_path.read_text())
    if stage.get("status") not in {"preflight", "running", "selecting", "evaluating", "comparing"}:
        return
    pid = stage.get("runner_pid")
    live = False
    if isinstance(pid, int):
        try:
            process = Path(f"/proc/{pid}")
            live = process.joinpath("stat").read_text().split()[2] != "Z"
            cmdline = process.joinpath("cmdline").read_bytes()
            live = live and process.joinpath("cwd").resolve() == ROOT and b"python" in cmdline
        except FileNotFoundError:
            pass
    if not live:
        stage.update(status="failed", completed_at_utc=timestamp(),
                     error=f"Recorded runner PID {pid} is absent, zombie, or no longer the project worker")
        write_json(status_path, stage)
        log(f"Reconciled stale running status: {status_path}")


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
    old_deadline = state.get("next_check_at_utc")
    deadline = time.time() if args.initial_review else (
        datetime.fromisoformat(old_deadline).timestamp() if old_deadline else time.time() + INTERVAL)
    reconcile_worker_status(state["current_stage_dir"])
    launch_pending(state)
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
            # An actual worker failure wakes repair immediately; healthy jobs
            # are reviewed only at the regular half-hour interval.
            if REPAIR_EVENT.wait(timeout=min(60, remaining)):
                REPAIR_EVENT.clear()
                deadline = time.time()
                log("Worker failure received; starting repair review without waiting for the next scheduled check")
            continue
        started = time.time()
        state.update(supervisor_status="reviewing", last_check_at_utc=timestamp(started),
                     next_check_at_utc=None)
        save(state)
        reconcile_worker_status(state["current_stage_dir"])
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
            launch_pending(state)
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
            failure_text = review_log.read_text(errors="replace")[-6000:] if review_log.exists() else ""
            capacity_limited = "usage limit" in failure_text.lower() or "额度" in failure_text
            state["last_error_type"] = "execution_capacity" if capacity_limited else "execution_error"
            log(f"Review {index} execution error: {error}")
            if capacity_limited:
                state["summary"] = "Background reviewer hit its usage limit; stage work is not automatically progressing. Retry at the next 30-minute check."
                log("Reviewer usage limit: retain experiment state and retry at the normal interval")
            if errors >= 3 and not capacity_limited:
                state.update(supervisor_status="blocked", next_check_at_utc=None)
                save(state)
                return
        deadline = max(started + INTERVAL, time.time())
        state.update(supervisor_status="waiting", next_check_at_utc=timestamp(deadline))
        save(state)


if __name__ == "__main__":
    main()
