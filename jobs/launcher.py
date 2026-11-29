"""Start training jobs in a separate process and detect jobs whose process died."""

from __future__ import annotations

import os
import subprocess
import sys

from core.settings import PROJECT_ROOT, upload_dir
from db.models import TrainingJob, utcnow


def start_job(job_id: int) -> int:
    log_dir = upload_dir().parent / "job_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    out = open(log_dir / f"job_{job_id}.log", "ab")  # noqa: SIM115 - handed to the child process
    proc = subprocess.Popen(
        [sys.executable, "-m", "jobs.train_worker", str(job_id)],
        cwd=PROJECT_ROOT, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        start_new_session=True, env={**os.environ, "PYTHONWARNINGS": "ignore"},
    )
    return proc.pid


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # a finished child that was never reaped is a zombie: treat as dead
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().split()[2] != "Z"
    except OSError:
        return True


def mark_dead_jobs(session) -> None:
    for job in session.query(TrainingJob).filter(TrainingJob.status == "running"):
        if not _alive(job.pid):
            job.status, job.finished_at = "failed", utcnow()
            job.error = job.error or "The training process stopped unexpectedly (e.g. the app or container was restarted)."
