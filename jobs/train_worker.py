"""Background worker: runs the framework for one training job.

Started by the hospital interface as a separate process (``jobs.launcher``)
so a long run does not block the web app:

    python -m jobs.train_worker <job_id>
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.framework.data_intake import read_any_file, standardize_and_clean  # noqa: E402
from core.framework.runner import run_framework  # noqa: E402
from core.framework.settings import FrameworkSettings  # noqa: E402
from core.settings import load_config, model_store_dir  # noqa: E402
from db import repository as repo  # noqa: E402
from db.bootstrap import resolve_path, stored_path  # noqa: E402
from db.models import Doctor, TrainingJob, utcnow  # noqa: E402
from db.session import session_scope  # noqa: E402


class JobLogger:
    """Appends progress lines to training_jobs.log (flushed every few seconds)."""

    def __init__(self, job_id: int):
        self.job_id, self.buffer, self.last = job_id, [], 0.0
        self.t0 = time.time()

    def __call__(self, msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S} +{time.time() - self.t0:5.0f}s] {msg}"
        print(line, flush=True)
        self.buffer.append(line)
        if time.time() - self.last > 3:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        with session_scope() as s:
            job = s.get(TrainingJob, self.job_id)
            job.log = (job.log or "") + "\n".join(self.buffer) + "\n"
        self.buffer, self.last = [], time.time()


def run_job(job_id: int) -> None:
    cfg = load_config()
    with session_scope() as s:
        job = s.get(TrainingJob, job_id)
        if job is None or job.status not in ("queued", "running"):
            raise SystemExit(f"Job {job_id} is not runnable")
        job.status, job.started_at, job.pid = "running", utcnow(), os.getpid()
        spec = dict(path=job.upload_path, mapping=job.column_mapping, pos=job.target_positive, neg=job.target_negative,
                    quick=job.quick_mode, name=job.dataset_name, actor_id=job.created_by_id)

    log = JobLogger(job_id)
    try:
        log(f"Reading {Path(spec['path']).name}")
        raw = read_any_file(resolve_path(spec["path"]))
        df, report = standardize_and_clean(raw, spec["mapping"], spec["pos"], spec["neg"])
        rep = asdict(report)
        log(f"Cleaned dataset: {rep['final_rows']} rows ({rep['positives']} liver / {rep['negatives']} non-liver); "
            f"removed {rep['removed_conflicting_rows']} conflicting and {rep['removed_exact_duplicates']} duplicate rows")
        with session_scope() as s:
            s.get(TrainingJob, job_id).clean_report = rep

        settings = FrameworkSettings.from_config(cfg, quick=spec["quick"])
        tag = f"hosp-{job_id:04d}-{datetime.now():%Y%m%d}" + ("-quick" if spec["quick"] else "")
        out_dir = model_store_dir() / tag
        card = run_framework(df, settings, out_dir, tag, spec["name"], clean_report=rep, log=log)
        log.flush()

        with session_scope() as s:
            actor = s.get(Doctor, spec["actor_id"])
            mv = repo.register_model_version(s, actor, card, Path(stored_path(out_dir)), "hospital")
            job = s.get(TrainingJob, job_id)
            job.status, job.finished_at, job.model_version_id = "succeeded", utcnow(), mv.id
        log("Finished. The new model is a candidate; an admin must review and activate it.")
        log.flush()
    except Exception as exc:  # noqa: BLE001 - record any failure on the job
        log(f"FAILED: {exc}")
        log.flush()
        with session_scope() as s:
            job = s.get(TrainingJob, job_id)
            job.status, job.finished_at = "failed", utcnow()
            job.error = f"{exc}\n\n{traceback.format_exc()}"
        raise


if __name__ == "__main__":
    run_job(int(sys.argv[1]))
