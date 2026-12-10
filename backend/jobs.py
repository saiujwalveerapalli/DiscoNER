"""Background jobs: long tasks (uploading a large zip, running the model on many documents)
run in worker threads, so requests return at once and the browser polls the progress."""
import logging
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor

from .db import Job, SessionLocal, now

log = logging.getLogger("disconer.jobs")
_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="job")


class Progress:
    """Passed to the job function: progress(done, total, message) stores the progress."""
    def __init__(self, job_id):
        self.job_id = job_id
        self._last = None

    def __call__(self, done, total=None, message=None):
        key = (done, total, message)
        if key == self._last:
            return
        self._last = key
        with SessionLocal() as s:
            job = s.get(Job, self.job_id)
            job.done = done
            if total is not None:
                job.total = total
            if message is not None:
                job.message = message
            job.updated_at = now()
            s.commit()


def submit(kind, fn, *args, total=0):
    """Create a job and run fn(progress, *args) in the background; fn returns the job result (a dict)."""
    job_id = uuid.uuid4().hex
    with SessionLocal() as s:
        s.add(Job(id=job_id, kind=kind, total=total))
        s.commit()

    def run():
        _set(job_id, status="running")
        try:
            result = fn(Progress(job_id), *args)
            _set(job_id, status="done", result=result)
        except Exception as err:
            log.error("job %s failed:\n%s", job_id, traceback.format_exc())
            _set(job_id, status="failed", message=f"{err.__class__.__name__}: {err}")
    future = _pool.submit(run)
    return job_id, future


def _set(job_id, **fields):
    with SessionLocal() as s:
        job = s.get(Job, job_id)
        for k, v in fields.items():
            setattr(job, k, v)
        job.updated_at = now()
        s.commit()


def as_dict(job: Job):
    return {"id": job.id, "kind": job.kind, "status": job.status, "done": job.done, "total": job.total,
            "message": job.message, "result": job.result,
            "created_at": job.created_at.isoformat(), "updated_at": job.updated_at.isoformat()}
