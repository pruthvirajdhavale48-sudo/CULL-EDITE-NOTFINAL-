"""Isolated editing worker: expensive inference cannot hold the API's Python GIL."""
import os
import sys
import threading
import time
from ..ingest.job_model import Job, JobState


def run(job_id):
    from .resolver import resolve_job
    job = Job.load(job_id)
    last = 0.0
    last_stage = None
    def progress(stage, done, total, message=''):
        nonlocal last, last_stage
        job.progress = {'stage': stage, 'processed': done, 'total': total,
                        'current_label': message, 'state': 'running'}
        now = time.monotonic()
        if stage != last_stage or now-last >= 1.0 or done >= total:
            job.save()
            last, last_stage = now, stage
    try:
        resolve_job(job, progress_cb=progress)
        if job.errors:
            raise RuntimeError('; '.join(job.errors))
        delivery = job.options.get('edit_delivery')
        if delivery is not None:
            from ..delivery.service import deliver_job
            progress('delivering', 0, len(job.frames), 'Writing edits…')
            deliver_job(job, out_dir=delivery.get('out_dir'), options=delivery['options'], progress_cb=progress)
            if job.errors:
                raise RuntimeError('; '.join(job.errors))
        job.progress = {'stage': 'delivered' if delivery is not None else 'wb_done', 'processed': len(job.frames),
                        'total': len(job.frames), 'state': 'done'}
        job.save()
    except Exception as error:
        job.state = JobState.ERROR.value
        job.errors.append(str(error))
        job.progress = {'stage': 'error', 'message': str(error), 'state': 'error'}
        job.save()
        raise


if __name__ == '__main__':
    parent = os.getppid()
    def watch_parent():
        while True:
            time.sleep(1)
            if os.getppid() != parent:
                os._exit(1)
    threading.Thread(target=watch_parent, daemon=True).start()
    run(sys.argv[1])
