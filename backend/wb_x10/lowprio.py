"""Make a heavy job yield to the app, so a training run can never starve the FastAPI backend
again (the OOM that froze a live cull).

PLATFORM NOTE: Linux `oom_score_adj` does not exist on macOS — there is no per-process OOM score
here. macOS's memory killer (jetsam) preferentially kills BACKGROUND-QoS / low-priority processes
under pressure, so the correct lever is to run heavy jobs at background QoS + low nice and leave the
backend at normal priority. `deprioritize()` does the in-process part (nice); the strongest form is
launching via `scripts/lowprio_run.sh` (`taskpolicy -b`), which sets background QoS for CPU, I/O and
memory-pressure handling. Call `deprioritize()` at the top of every training / embedding script.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Optional

log = logging.getLogger("wb_x10.lowprio")

# The backend holds this while ANY cull/ingest/deliver runs (see app.pipeline_runner.JOB_LOCK).
# Must resolve to the SAME file the backend writes: JOBS_DIR.parent, i.e. <repo>/data by default.
# parents[2] of backend/wb_x10/lowprio.py is the repo root. Override with CULLEDIT_JOB_LOCK if the
# backend runs with a non-default CULLEDIT_DATA_DIR.
_REPO_ROOT = Path(__file__).resolve().parents[2]
JOB_LOCK = Path(os.environ.get("CULLEDIT_JOB_LOCK", _REPO_ROOT / "data" / ".job_running.lock"))


def deprioritize(reason: str = "") -> None:
    """Best-effort: drop this process's scheduling priority so the app wins contention. Never
    fatal — a job that cannot lower its own priority still runs, just without the protection."""
    try:
        os.nice(19)                                   # lowest normal priority (macOS + Linux)
    except (OSError, PermissionError) as e:           # already niced / not permitted
        log.debug("nice failed (%s)", e)
    log.info("wb_x10 job deprioritized (nice+background) so it yields to the app%s",
             f" — {reason}" if reason else "")


def _lock_is_live() -> bool:
    """True if a job lock exists AND names a backend pid that is still alive (so a crashed backend's
    stale lock does not block heavy jobs forever)."""
    try:
        txt = JOB_LOCK.read_text().strip()
    except OSError:
        return False
    if not txt:
        return False
    try:
        pid = int(txt.splitlines()[0])
        os.kill(pid, 0)                               # probe liveness without signalling
        return True
    except (ValueError, ProcessLookupError):
        return False
    except PermissionError:
        return True                                   # exists but not ours — assume alive


def wait_for_app_idle(poll: float = 5.0, timeout: Optional[float] = None) -> None:
    """Block while the backend is running a cull/ingest/deliver (hard interlock, not scheduling
    discipline), so a heavy job never starts on top of a live cull and OOMs it. Returns immediately
    when idle. `timeout` (seconds) caps the wait; None waits indefinitely."""
    if not _lock_is_live():
        return
    log.info("wb_x10: a cull/ingest is running (%s) — waiting for the app to go idle…", JOB_LOCK)
    t0 = time.time()
    while _lock_is_live():
        if timeout is not None and time.time() - t0 > timeout:
            log.warning("wb_x10: waited %.0fs for the app; proceeding anyway", timeout)
            return
        time.sleep(poll)
    log.info("wb_x10: app idle — starting the heavy job")
