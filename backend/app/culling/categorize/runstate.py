# app/culling/categorize/runstate.py
"""Persisted state of one classification run — what makes it resumable.

Lives on the Job, in the Job's own JSON, saved by the Job's own `save()`. No parallel
persistence system: the project already stores per-job state that way, and a second
store would be one more thing that can disagree with the first.

FIVE PER-IMAGE STATES (spec section 8). `pending` and `processing` are transient;
`completed`, `failed` and `cancelled` survive a restart. A frame is only `completed`
once its scores are safely in the cache, so a process killed mid-batch resumes with
that frame pending rather than falsely complete.

WHY PER-IMAGE AND NOT A COUNTER. A counter cannot answer "which 45 are left" after a
restart, and it cannot distinguish a frame that failed from one never reached — which
is exactly the difference between "retry it" and "do it". The map is keyed by the
frame's stable id, so it survives reordering.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

PENDING = "pending"
PROCESSING = "processing"
COMPLETED = "completed"
FAILED = "failed"
CANCELLED = "cancelled"

# Run-level status.
IDLE = "idle"
RUNNING = "running"
DONE = "done"
STOPPED = "cancelled"


@dataclass
class ClassificationRun:
    """Progress and per-image state for one job's classification."""
    status: str = IDLE
    total: int = 0
    classifier_version: int = 0
    taxonomy_version: int = 0
    model_id: str = ""
    preset: str = "wedding"
    started_at: Optional[float] = None
    updated_at: Optional[float] = None
    finished_at: Optional[float] = None
    cache_hits: int = 0
    model_calls: int = 0
    # frame_key -> one of the five per-image states
    frames: Dict[str, str] = field(default_factory=dict)
    errors: Dict[str, str] = field(default_factory=dict)
    # The configuration this run CAPTURED at start. A settings change mid-run does not
    # reach it — see the note in worker.classify_async.
    settings: Dict[str, float] = field(default_factory=dict)

    # ---------------------------------------------------------------- counters
    def _count(self, state: str) -> int:
        return sum(1 for v in self.frames.values() if v == state)

    @property
    def completed(self) -> int:
        return self._count(COMPLETED)

    @property
    def failed(self) -> int:
        return self._count(FAILED)

    @property
    def cancelled_count(self) -> int:
        return self._count(CANCELLED)

    @property
    def remaining(self) -> int:
        """Work still to do: anything not completed and not permanently failed.

        A `failed` frame is NOT remaining — it has been attempted and recorded. It moves
        back into the queue only when the user asks for a retry, which is what keeps one
        broken file from re-failing on every resume.
        """
        return self.total - self.completed - self.failed

    @property
    def percent(self) -> float:
        return (100.0 * self.completed / self.total) if self.total else 0.0

    def is_cancelled(self) -> bool:
        return self.status == STOPPED

    # ---------------------------------------------------------------- mutation
    def begin(self, keys: List[str], *, total: Optional[int] = None) -> None:
        """Start or resume. Existing completed/failed entries are preserved — that is
        the whole point — and anything left mid-flight by a killed process is reset to
        pending so it gets picked up again."""
        for k in keys:
            cur = self.frames.get(k)
            if cur in (COMPLETED, FAILED):
                continue
            self.frames[k] = PENDING
        self.total = total if total is not None else len(keys)
        self.status = RUNNING
        self.started_at = self.started_at or time.time()
        self.finished_at = None
        self.touch()

    def mark(self, key: str, state: str, error: Optional[str] = None) -> None:
        self.frames[key] = state
        if state == FAILED and error:
            self.errors[key] = str(error)[:300]
        elif state == COMPLETED:
            self.errors.pop(key, None)
        self.touch()

    def retry_failed(self) -> int:
        """Move failed frames back to pending. Returns how many."""
        n = 0
        for k, v in list(self.frames.items()):
            if v == FAILED:
                self.frames[k] = PENDING
                self.errors.pop(k, None)
                n += 1
        if n:
            self.touch()
        return n

    def cancel(self) -> None:
        """Cancel the run. Completed and failed work is kept; only what had not been
        done yet becomes cancelled."""
        for k, v in list(self.frames.items()):
            if v in (PENDING, PROCESSING):
                self.frames[k] = CANCELLED
        self.status = STOPPED
        self.finished_at = time.time()
        self.touch()

    def finish(self) -> None:
        self.status = DONE
        self.finished_at = time.time()
        self.touch()

    def touch(self) -> None:
        self.updated_at = time.time()

    def pending_keys(self, order: List[str]) -> List[str]:
        """Keys still to process, in the caller's order. Cancelled frames are eligible
        again — resuming a cancelled run is exactly the case this exists for."""
        return [k for k in order
                if self.frames.get(k, PENDING) in (PENDING, PROCESSING, CANCELLED)]

    # ---------------------------------------------------------------- io
    def to_dict(self) -> dict:
        return {"status": self.status, "total": self.total,
                "completed": self.completed, "failed": self.failed,
                "cancelled": self.cancelled_count, "remaining": self.remaining,
                "percent": round(self.percent, 1),
                "classifier_version": self.classifier_version,
                "taxonomy_version": self.taxonomy_version,
                "model_id": self.model_id, "preset": self.preset,
                "started_at": self.started_at, "updated_at": self.updated_at,
                "finished_at": self.finished_at,
                "cache_hits": self.cache_hits, "model_calls": self.model_calls,
                "settings": dict(self.settings),
                "frames": dict(self.frames), "errors": dict(self.errors)}

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "ClassificationRun":
        d = d or {}
        r = cls(status=str(d.get("status", IDLE)), total=int(d.get("total", 0)),
                classifier_version=int(d.get("classifier_version", 0)),
                taxonomy_version=int(d.get("taxonomy_version", 0)),
                model_id=str(d.get("model_id", "")),
                preset=str(d.get("preset", "wedding")),
                started_at=d.get("started_at"), updated_at=d.get("updated_at"),
                finished_at=d.get("finished_at"),
                cache_hits=int(d.get("cache_hits", 0)),
                model_calls=int(d.get("model_calls", 0)),
                frames=dict(d.get("frames") or {}),
                errors=dict(d.get("errors") or {}),
                settings=dict(d.get("settings") or {}))
        return r

    def stale_against(self, classifier_version: int, taxonomy_version: int,
                      model_id: str) -> bool:
        """Has the world moved under this run? A version change must not be resumed
        into — half the job would carry v1 labels and half v2."""
        if not self.frames:
            return False
        return (self.classifier_version != classifier_version
                or self.taxonomy_version != taxonomy_version
                or self.model_id != model_id)

    def reset(self) -> None:
        self.frames.clear()
        self.errors.clear()
        self.status = IDLE
        self.started_at = self.finished_at = None
        self.cache_hits = self.model_calls = 0
        self.touch()
