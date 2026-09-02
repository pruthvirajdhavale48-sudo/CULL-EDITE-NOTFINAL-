"""Provable partition of a cull run's input set.

WHY THIS EXISTS
---------------
The cull was a chain of stages that each produced a narrower collection. A frame that
raised inside a stage was simply absent from that stage's output, and absence is
indistinguishable from a deliberate verdict. The run finished with three bucket counts
that could sum to less than the number of files handed in, and nothing noticed.

This module makes the run reconcilable:

  * `Manifest`  — the input set, enumerated ONCE and frozen. Every later question
                  ("did we account for everything?") is asked against this, not against
                  whatever the last stage happened to emit.
  * `ERROR`     — a fourth terminal bucket. A frame that could not be read or scored has
                  a RECORDED outcome instead of vanishing. It is NOT a kind of Rejected:
                  Rejected means "read it, scored it, it failed the quality gate", which
                  is a judgement about a photograph. ERROR means "never got that far",
                  which is a statement about the run.
  * `reconcile` — the terminal check. The four buckets must cover the manifest exactly
                  and must not overlap.

The distinction matters to the person using this. "Rejected 100" tells a photographer
their shoot had 100 weak frames. If 12 of those were really files that failed to decode,
the number is a lie about their photography.

NOTHING HERE MAKES A SELECTION DECISION. No thresholds, no scoring, no ordering. This
module only accounts for frames.
"""
from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

log = logging.getLogger("cullandedit.culling.partition")

# The three verdict buckets, plus the terminal error bucket. ERROR is deliberately last
# and deliberately separate — see the module docstring.
SELECTED = "Selected"
EXTRA = "Extra"
REJECTED = "Rejected"
ERROR = "Error"

VERDICT_BUCKETS: Tuple[str, ...] = (SELECTED, EXTRA, REJECTED)
ALL_BUCKETS: Tuple[str, ...] = (SELECTED, EXTRA, REJECTED, ERROR)


class ReasonCode(str, Enum):
    """Why a frame ended in ERROR. Values are stable strings — they are persisted on the
    job and rendered in the UI, so renaming one is a breaking change."""
    DECODE_FAILED = "DECODE_FAILED"
    EXIF_FAILED = "EXIF_FAILED"
    PREVIEW_FAILED = "PREVIEW_FAILED"
    SCORING_FAILED = "SCORING_FAILED"
    UNREADABLE = "UNREADABLE"
    UNACCOUNTED = "UNACCOUNTED"
    UNKNOWN = "UNKNOWN"


class BucketPartitionError(AssertionError):
    """The buckets do not partition the manifest.

    An AssertionError subclass, mirroring `wb_x10.evaluation.stratified.SplitLeakError`:
    this is a broken invariant, not a runtime condition to be handled. Raised only in
    strict mode (tests/CI); production repairs and flags instead — see `reconcile`.
    """

    def __init__(self, missing: Sequence[str], duplicated: Mapping[str, Sequence[str]]):
        self.missing = list(missing)
        self.duplicated = {k: list(v) for k, v in duplicated.items()}
        bits: List[str] = []
        if self.missing:
            shown = ", ".join(self.missing[:10])
            more = f" (+{len(self.missing) - 10} more)" if len(self.missing) > 10 else ""
            bits.append(f"{len(self.missing)} frame(s) in the manifest reached no bucket: {shown}{more}")
        if self.duplicated:
            shown = ", ".join(f"{fid} in {'+'.join(bs)}" for fid, bs in list(self.duplicated.items())[:10])
            more = f" (+{len(self.duplicated) - 10} more)" if len(self.duplicated) > 10 else ""
            bits.append(f"{len(self.duplicated)} frame(s) in more than one bucket: {shown}{more}")
        super().__init__("; ".join(bits) or "bucket partition invalid")


# ---------------------------------------------------------------------------
# frame_id
# ---------------------------------------------------------------------------
def frame_id_for(path) -> str:
    """Stable id for one input file: sha256 of its RESOLVED absolute path, first 16 hex.

    Derived from the path rather than from file contents so it is cheap (no read) and so
    the same file re-run produces the same id on the same machine — which is what makes a
    before/after bucket diff possible at all. `realpath` collapses symlinks and `..`, so
    two spellings of one path agree.

    It is NOT a content hash: two different files at the same path across runs would share
    an id. That is the correct trade for this purpose — the id identifies a SLOT in the
    shoot, and the regression diff compares two runs over the same files.
    """
    rp = os.path.realpath(os.fspath(path))
    return hashlib.sha256(rp.encode("utf-8")).hexdigest()[:16]


def _identity_key(path: Path) -> Tuple:
    """Deduplication identity for one input path.

    Prefer the filesystem's own answer — (st_dev, st_ino) — because it is exact: it
    collapses hard links, symlinks and, on a case-insensitive volume, two spellings of one
    file, without this code having to guess whether the volume folds case. macOS's
    `realpath` does NOT normalise case, so a path-string comparison alone would let
    `IMG_1.CR3` and `img_1.cr3` through as two frames of the same photograph.

    Falls back to the resolved path when the file cannot be stat'd; such a path is
    unreadable anyway and will be routed to ERROR by the caller.
    """
    try:
        st = path.stat()
        return ("ino", st.st_dev, st.st_ino)
    except OSError:
        return ("path", os.path.realpath(os.fspath(path)))


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ManifestEntry:
    frame_id: str
    path: str          # resolved absolute path
    basename: str


class Manifest:
    """The frozen input set of a cull run.

    Built once at job start and read-only thereafter. `frozen=True` on the entries and the
    absence of any mutator here are the enforcement: a stage cannot quietly add or drop an
    input halfway through and leave the final reconciliation comparing against a moved
    goalpost.
    """

    __slots__ = ("_by_id", "_order")

    def __init__(self, entries: Iterable[ManifestEntry]):
        self._by_id: Dict[str, ManifestEntry] = {}
        self._order: List[str] = []
        for e in entries:
            if e.frame_id in self._by_id:
                continue
            self._by_id[e.frame_id] = e
            self._order.append(e.frame_id)

    @classmethod
    def from_paths(cls, paths: Iterable) -> "Manifest":
        """Enumerate inputs exactly once, de-duplicated by filesystem identity.

        WHICH SPELLING SURVIVES IS NOT THE CALLER'S ORDER. When several paths collapse to
        one inode — a hard link, a symlink, or `IMG_1.CR3` and `img_1.cr3` on a
        case-insensitive volume — "first one wins" would make `frame_id` depend on the
        order the directory happened to be walked in, and the id is required to be stable
        across runs. The group therefore keeps the LEXICOGRAPHICALLY SMALLEST realpath,
        compared bytewise (`os.fsencode`) so the ordering does not shift with locale or
        with how the platform normalises unicode in filenames.

        Group ORDER is still first-appearance, so the manifest reads in scan order; only
        the choice of representative path is normalised.
        """
        # group key -> (representative realpath bytes, representative Path)
        best: Dict[Tuple, Tuple[bytes, Path, str]] = {}
        order: List[Tuple] = []
        for p in paths:
            path = Path(p)
            key = _identity_key(path)
            rp = os.path.realpath(os.fspath(path))
            rp_b = os.fsencode(rp)
            if key not in best:
                best[key] = (rp_b, path, rp)
                order.append(key)
            elif rp_b < best[key][0]:
                best[key] = (rp_b, path, rp)

        entries: List[ManifestEntry] = []
        for key in order:
            _rp_b, path, rp = best[key]
            entries.append(ManifestEntry(frame_id=frame_id_for(rp), path=rp,
                                         basename=os.path.basename(rp)))
        return cls(entries)

    # -- read-only surface ---------------------------------------------------
    def __len__(self) -> int:
        return len(self._order)

    def __iter__(self):
        return (self._by_id[i] for i in self._order)

    def __contains__(self, frame_id: object) -> bool:
        return frame_id in self._by_id

    def ids(self) -> List[str]:
        return list(self._order)

    def id_set(self) -> Set[str]:
        return set(self._by_id)

    def get(self, frame_id: str) -> Optional[ManifestEntry]:
        return self._by_id.get(frame_id)

    def path_of(self, frame_id: str) -> Optional[str]:
        e = self._by_id.get(frame_id)
        return e.path if e else None


# ---------------------------------------------------------------------------
# ERROR entries
# ---------------------------------------------------------------------------
@dataclass
class ErrorEntry:
    """One frame that never reached a verdict, and why."""
    frame_id: str
    path: str
    basename: str
    stage: str                      # the pipeline stage that was executing
    reason_code: str                # a ReasonCode value
    message: str = ""               # the exception text, trimmed

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "path": self.path,
            "basename": self.basename,
            "stage": self.stage,
            "reason_code": self.reason_code,
            "message": self.message,
        }


class ErrorBucket:
    """Collects ERROR frames. One entry per frame_id — the first failure wins.

    First-wins matters: a frame that fails to decode will usually go on to fail scoring
    too, and reporting the scoring failure would point the photographer at the wrong
    thing. The earliest stage is the honest cause.
    """

    def __init__(self) -> None:
        self._by_id: Dict[str, ErrorEntry] = {}

    def add(self, entry: ErrorEntry) -> bool:
        if entry.frame_id in self._by_id:
            return False
        self._by_id[entry.frame_id] = entry
        return True

    def record(self, manifest: Manifest, frame_id: str, stage: str,
               reason_code: ReasonCode | str, exc: BaseException | str | None = None,
               path: str = "", basename: str = "") -> bool:
        e = manifest.get(frame_id)
        msg = ""
        if exc is not None:
            msg = str(exc)
            if len(msg) > 500:
                msg = msg[:500] + "…"
        return self.add(ErrorEntry(
            frame_id=frame_id,
            path=(e.path if e else path),
            basename=(e.basename if e else basename),
            stage=stage,
            reason_code=str(getattr(reason_code, "value", reason_code)),
            message=msg,
        ))

    def ids(self) -> Set[str]:
        return set(self._by_id)

    def entries(self) -> List[ErrorEntry]:
        return list(self._by_id.values())

    def to_list(self) -> List[dict]:
        return [e.to_dict() for e in self._by_id.values()]

    def __len__(self) -> int:
        return len(self._by_id)

    def __contains__(self, frame_id: object) -> bool:
        return frame_id in self._by_id


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------
@dataclass
class PartitionReport:
    counts: Dict[str, int] = field(default_factory=dict)
    partition_repaired: bool = False
    repaired_ids: List[str] = field(default_factory=list)
    duplicated: Dict[str, List[str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "counts": dict(self.counts),
            "partition_repaired": self.partition_repaired,
            "repaired_ids": list(self.repaired_ids),
            "duplicated": {k: list(v) for k, v in self.duplicated.items()},
        }


def reconcile(manifest: Manifest,
              assignments: Mapping[str, str],
              errors: ErrorBucket,
              strict_partition: bool = False) -> PartitionReport:
    """Check the four buckets cover the manifest exactly, and repair or raise.

    `assignments` maps frame_id -> one of Selected/Extra/Rejected. ERROR membership lives
    in `errors`, not in `assignments`, so the two can never disagree about a frame being
    both scored and failed — a frame present in both is a genuine bug and is reported as a
    duplicate rather than silently resolved.

    strict_partition=True  (tests/CI): raise BucketPartitionError naming the ids.
    strict_partition=False (production): sweep unaccounted frames into ERROR as
        UNACCOUNTED, log at ERROR level, and flag `partition_repaired`. The run still
        finishes — a photographer mid-import should not lose a shoot to an invariant — but
        the discrepancy is never absorbed silently.
    """
    manifest_ids = manifest.id_set()
    error_ids = errors.ids()

    # Anything assigned a verdict that is not a real verdict bucket is not a partition
    # member; treat it as unaccounted rather than inventing a fourth verdict.
    verdict_ids: Set[str] = {fid for fid, b in assignments.items() if b in VERDICT_BUCKETS}

    duplicated: Dict[str, List[str]] = {}
    for fid in verdict_ids & error_ids:
        duplicated[fid] = [assignments[fid], ERROR]

    covered = verdict_ids | error_ids
    missing = sorted(manifest_ids - covered)
    # Frames that reached a bucket but were never inputs. This should be impossible; if it
    # happens the manifest was not the source of truth and the report must say so.
    foreign = sorted(covered - manifest_ids)
    for fid in foreign:
        duplicated.setdefault(fid, []).append("not-in-manifest")

    if (missing or duplicated) and strict_partition:
        raise BucketPartitionError(missing, duplicated)

    repaired: List[str] = []
    if missing:
        log.error(
            "Job bucket partition incomplete: %d of %d manifest frames reached no bucket "
            "— sweeping to ERROR/UNACCOUNTED. ids=%s",
            len(missing), len(manifest_ids), ", ".join(missing[:20]),
        )
        for fid in missing:
            errors.record(manifest, fid, stage="reconcile",
                          reason_code=ReasonCode.UNACCOUNTED,
                          exc="frame reached no bucket during the run")
            repaired.append(fid)
    if duplicated:
        log.error("Job bucket partition overlapping: %s",
                  ", ".join(f"{k}={'+'.join(v)}" for k, v in list(duplicated.items())[:20]))

    counts = {b: 0 for b in ALL_BUCKETS}
    for fid in manifest.ids():
        if fid in errors:
            counts[ERROR] += 1
        else:
            b = assignments.get(fid)
            if b in VERDICT_BUCKETS:
                counts[b] += 1
    return PartitionReport(counts=counts,
                           partition_repaired=bool(repaired),
                           repaired_ids=repaired,
                           duplicated=duplicated)
