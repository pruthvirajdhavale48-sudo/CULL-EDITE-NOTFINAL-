"""Job & Frame data model + JSON persistence.

A Job points at a folder of CR3s and accumulates per-frame results across all
pipeline modules. Everything is plain dataclasses serialized to a single JSON
file per job under JOBS_DIR — no database, no network.
"""
from __future__ import annotations

import hashlib
import os
import json
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import JOBS_DIR

# Cache of per-file job SUMMARIES for list_all(), keyed by filename -> ((mtime_ns, size), summary).
# A job file is 9–13 MB for a big shoot; re-parsing all 400+ on every dock poll froze the UI.
# Keyed on the file's mtime+size so an updated (or the active) job is re-read while the rest
# are served from memory. Bounded by the number of job files on disk.
_LIST_SUMMARY_CACHE: Dict[str, tuple] = {}
# Serialises list_all() so that concurrent dock polls during a COLD scan (cache empty, e.g.
# right after a restart) queue behind ONE parse instead of each re-parsing all 400+ files in
# parallel and exhausting the request thread pool. Warm calls are sub-second, so the wait is
# negligible; the point is that the expensive first scan happens exactly once.
_LIST_LOCK = threading.Lock()

# PERSISTED across restarts. The in-memory cache above solved repeated polls WITHIN one
# process, but every backend restart started it empty again — measured on this machine at
# 972 accumulated job files: 25s of blocking disk I/O on the very first /jobs call after
# every restart, during which (per the comment above) the dock's repeated polls piled up
# and froze the whole UI. A restart is not rare here (a code fix routinely needs one), so
# "cold once per process" was in practice "cold every few minutes". This sidecar makes a
# restart warm-start from what was already known, and only the jobs that actually changed
# (or are new) since the last save get re-parsed.
_LIST_CACHE_FILE = JOBS_DIR / "_list_cache.json"
_list_cache_loaded_from_disk = False


def _load_list_cache_from_disk() -> None:
    global _list_cache_loaded_from_disk
    if _list_cache_loaded_from_disk:
        return
    _list_cache_loaded_from_disk = True
    try:
        raw = json.loads(_LIST_CACHE_FILE.read_text())
        for name, (key, summary) in raw.items():
            _LIST_SUMMARY_CACHE[name] = (tuple(key), summary)   # JSON has no tuples
    except Exception:
        pass    # missing/corrupt cache file -> the normal cold-scan path handles it


def _save_list_cache_to_disk() -> None:
    try:
        raw = {name: (list(key), summary) for name, (key, summary) in _LIST_SUMMARY_CACHE.items()}
        _LIST_CACHE_FILE.write_text(json.dumps(raw))
    except Exception:
        pass    # best-effort — a failed save just means the next restart is cold again

# One lock per job id, so concurrent save() calls for the SAME job can't interleave.
_SAVE_LOCK_MAP: Dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


class _SaveLocks:
    """_SAVE_LOCKS[job_id] -> a lock, created on first use (thread-safely)."""

    def __getitem__(self, job_id: str) -> threading.Lock:
        lock = _SAVE_LOCK_MAP.get(job_id)
        if lock is None:
            with _LOCKS_GUARD:
                lock = _SAVE_LOCK_MAP.setdefault(job_id, threading.Lock())
        return lock


_SAVE_LOCKS = _SaveLocks()


# Jobs of one click land back-to-back; a fresh click on the same shoot days later must not
# be folded into it. Used only to reconstruct runs for jobs created before run_id existed.
_RUN_GAP_S = 30 * 60

# Mid-flight states — a run holding any of these is still working.
_ACTIVE = {"ingesting", "culling", "resolving_wb", "retouching", "delivering"}
# States a folder can stop at without needing to be picked up again.
_FINISHED = {"delivered", "culled", "error"}
# Least-finished wins, so one stalled folder can't make a run look done.
_STATE_RANK = ["error", "created", "ingesting", "ingested", "culling", "resolving_wb",
               "retouching", "delivering", "culled", "delivered"]


def _run_keys(jobs: List[dict]) -> Dict[str, str]:
    """Which run each job belongs to.

    One click of Edit or Cull on a catalog fans out into a job per subfolder, so
    History was showing twenty rows for one action and the run itself was nowhere to be
    seen. This folds them back into the run: the row is named after the catalog (or
    the shared parent folder) rather than the leaf.
    """
    out: Dict[str, str] = {}
    legacy = []
    for j in jobs:
        if j.get("run_id"):
            out[j["id"]] = j["run_id"]
        else:
            legacy.append(j)

    legacy.sort(key=lambda j: j.get("created_at") or "")
    prev_key = None
    prev_at = None
    prev_scope = None
    for j in legacy:
        scope = (j["kind"], j.get("catalog_path")
                 or str(Path(j.get("source_folder") or "").parent))
        at = _parse_iso(j.get("created_at"))
        same_run = (prev_key is not None and scope == prev_scope and at is not None
                    and prev_at is not None and (at - prev_at).total_seconds() <= _RUN_GAP_S)
        if not same_run:
            prev_key = f"legacy:{j['id']}"
        out[j["id"]] = prev_key
        prev_scope, prev_at = scope, at
    return out


def _parse_iso(s):
    try:
        return datetime.fromisoformat(s) if s else None
    except (TypeError, ValueError):
        return None


def _worst_state(states) -> str:
    """The state of a run = the state of its LEAST-finished folder.

    A run whose 19 folders delivered but whose 20th died mid-ingest is not 'delivered' —
    calling it that is how a photographer loses a folder without ever being told.
    """
    if not states:
        return "created"
    if "error" in states:
        return "error"
    return min(states, key=lambda s: _STATE_RANK.index(s) if s in _STATE_RANK else 99)


class JobState(str, Enum):
    CREATED = "created"
    INGESTING = "ingesting"
    INGESTED = "ingested"
    CULLING = "culling"
    CULLED = "culled"
    RESOLVING_WB = "resolving_wb"
    RETOUCHING = "retouching"
    DELIVERING = "delivering"
    DELIVERED = "delivered"
    ERROR = "error"


@dataclass
class WBAsShot:
    """As-shot white balance — the anchor the whole WB pipeline resolves from."""
    color_temp_as_shot: Optional[float] = None      # -ColorTempAsShot (Kelvin)
    color_temp_measured: Optional[float] = None     # -ColorTempMeasured (Kelvin)
    rggb_levels_as_shot: Optional[List[float]] = None  # -WB_RGGBLevelsAsShot
    # Catalog's as-shot tint (from Lightroom develop settings). Used as fallback when
    # RAW-derived tint is unavailable. This preserves per-photo tint variation from
    # the photographer's original edit metadata.
    color_tint_as_shot: Optional[float] = None

    # Temperature AND Tint computed from the RAW's own neutral + the camera's sensor
    # matrix (app/wb/kelvin.py) — the way Lightroom derives them.
    #
    # The three fields above come from Canon MakerNote tags, which meant (a) tint simply
    # did not exist, so the resolver anchored it at 0 and could only nudge it +-10 while
    # the photographer's own edits run -52..+46, and (b) nothing worked on a Nikon or
    # Sony body, where those tags are absent and every photo fell back to one 5500 K
    # default. Measured held-out against 400 of the photographer's own edits, these beat
    # the Canon tags on temperature and supply a tint that lands within 5 of their choice
    # 89% of the time.
    temp_from_raw: Optional[float] = None           # Kelvin (as-shot / WB setting)
    tint_from_raw: Optional[float] = None           # Lightroom tint units

    # The same conversion applied to the camera's MEASURED levels — its own AWB read of
    # the scene, which every Canon records even when the photographer locks WB manually.
    #
    # This is the per-frame signal. On a fixed-Kelvin shoot the as-shot values above are
    # byte-identical on every frame (stdev 0 across a whole wedding), so anchoring to
    # them hands the entire shoot one white balance — the original "all my photos are
    # blue / WB is the same on every photo" bug. The measured levels still track the
    # light (stdev ~163 K over the same frames).
    temp_measured_raw: Optional[float] = None
    tint_measured_raw: Optional[float] = None

    # --- automatic Lightroom eyedropper (app/wb/eyedropper.py) -------------------
    # Temperature/Tint solved from a NEUTRAL OBJECT measured on the sensor, which no
    # per-body conversion bias can touch. None when no trustworthy neutral existed —
    # the existing WB stack then runs exactly as before.
    temp_eyedrop: Optional[float] = None
    tint_eyedrop: Optional[float] = None
    eyedrop_confidence: Optional[float] = None
    eyedrop_source: Optional[str] = None      # "subject" | "scene"


@dataclass
class Frame:
    # --- identity ---
    raw_path: str
    basename: str                     # stem, e.g. "TJSD6246"
    # --- EXIF (Module 1) ---
    iso: Optional[float] = None
    shutter: Optional[str] = None
    aperture: Optional[float] = None
    lens: Optional[str] = None
    camera: Optional[str] = None      # body model — a v2 (camera-aware) model's one-hot
    capture_time: Optional[str] = None   # ISO-8601
    capture_epoch: Optional[float] = None
    # Raw EXIF Flash value — int bitmask (bit 0 = fired) under exiftool -n, or a string
    # like "Off, Did not fire" without it. Kept verbatim; `scene_classifier._flash_fired`
    # owns the interpretation. `Optional[object]` because both shapes are legitimate and
    # normalising here would put a second interpretation of the tag in the codebase.
    flash: Optional[object] = None
    orientation: Optional[int] = None
    wb: WBAsShot = field(default_factory=WBAsShot)
    preview_path: Optional[str] = None   # extracted embedded JPEG preview

    # --- clustering (Module 1) ---
    cluster_id: Optional[int] = None

    # --- culling (Module 2) ---
    quality_score: Optional[float] = None
    blink_flag: Optional[bool] = None
    focus_flag: Optional[bool] = None      # True == focus problem
    duplicate_group: Optional[int] = None
    bucket: Optional[str] = None
    # Plain-English WHY for the bucket ("Eyes closed", "Duplicate — a better shot was kept"…)
    reason: Optional[str] = None           # Selected | Extra | Rejected

    # --- categorisation (additive metadata) ---
    # Event/subject labels from app/culling/categorize. Populated AFTER bucketing and
    # read by the sidecar writer. Nothing in this dict may ever influence `bucket`,
    # `reason`, a star rating or a colour label — those are decided upstream and are
    # read-only inputs to categorisation.
    categories: Optional[Dict[str, Any]] = None
    # The small slice of the cull's vision output that classification needs, snapshotted
    # during culling so classification can run later — in its own thread, or in a fresh
    # process after a restart — without a second detector pass. Face areas, frontality
    # and sharpness only; embeddings are far too large and are not needed once the
    # identity clustering has run.
    vision: Optional[Dict[str, Any]] = None

    # --- WB resolve (Module 4) ---
    wb_tier: Optional[str] = None          # EXACT|STRONG|ESTIMATE|POOL_ANCHOR
    resolved_temp: Optional[float] = None
    resolved_tint: Optional[float] = None
    resolved_exposure: Optional[float] = None
    layer3: Dict[str, Any] = field(default_factory=dict)
    develop: Dict[str, Any] = field(default_factory=dict)   # all other Lr sliders
    # Per-photo tone CORRECTIONS from this photo's own histogram (app/tone.py), kept
    # apart from `develop` because they compose differently: `develop` carries the
    # model's learned STYLE, which a preset replaces outright, while these describe what
    # THIS frame needs and stay valid on top of whatever look is chosen.
    auto_tone: Dict[str, float] = field(default_factory=dict)
    confidence: Optional[float] = None

    # --- delivery (Module 6) ---
    sidecar_path: Optional[str] = None

    @property
    def uid(self) -> str:
        """Stable per-PHOTO id. Derived from raw_path, which is genuinely unique.

        `basename` is NOT an identity: a camera's counter wraps, so one catalog here has
        3,029 duplicate basenames and a single 5,715-frame job had 1,122. Keying on it
        meant the preview index collapsed duplicates (last wins) while the bucket endpoint
        took the FIRST match — so the photographer could be looking at one photo and mark
        a different one. Computed, never stored, so old jobs get it for free.
        """
        return hashlib.md5(self.raw_path.encode("utf-8")).hexdigest()[:12]

    @property
    def frame_id(self) -> str:
        """Identity used by the cull's input manifest and bucket reconciliation.

        Deliberately NOT `uid`. `uid` is md5 of the raw_path AS GIVEN and is already load-
        bearing for the preview index and the bucket endpoint, so its value must not move.
        `frame_id` is sha256 of the RESOLVED path, which is what makes two spellings of one
        file (symlink, hard link, case variant on a case-insensitive volume) agree — the
        property the partition check depends on.

        The one definition lives in `culling.partition.frame_id_for`; this only forwards to
        it, so the manifest and the frames can never drift apart. Computed, never stored,
        so jobs saved before this existed get it for free.
        """
        from ..culling.partition import frame_id_for
        return frame_id_for(self.raw_path)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["uid"] = self.uid
        d["frame_id"] = self.frame_id
        return d

    @staticmethod
    def from_dict(d: dict) -> "Frame":
        d = dict(d)
        d.pop("uid", None)          # computed from raw_path, never read back
        d.pop("frame_id", None)     # likewise — recomputed from the resolved raw_path
        wb = WBAsShot(**(d.pop("wb", {}) or {}))
        return Frame(wb=wb, **d)


@dataclass
class Job:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    name: str = "Untitled"
    source_folder: str = ""
    # EXTRA folders this job also covers. A catalog shoot is often split across card
    # folders (100EOSR6, 101EOSR6, …) that the photographer wants culled as ONE session —
    # picking them one at a time would rank each card against itself instead of the shoot.
    # `source_folder` stays the primary (name, History, back-compat); these are unioned
    # with it at ingest. Empty = the single-folder behaviour, unchanged.
    extra_folders: List[str] = field(default_factory=list)
    # Owning .lrcat, if this job came from a catalog. Enables the Smart Preview
    # fallback when the source_folder's RAW originals are offline.
    catalog_path: Optional[str] = None
    state: str = JobState.CREATED.value
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    frames: List[Frame] = field(default_factory=list)
    clusters: Dict[str, Any] = field(default_factory=dict)   # cluster metadata
    delivery_cap: Optional[int] = None
    # Which Lightroom colour label each bucket gets, chosen on the job-creation screen.
    # None = the CULL_MARKS defaults. Kept on the JOB rather than in cull options because
    # it is a delivery convention, not a detection setting.
    color_labels: Optional[Dict[str, str]] = None
    # What this job is for — drives the History tab and how a crashed job resumes.
    kind: str = "cull"                       # "cull" | "edit"
    # The RUN this job belongs to. One click of Edit or Cull on a catalog fans out into
    # one backend job PER FOLDER — so a single run on a wedding produced twenty History
    # rows, one per subfolder, and the photographer could not see the run at all. Jobs from
    # the same click share a run_id and are shown as ONE row, named after the catalog (or
    # the shared parent folder) rather than the leaf.
    run_id: Optional[str] = None
    run_label: Optional[str] = None
    # Catalog filters chosen in the Filters panel (star rating / colour label /
    # flag / camera / file type). Only photos matching these are ingested.
    filters: Optional[Dict[str, Any]] = None
    # Settings the run was started with, so a resumed job repeats it faithfully.
    options: Optional[Dict[str, Any]] = None
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    errors: List[str] = field(default_factory=list)
    progress: Dict[str, Any] = field(default_factory=dict)   # {stage, processed, total, current_label, started_at, state}
    # Classification run state — status/total/completed/failed plus the per-image map
    # that makes a run resumable. Kept in the JOB's own JSON rather than a parallel
    # store, so there is exactly one thing that can be out of date. Independent of
    # `progress`: classification progress is never derived from culling progress.
    classification: Dict[str, Any] = field(default_factory=dict)
    categories: Dict[str, Any] = field(default_factory=dict)

    # --- persistence ---
    @property
    def path(self) -> Path:
        return JOBS_DIR / f"{self.id}.json"

    @property
    def cache_dir(self) -> Path:
        d = JOBS_DIR / self.id / "previews"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(self) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat()
        payload = {
            "id": self.id,
            "name": self.name,
            "source_folder": self.source_folder,
            "extra_folders": self.extra_folders,
            "catalog_path": self.catalog_path,
            "state": self.state,
            "kind": self.kind,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "delivery_cap": self.delivery_cap,
            "color_labels": self.color_labels,
            "filters": self.filters,
            "options": self.options,
            "errors": self.errors,
            "clusters": self.clusters,
            "progress": self.progress,
            "classification": self.classification,
            "categories": self.categories,
            "frames": [f.to_dict() for f in self.frames],
        }
        # The tmp name must be UNIQUE per save, not a fixed "{id}.json.tmp".
        # Ingest, culling and delivery all save the same job from different threads;
        # with a shared tmp name two saves interleave inside the SAME file and the
        # replace() publishes the mess. That is not theoretical — it corrupted a real
        # 7,629-frame job ("Extra data: line 320474"), losing the whole cull. The lock
        # serialises saves within this process; the unique name means that even if
        # something slips past it, each writer still gets its own file.
        with _SAVE_LOCKS[self.id]:
            tmp = self.path.with_suffix(f".json.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
            try:
                tmp.write_text(json.dumps(payload, indent=2))
                tmp.replace(self.path)
            finally:
                tmp.unlink(missing_ok=True)   # replace() consumed it; this is the error path

    @staticmethod
    def load(job_id: str) -> "Job":
        p = JOBS_DIR / f"{job_id}.json"
        d = json.loads(p.read_text())
        frames = [Frame.from_dict(fd) for fd in d.pop("frames", [])]
        return Job(frames=frames, **d)

    @staticmethod
    def list_all() -> List[dict]:
        """Summary of every job — powers the History tab and the task dock. Newest first.

        A job file holds full per-frame data and can be 9–13 MB for a big shoot, so parsing
        ALL of them on every poll (413 files, hundreds of MB) took >10 s — and because the
        dock polls this endpoint every couple of seconds, the calls piled up, exhausted the
        request thread pool and froze the whole UI while an import was running. The summary
        of a job only changes when its file does, so we CACHE each file's summary keyed by
        (path, mtime, size): the one active job is re-parsed each poll, the other 400+ are
        served from cache. First call after a restart is still a full scan; every call after
        is near-instant.
        """
        _load_list_cache_from_disk()
        out = []
        misses = 0
        with _LIST_LOCK:
          for p in sorted(JOBS_DIR.glob("*.json")):
            if p.name == _LIST_CACHE_FILE.name:
                continue
            key = None
            try:
                st = p.stat()
                key = (st.st_mtime_ns, st.st_size)
                cached = _LIST_SUMMARY_CACHE.get(p.name)
                if cached is not None and cached[0] == key:
                    if cached[1] is not None:      # None = cached "this is not a job file"
                        out.append(cached[1])
                    continue
                misses += 1
                d = json.loads(p.read_text())
                clusters = d.get("clusters") or {}
                summary = {
                    "id": d["id"], "name": d["name"], "state": d["state"],
                    "kind": d.get("kind", "cull"),
                    "created_at": d["created_at"],
                    "updated_at": d.get("updated_at") or d["created_at"],
                    "frame_count": len(d.get("frames", [])),
                    "source_folder": d.get("source_folder"),
                    "catalog_path": d.get("catalog_path"),
                    "run_id": d.get("run_id"),
                    "run_label": d.get("run_label"),
                    "progress": d.get("progress") or {},
                    "classification": d.get("classification") or {},
                    "categories": d.get("categories") or {},
                    "cull_counts": clusters.get("cull_counts"),
                    "delivered": clusters.get("delivered"),
                    "errors": d.get("errors") or [],
                }
                _LIST_SUMMARY_CACHE[p.name] = (key, summary)
                out.append(summary)
            except Exception:
                # A NEGATIVE result gets cached too — measured on this machine: of 1645
                # *.json files under JOBS_DIR, 673 are NOT job records (debug-report
                # sidecars and similar) and would raise here (missing "id"/"created_at"/
                # etc., or invalid JSON). Before this, a file that failed to parse as a
                # job was never cached at all, so it was re-read and re-fail-parsed on
                # EVERY single call to this function, forever — 673 wasted reads on
                # every dock/History poll, permanently, regardless of the disk-persisted
                # cache above. `key` can be None if even p.stat() failed (e.g. deleted
                # mid-scan) — never cache that, there's nothing stable to key it on.
                if key is not None:
                    _LIST_SUMMARY_CACHE[p.name] = (key, None)
                continue
          if misses:
              # Drop entries for job files that no longer exist (cleared History, etc.) so
              # the disk cache doesn't grow forever, then persist — but only when this scan
              # actually did real work; a fully-warm scan has nothing new worth writing.
              live_names = {p.name for p in JOBS_DIR.glob("*.json") if p.name != _LIST_CACHE_FILE.name}
              for stale in list(_LIST_SUMMARY_CACHE):
                  if stale not in live_names:
                      _LIST_SUMMARY_CACHE.pop(stale, None)
              _save_list_cache_to_disk()
        out.sort(key=lambda j: j.get("updated_at") or "", reverse=True)
        return out

    @staticmethod
    def list_runs() -> List[dict]:
        """History, as the photographer thinks of it: one row per RUN, not per folder.

        Clicking Edit on a wedding catalog fans out into one backend job per subfolder, so
        History was showing twenty rows for one action — and the run itself, the thing they
        actually started, was nowhere. Here the jobs are folded back into the run: the row
        is named after the catalog (or the folder its subfolders share), the photo and
        kept/rejected/edited counts are summed, and the state is the honest worst case —
        a run is only "done" when every folder in it is.
        """
        jobs = Job.list_all()
        keys = _run_keys(jobs)

        runs: Dict[str, dict] = {}
        for j in jobs:
            key = keys[j["id"]]
            r = runs.get(key)
            if r is None:
                r = {
                    "run_id": key,
                    "kind": j["kind"],
                    "name": j.get("run_label") or j["name"],
                    "catalog_path": j.get("catalog_path"),
                    "created_at": j["created_at"],
                    "updated_at": j["updated_at"],
                    "jobs": [],
                    "folders": [],
                    "frame_count": 0,
                    "cull_counts": None,
                    "delivered": 0,
                    "errors": [],
                }
                runs[key] = r

            r["jobs"].append(j["id"])
            if j.get("source_folder"):
                r["folders"].append(j["source_folder"])
            r["frame_count"] += j.get("frame_count") or 0
            r["delivered"] += j.get("delivered") or 0
            r["errors"].extend(j.get("errors") or [])
            r["updated_at"] = max(r["updated_at"], j["updated_at"])
            r["created_at"] = min(r["created_at"], j["created_at"])

            cc = j.get("cull_counts")
            if cc:
                acc = r["cull_counts"] or {}
                for k, v in cc.items():
                    acc[k] = (acc.get(k) or 0) + (v or 0)
                r["cull_counts"] = acc

        # The run's state is the state of its least-finished folder: if one of twenty is
        # still mid-ingest, the run is not done, and offering "Continue" is the whole point
        # of this screen.
        by_id = {j["id"]: j for j in jobs}
        for r in runs.values():
            # Name the run after what the photographer actually picked: the catalog, or the
            # folder its subfolders share. "100CANON" twenty times over tells them nothing
            # about which wedding it was.
            if not r.get("run_label"):
                if r.get("catalog_path"):
                    r["name"] = Path(r["catalog_path"]).stem
                elif len(r["folders"]) > 1:
                    common = os.path.commonpath(r["folders"])
                    r["name"] = Path(common).name or r["name"]

            states = [by_id[i]["state"] for i in r["jobs"]]
            r["state"] = _worst_state(states)
            r["folder_count"] = len(r["folders"])
            r["running"] = any(s in _ACTIVE for s in states)
            # Resume the first folder that hasn't finished.
            unfinished = [i for i in r["jobs"]
                          if by_id[i]["state"] not in _FINISHED]
            r["resume_job_id"] = unfinished[0] if unfinished else None
            r["progress"] = by_id[r["jobs"][0]].get("progress") or {}

        out = list(runs.values())
        out.sort(key=lambda r: r.get("updated_at") or "", reverse=True)
        return out