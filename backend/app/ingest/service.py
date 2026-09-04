"""Ingestion orchestration — folder of CR3s -> populated, clustered Job."""
from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

from ..config import SETTINGS
from . import exif
from .clustering import cluster_frames
from .job_model import Job, JobState

log = logging.getLogger("cullandedit.ingest")

# MEASURED against a real 6,640-file shoot on a slow external drive (cold cache,
# no OS page-cache help — the case that actually matters, since ingest never re-reads
# a file). Each exiftool call spends almost all of its wall time WAITING on I/O, not
# on CPU (a single-file cold call: 1.77s wall / 0.12s CPU), so this is I/O-bound work
# and benefits from more concurrent threads than there are cores — a warm re-read of
# the same file drops to 0.13s, confirming it really is disk latency, not exiftool
# being slow. Four configs, three separate cold 160-file samples:
#
#     workers=8  chunk=40 (the old default)   189 ms/file  -> ~21 min / 6,640 files
#     workers=16 chunk=10                     118 ms/file  -> ~13 min
#     workers=20 chunk=8                      110-115 ms/file -> ~12.6 min   <- plateau
#     workers=32 chunk=5                      113 ms/file  -> no further gain
#
# ~40% faster in real minutes, from concurrency/chunk-size alone — no algorithm change.
# Smaller chunks have a second, independent benefit: progress only reports once a whole
# chunk finishes, so chunk=40 could show 0/6640 for a long stretch on cold, variable
# per-file I/O even while real work was happening. chunk=8 reports roughly 5x more often.
CHUNK = int(os.environ.get("CULLEDIT_INGEST_CHUNK", "8"))    # files per exiftool call
# exiftool is single-threaded per process, so we run several in parallel. I/O-bound, so
# the cap intentionally exceeds core count; scales a little with cores for machines with
# more to spare, capped at the measured plateau. Tunable via env for slower disks.
WORKERS = int(os.environ.get("CULLEDIT_INGEST_WORKERS",
                             min(20, max(4, (os.cpu_count() or 4) * 3))))


def _process_chunk(chunk: List[Path], cache_dir: Path, extract_previews: bool):
    """Metadata + preview for one chunk (runs in a worker thread → own exiftool).

    Uses the FAST metadata read (no slow Canon WB MakerNotes); WB tags are loaded
    lazily at resolve time.
    """
    recs = exif.read_batch(chunk, fast=True)
    previews = exif.extract_previews_batch(chunk, cache_dir) if extract_previews else {}
    frames = []
    for rp in chunk:
        f = exif.build_frame(rp, recs.get(str(rp.resolve()), {}))
        prev = previews.get(rp.stem)
        f.preview_path = str(prev) if prev else None
        _eyedrop(f)
        frames.append(f)
    return frames


# The automatic eyedropper costs a Bayer read of the RAW (measured 1.11 s on a 45 MP CR3,
# 0.41 s on 20 MP — dominated by pulling the file off disk, not by compute). That is real
# money on top of a ~250 ms/file ingest, so it is opt-in via CULLEDIT_EYEDROPPER=1 until
# it is proven to beat the metadata anchor on real shoots. See app/wb/eyedropper.py — on
# the couple set that motivated it, it correctly DEFERRED (confidence 0.25 vs a 0.45 gate)
# rather than claim a neutral it did not trust.
EYEDROPPER = os.environ.get("CULLEDIT_EYEDROPPER", "0") == "1"


def _eyedrop(f) -> None:
    """Attach an eyedropper solve to a frame, if one is trustworthy. Never raises, never
    blocks ingest — a WB refinement must not be able to fail an import."""
    if not EYEDROPPER or not f.preview_path:
        return
    try:
        from ..wb.eyedropper import eyedrop
        e = eyedrop(f.raw_path, f.preview_path)
        if e is None:
            return
        f.wb.temp_eyedrop = round(e.temp, 1)
        f.wb.tint_eyedrop = round(e.tint, 2)
        f.wb.eyedrop_confidence = round(e.confidence, 3)
        f.wb.eyedrop_source = e.source
    except Exception as ex:            # pragma: no cover - defensive
        log.debug("eyedropper failed for %s: %s", f.basename, ex)


def _identity_key(path: Path):
    """Filesystem identity for dedup — shared with the cull's input manifest.

    Imported lazily so this module keeps no import-time dependency on the culling
    package (ingest must work with culling absent, e.g. in a metadata-only run).
    """
    from ..culling.partition import _identity_key as _k
    return _k(path)


def _dedup_copies(paths: List[Path]) -> List[Path]:
    """Collapse identical COPIES of the same RAW that live in multiple sub-folders.

    A photographer routinely keeps 2–3 copies of a shoot (originals / selects / "not
    selected"), so a RECURSIVE scan of a parent folder counts each copy as its own photo —
    a 1,100-frame shoot then shows as ~3,300. Identity = (basename stem, file size): a true
    copy matches both, so it merges; a camera counter-wrap duplicate (a genuinely DIFFERENT
    photo that happens to share a basename) has different content and therefore a different
    size, so it is NEVER merged. The first (sorted) path wins, deterministically.
    """
    seen: set = set()
    out: List[Path] = []
    for p in paths:
        try:
            sz = p.stat().st_size
        except OSError:
            sz = -1
        key = (p.stem.lower(), sz)
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def discover_raws(folder: Path) -> List[Path]:
    """RAW files in `folder`. Falls back to a RECURSIVE scan when the top level
    holds none — photographers routinely point at a shoot folder whose photos sit
    one level down (e.g. "Bride/Bride/*.CR3"), and a flat scan found nothing there
    and failed with "No RAW files found". Duplicate copies across sub-folders are
    collapsed so the same photo isn't culled two or three times."""
    if not folder.is_dir():
        return []
    top = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in exif.RAW_EXTS
        # Skip macOS AppleDouble/hidden files. On an exFAT/FAT card (like this One Touch drive)
        # macOS writes a "._SAJ52443.CR3" metadata twin next to every "SAJ52443.CR3"; it has a
        # .cr3 suffix but is NOT a photo, and including it doubled every folder's count.
        and not p.name.startswith(".")
    )
    if top:
        return _dedup_copies(top)
    nested = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in exif.RAW_EXTS
        and not any(part.startswith(".") for part in p.relative_to(folder).parts)
    )
    deduped = _dedup_copies(nested)
    if nested:
        log.info("No RAWs directly in %s — found %d in sub-folders (%d unique after collapsing copies)",
                 folder, len(nested), len(deduped))
    return deduped


# --- shared decoded-preview cache -------------------------------------------------
# Decoding a Smart Preview costs ~280 ms and is CPU-bound, so re-importing the same
# folders was paying the whole bill again. The result depends only on the source file, so
# it is cached across jobs. Bounded, because a big catalog is ~2-3 GB of previews and an
# unbounded cache on the photographer's disk is not ours to grow.
from .job_model import JOBS_DIR as _JOBS_DIR       # noqa: E402

PREVIEW_CACHE_DIR = _JOBS_DIR / "_preview_cache"
PREVIEW_CACHE_MAX_BYTES = int(
    float(os.environ.get("CULLEDIT_PREVIEW_CACHE_GB", "8")) * 1024 ** 3)


def _preview_cache_key(src: str) -> Optional[str]:
    """Identity of a source file: path + mtime + size. An edited/replaced source yields a
    different key, so a stale preview can never be served."""
    try:
        st = os.stat(src)
    except OSError:
        return None
    import hashlib
    h = hashlib.sha1(f"{src}|{int(st.st_mtime)}|{st.st_size}".encode()).hexdigest()
    return h[:20]


def _preview_cache_get(src: str) -> Optional[Path]:
    key = _preview_cache_key(src)
    if not key:
        return None
    p = PREVIEW_CACHE_DIR / f"{key}.jpg"
    if p.is_file() and p.stat().st_size > 0:
        try:
            os.utime(p, None)          # touch: newest-used survives eviction
        except OSError:
            pass
        return p
    return None


def _preview_cache_put(src: str, decoded: Path) -> None:
    key = _preview_cache_key(src)
    if not key or not decoded.is_file():
        return
    try:
        PREVIEW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        dst = PREVIEW_CACHE_DIR / f"{key}.jpg"
        tmp = dst.with_suffix(".jpg.tmp")
        import shutil
        shutil.copy2(decoded, tmp)
        os.replace(tmp, dst)           # atomic: a reader never sees a half-written file
    except Exception as e:             # a cache miss must never fail an import
        log.debug("preview cache write failed for %s: %s", src, e)


def _preview_cache_prune() -> None:
    """Evict least-recently-used previews once over the cap. Best-effort and never fatal."""
    try:
        if not PREVIEW_CACHE_DIR.is_dir():
            return
        files = [(p.stat().st_atime, p.stat().st_size, p)
                 for p in PREVIEW_CACHE_DIR.glob("*.jpg")]
        total = sum(sz for _, sz, _ in files)
        if total <= PREVIEW_CACHE_MAX_BYTES:
            return
        for _, sz, p in sorted(files):                  # oldest-used first
            p.unlink(missing_ok=True)
            total -= sz
            if total <= PREVIEW_CACHE_MAX_BYTES * 0.9:  # trim below the cap, not to it
                break
    except Exception as e:
        log.debug("preview cache prune failed: %s", e)


def _ingest_smart_previews(job: Job, progress_cb=None) -> Job:
    """Ingest from the catalog when the RAW originals are offline.

    Pixels are found in the best source still available, in order:

        1. Smart Previews          `<Catalog> Smart Previews.lrdata` — lossy DNGs
        2. Lightroom's own previews `<Catalog> Previews.lrdata` — the render cache it
                                    builds for every photo it has ever displayed

    The second source exists because the first is OPTIONAL. A photographer who never
    ticked "Build Smart Previews" has none, and with their drive unplugged the app used to
    refuse the shoot outright — while Lightroom sat there happily showing them the same
    photos from a preview cache right beside the catalog.

    Either way the frame's `preview_path` is what the whole edit pipeline reads, and the
    catalog write matches by basename, so no original file is ever needed.
    """
    from .job_model import Frame
    from . import lr_preview_source
    from .smart_preview_source import list_folder_previews, decode_to_jpeg

    lrcat = Path(job.catalog_path)

    # Every folder this job covers — the primary plus any the photographer added, culled
    # as ONE session so the shoot is ranked as a whole rather than each card folder
    # against itself. A single folder behaves exactly as before.
    folders = [job.source_folder, *(job.extra_folders or [])]

    def _collect(lister):
        out = []
        seen: set = set()
        for f in folders:
            try:
                for it in (lister(lrcat, f) or []):
                    # Dedup ACROSS overlapping folder selections. A photographer who ticks a
                    # parent folder AND its sub-folders (e.g. "Keerthana 30th" + R5 + R6) would
                    # otherwise ingest every sub-folder photo TWICE — the parent listing already
                    # covers them — so a 1,641-frame shoot shows as 3,282. Keyed by the catalog's
                    # global photo id (falling back to the preview/source path), so each photo is
                    # ingested exactly once no matter how many selected folders contain it.
                    key = (it.get("uuid") or it.get("sp_path") or it.get("preview_path")
                           or it.get("raw_path") or it.get("base"))
                    if key is not None and key in seen:
                        continue
                    if key is not None:
                        seen.add(key)
                    out.append(it)
            except Exception as e:                     # one bad folder must not sink the run
                log.warning("Job %s: could not list previews for %s (%s)", job.id, f, e)
        return out

    items = _collect(list_folder_previews)
    source = "Smart Preview"
    decode = decode_to_jpeg
    src_key = "sp_path"

    if not items:
        items = _collect(lr_preview_source.list_folder_previews)
        source = "Lightroom preview"
        decode = lr_preview_source.decode_to_jpeg
        src_key = "preview_path"

    if not items:
        job.errors.append(
            f"Originals are offline for {job.source_folder}, and {lrcat.name} has neither "
            f"Smart Previews nor rendered previews for it. Reconnect the drive, or in "
            f"Lightroom use Library ▸ Previews ▸ Build Smart Previews."
        )
        job.state = JobState.ERROR.value
        job.save()
        return job

    log.info("Job %s: originals offline — editing from %ss (%d photos)",
             job.id, source, len(items))

    total = len(items)
    if progress_cb:
        progress_cb("ingest", 0, total,
                    f"Reading {total} {source}s (originals offline)")

    cache = Path(job.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    # Culling never reads frame.wb (only the EDIT path's WB resolver does), and a cull
    # job's sidecar can't write white balance anyway — resolved_temp is None, so the
    # keys are skipped. Reading it cost a SECOND exiftool subprocess per photo (~94 ms,
    # about a quarter of the whole import) for a value nothing would use.
    want_wb = (source == "Smart Preview") and job.kind != "cull"

    def work(it):
        # Re-culling the same folders (a second pass, different settings) used to re-decode
        # every Smart Preview from scratch — by far the most expensive part of an import
        # (~280 ms/photo, and measured CPU-bound: more workers do not help). The decoded
        # JPEG depends only on the source file, so it is cached ACROSS jobs, keyed by
        # path+mtime+size — a repeat import is near-instant, and an edited source re-decodes
        # because its key changes.
        cached = _preview_cache_get(it[src_key])
        if cached is not None:
            preview = str(cached)
        else:
            out = cache / f"{it['base']}.jpg"
            ok = decode(it[src_key], out)
            # Smart Previews come out of the DNG in SENSOR orientation — measured, 18 of 20
            # arrive with EXIF orientation 6, i.e. lying on their side. The code used to
            # ASSERT they were already upright, so a vertical shot was analysed (and shown)
            # rotated 90°, which costs 3 of every 4 faces on vertical photos and made the
            # grid look sideways. Bake the rotation in so orientation=1 is actually true.
            if ok:
                exif._stand_upright(out)
                _preview_cache_put(it[src_key], out)
            preview = str(out) if ok else None

        f = Frame(raw_path=it["raw_path"], basename=it["base"], orientation=1)
        f.preview_path = preview
        f.capture_time = it.get("capture")
        f.capture_epoch = exif._parse_epoch(it.get("capture"))

        # White balance, from the Smart Preview's own DNG tags. Without this an offline
        # edit has no WB anchor at all and every photo falls back to a flat 5500 K — which
        # would silently overwrite the true white balance of the entire shoot. A rendered
        # Lightroom preview carries no neutral, so it gets none, and the resolver leaves
        # WB alone rather than inventing one.
        if want_wb:
            wb = exif.dng_white_balance(it[src_key])
            if wb:
                f.wb.temp_from_raw = wb.get("temp_from_raw")
                f.wb.tint_from_raw = wb.get("tint_from_raw")
        return f

    # --- FAST PASS: fill the grid before the slow decode -----------------------------
    # A full decode is ~156 ms/photo, so on a 7,600-photo shoot the photographer stared at
    # an empty grid for ~10 minutes. Every Smart Preview DNG also carries a small embedded
    # JPEG, and exiftool rips those in BULK at ~20 ms/photo (measured) — so the whole grid
    # appears in ~2 min. These are 256px: good enough to SEE, never good enough to judge,
    # so the full decode still runs behind them and replaces each preview_path before any
    # culling reads it.
    quick_by_idx: dict = {}
    if source == "Smart Preview":
        try:
            from .smart_preview_source import THUMB_BATCH, extract_thumbs_batch
            thumb_dir = cache / "_thumbs"
            # CHUNKED on purpose: ripping all 7,629 thumbs before saving once left the
            # photographer staring at an empty 0% screen for ~2.5 min, which is worse than
            # the slow decode it replaced. Saving after every chunk puts the first photos
            # on screen within a couple of seconds and keeps the bar moving.
            # exiftool is single-threaded per process, so the chunks run in PARALLEL —
            # sequential chunks made this ~87 ms/photo (7+ min on a big shoot) when one
            # batch alone measures ~20 ms. Each chunk still lands incrementally, so the
            # grid keeps filling as they complete.
            starts = list(range(0, total, THUMB_BATCH))
            tdone = 0
            with ThreadPoolExecutor(max_workers=WORKERS) as tex:
                futs = {tex.submit(extract_thumbs_batch,
                                   [it[src_key] for it in items[s:s + THUMB_BATCH]],
                                   thumb_dir): s for s in starts}
                for fut in as_completed(futs):
                    s = futs[fut]
                    chunk = items[s:s + THUMB_BATCH]
                    try:
                        thumbs = fut.result()
                    except Exception:
                        thumbs = {}
                    for off, it in enumerate(chunk):
                        tp = thumbs.get(Path(it[src_key]).stem)
                        if not tp:
                            continue
                        qf = Frame(raw_path=it["raw_path"], basename=it["base"],
                                   orientation=1)
                        qf.preview_path = str(tp)
                        qf.capture_time = it.get("capture")
                        qf.capture_epoch = exif._parse_epoch(it.get("capture"))
                        quick_by_idx[s + off] = qf
                    tdone += len(chunk)
                    if quick_by_idx:
                        job.frames = [quick_by_idx[k] for k in sorted(quick_by_idx)]
                        job.save()   # the grid renders these while the real decode runs
                    if progress_cb:
                        progress_cb("ingest", min(tdone, total), total,
                                    "Preparing thumbnails")
            log.info("Job %s: %d fast thumbnails ready (full decode continues)",
                     job.id, len(quick_by_idx))
        except Exception as e:            # a thumbnail shortcut must never fail an import
            log.debug("fast thumbnail pass skipped: %s", e)

    results: List[Optional[Frame]] = [None] * total
    done = 0
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(work, it): i for i, it in enumerate(items)}
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                log.error("smart preview %d failed: %s", i, e)
                results[i] = None
            with lock:
                done += 1
                # Show the full decode where it exists, the fast thumbnail everywhere else,
                # in capture order — so the grid fills once and never empties out again.
                job.frames = [f for f in (results[k] or quick_by_idx.get(k)
                                          for k in range(total)) if f]
                if progress_cb:
                    progress_cb("ingest", done, total, "Decoding Smart Previews")

    job.frames = [r for r in results if r and r.preview_path]
    if not job.frames:
        job.errors.append("Smart Previews could not be decoded (sips/ImageIO failed).")
        job.state = JobState.ERROR.value
        job.save()
        return job

    if progress_cb:
        progress_cb("cluster", 0, total, "Clustering lighting sessions")
    cluster_cb = (lambda done, n: progress_cb("cluster", done, n, "Clustering lighting sessions")) if progress_cb else None
    n_clusters = cluster_frames(job.frames, SETTINGS.cluster, progress_cb=cluster_cb)
    job.clusters = {"count": n_clusters, "smart_preview": True}
    job.state = JobState.INGESTED.value
    job.save()
    _preview_cache_prune()        # keep the shared cache under its cap
    log.info("Job %s ingested from Smart Previews: %d frames", job.id, len(job.frames))
    return job


def create_job(name: str, source_folder: str, delivery_cap: Optional[int] = None,
               catalog_path: Optional[str] = None,
               filters: Optional[dict] = None, kind: str = "cull",
               run_id: Optional[str] = None, run_label: Optional[str] = None,
               extra_folders: Optional[List[str]] = None,
               color_labels: Optional[dict] = None) -> Job:
    # A shoot split across card folders (100EOSR6, 101EOSR6, …) is ONE session: culling
    # them together ranks the whole shoot, not each card against itself. The primary stays
    # source_folder (name/History/back-compat); the rest ride along and are unioned at
    # ingest. De-duplicated, and the primary is never repeated.
    primary = str(Path(source_folder).resolve())
    extras = []
    for f in (extra_folders or []):
        r = str(Path(f).resolve())
        if r != primary and r not in extras:
            extras.append(r)
    job = Job(name=name, source_folder=primary, extra_folders=extras,
              delivery_cap=delivery_cap, catalog_path=catalog_path or None,
              color_labels=color_labels or None,
              filters=filters or None,
              kind=kind if kind in ("cull", "edit") else "cull",
              # All the folders of ONE click share these, so History shows one row for the
              # run instead of one per subfolder.
              run_id=run_id or None, run_label=run_label or None)
    job.save()
    log.info("Created job %s (%s) -> %s", job.id, job.name, job.source_folder)
    return job


def ingest_job(job: Job, extract_previews: bool = True, progress_cb=None) -> Job:
    """Populate frames (EXIF + previews) and cluster into lighting sessions.

    progress_cb(stage, done, total, message) is called periodically so the UI
    can render a live progress bar during long imports.
    """
    job.state = JobState.INGESTING.value
    job.save()

    # Union every folder this job covers (primary + extras), so a shoot spread across card
    # folders is ingested as one session. De-duplicated by path; a single folder is
    # byte-identical to the old behaviour.
    all_folders = [job.source_folder, *(job.extra_folders or [])]
    folder = Path(job.source_folder)
    raws = []
    _seen = set()
    for _f in all_folders:
        for _p in discover_raws(Path(_f)):
            # Dedup on FILESYSTEM IDENTITY, not on the path string. Two folders in
            # `all_folders` can reach one file by different spellings — a symlinked card
            # folder, or `IMG_1.CR3` and `img_1.cr3` on a case-insensitive volume, which
            # macOS's realpath does NOT fold. A string key let those through as two
            # frames of the same photograph, and the cull then judged one photo twice.
            _k = _identity_key(_p)
            if _k not in _seen:
                _seen.add(_k)
                raws.append(_p)

    # Catalog Filters (star rating / colour label / flag / camera / file type):
    # keep only the photos the photographer narrowed to in the Filters panel.
    if raws and job.filters and job.catalog_path:
        from ..catalog import filtered_basenames
        keep = set()
        for _f in all_folders:
            k = filtered_basenames(Path(job.catalog_path), _f, job.filters)
            if k is not None:
                keep |= set(k)
        keep = keep or None
        if keep is not None:
            before = len(raws)
            raws = [p for p in raws if p.stem in keep]
            log.info("Job %s filters kept %d/%d photos", job.id, len(raws), before)
            if not raws:
                job.errors.append("No photos match the selected filters.")
                job.state = JobState.ERROR.value
                job.save()
                return job

    if not raws:
        # Originals offline but the catalog has Smart Previews? Edit off those.
        if job.catalog_path:
            return _ingest_smart_previews(job, progress_cb)
        job.errors.append(
            f"No RAW files found in {folder}. Supported: "
            f"{', '.join(sorted(exif.RAW_EXTS))}"
        )
        job.state = JobState.ERROR.value
        job.save()
        return job

    total = len(raws)
    if progress_cb:
        progress_cb("ingest", 0, total, f"Found {total} files")

    # Split into chunks and process them across a pool of exiftool processes.
    # Aim for ~12 chunks so the progress bar updates several times on small
    # folders, while capping chunk size at CHUNK to bound exiftool startup cost
    # on large (thousands-of-frame) shoots.
    import math
    chunk_size = max(4, min(CHUNK, math.ceil(total / 12))) if total else CHUNK
    chunks = [raws[i:i + chunk_size] for i in range(0, len(raws), chunk_size)]
    results: List[Optional[list]] = [None] * len(chunks)
    done = 0
    lock = threading.Lock()
    log.info("Ingesting %d frames in %d chunks across %d workers", total, len(chunks), WORKERS)

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(_process_chunk, ch, job.cache_dir, extract_previews): idx
                for idx, ch in enumerate(chunks)}
        for fut in as_completed(futs):
            idx = futs[fut]
            try:
                results[idx] = fut.result()
            except Exception as e:
                log.error("chunk %d failed: %s", idx, e)
                results[idx] = [exif.build_frame(rp, {}) for rp in chunks[idx]]
            with lock:
                done += len(chunks[idx])
                # Stream: rebuild job.frames from completed chunks IN ORDER so the
                # grid fills live while final order stays correct.
                job.frames = [f for part in results if part for f in part]
                if progress_cb:
                    progress_cb("ingest", done, total, "Reading metadata & previews")

    frames = [f for part in results if part for f in part]
    job.frames = frames

    # INGEST MUST NOT LOSE A FILE, AND MUST SAY SO IF IT EVER DOES.
    #
    # Every enumerated raw is expected to come back as a frame: the chunk executor already
    # substitutes `exif.build_frame(rp, {})` for every path in a chunk that failed, so an
    # EXIF or preview failure still yields a record. That guarantee is load-bearing for the
    # cull's partition check — the manifest is built from these frames — but it is a
    # guarantee made by code three call-frames away, and nothing checked it.
    #
    # The `continue`s in the preview-cache and fast-thumbnail scans are deliberately left
    # alone (they skip CACHE entries, not frames). This assertion is what makes that safe:
    # if any of them ever starts skipping a frame instead, the run fails loudly here rather
    # than quietly delivering a shorter shoot.
    if len(job.frames) != len(raws):
        got = {f.raw_path for f in job.frames}
        lost = [str(p) for p in raws if str(p) not in got]
        raise RuntimeError(
            f"ingest lost {len(raws) - len(job.frames)} of {len(raws)} enumerated files "
            f"(frames={len(job.frames)}). First missing: {lost[:5]}"
        )

    if progress_cb:
        progress_cb("cluster", 0, total, "Clustering lighting sessions")
    cluster_cb = (lambda done, n: progress_cb("cluster", done, n, "Clustering lighting sessions")) if progress_cb else None
    n_clusters = cluster_frames(job.frames, SETTINGS.cluster, progress_cb=cluster_cb)
    job.clusters = {"count": n_clusters}
    job.state = JobState.INGESTED.value
    job.save()
    log.info("Job %s ingested: %d frames, %d lighting clusters",
             job.id, len(frames), n_clusters)
    return job
