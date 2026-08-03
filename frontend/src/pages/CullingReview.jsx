import React, { useEffect, useMemo, useRef, useState, useCallback } from "react";
import k from "../theme/kit.module.css";
import s from "./CullingReview.module.css";
import { api, dialogs } from "../api.js";
import { IconArrowLeft, IconSliders } from "../icons.jsx";
import CullSettings, { loadCullSettings } from "../CullSettings.jsx";
import { bucketVars } from "../lib/bucketColors.js";
import { useTasks } from "../TaskManager.jsx";

const BUCKET_OF = { Keep: "Selected", Extra: "Extra", Reject: "Rejected" };

// A frame's IDENTITY. Never `basename`: a camera's counter wraps, so one catalog here has
// 3,029 duplicate basenames and a single job had 1,122 — selecting one photo and marking a
// different one. `uid` is derived from the full path server-side; the fallback is only for
// jobs saved before it existed. basename stays as the DISPLAY name.
const fid = (f) => (f && (f.uid || f.basename));
const FILTERS = ["All", "Unreviewed", "Selected", "Extra", "Rejected"];

// Grid sort orders. `capture` is the natural chronological review order; the rest let the
// photographer regroup the SAME view without re-culling. Every comparator falls through to
// the basename so the order is deterministic (no tile ever jitters between renders).
const _name = (a, b) => String(a.basename || "").localeCompare(String(b.basename || ""),
  undefined, { numeric: true, sensitivity: "base" });
const _num = (x, d) => (typeof x === "number" ? x : d);
const _bucketRank = (f) => ({ Selected: 0, Extra: 1, Rejected: 2 }[f.bucket] ?? 3);
const SORTS = {
  cull:    { label: "Cull order",    fn: null },   // backend's ranked order, as delivered
  capture: { label: "Capture time",  fn: (a, b) => _num(a.capture_epoch, Infinity) - _num(b.capture_epoch, Infinity) || _name(a, b) },
  score:   { label: "Quality score", fn: (a, b) => _num(b.quality_score, -1) - _num(a.quality_score, -1) || _name(a, b) },
  name:    { label: "File name",     fn: _name },
  verdict: { label: "Verdict",       fn: (a, b) => _bucketRank(a) - _bucketRank(b) || _num(b.quality_score, -1) - _num(a.quality_score, -1) || _name(a, b) },
};
const SORT_KEYS = Object.keys(SORTS);

function fmtDur(ms) {
  if (ms == null || !isFinite(ms)) return "";
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60), r = s % 60;
  if (m < 60) return `${m}m ${String(r).padStart(2, "0")}s`;
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
}

export default function CullingReview({ jobId, jobName, onBack }) {
  const [frames, setFrames] = useState([]);
  const [filter, setFilter] = useState("All");
  const [sort, setSort] = useState("capture");   // chronological review order by default
  const [viewId, setViewId] = useState(null);    // open photo in the loupe overlay (null = grid)
  const [cur, setCur] = useState(null);        // uid of the current frame (keyboard cursor)
  // Grid is the ONLY review mode — Loupe and Compare were removed at the photographer's
  // request. The whole-shoot grid, with mark-from-tile and keyboard verdicts, is the
  // workflow now.
  const [zoom, setZoom] = useState(3);         // grid density (columns tier)
  const [progress, setProgress] = useState(null);
  const [bulkMsg, setBulkMsg] = useState(null);
  const [jobError, setJobError] = useState(null);
  // Detection settings the photographer picks before culling (persisted).
  const [cullOpts, setCullOpts] = useState(loadCullSettings);
  const [showCullSettings, setShowCullSettings] = useState(false);
  const [running, setRunning] = useState(false);
  const [timing, setTiming] = useState(null);      // {elapsed, eta}
  const [lastRun, setLastRun] = useState(null);     // {label, seconds}
  // Catalog + the report from writing the cull into it, so the finish banner can say
  // whether Lightroom actually has the verdicts (a locked catalog is a normal outcome).
  const [catalogPath, setCatalogPath] = useState(null);
  const [cullWrite, setCullWrite] = useState(null);
  const [showDone, setShowDone] = useState(false);  // the "culling finished" banner
  // The task modal is centered on screen during culling. Minimize collapses it to a
  // compact top-bar chip so the photographer can watch the grid fill while it runs.
  const [minimized, setMinimized] = useState(false);
  const [deliveryCap, setDeliveryCap] = useState(null);  // exact-number cap, null = off
  // The photographer's bucket colours. The deck bars, grid badges and frame borders all
  // read --selected/--extra/--rejected, so setting those on the wrapper re-tints everything.
  const [colorLabels, setColorLabels] = useState(null);
  const framesRef = useRef([]);
  const wasRunning = useRef(false);
  // Signature of the cull result we last loaded frames for. A re-cull changes cull_counts, so
  // when the backend reports a different one, the grid is stale and we refetch — this catches
  // a cull that finished without THIS view witnessing it run (API-triggered, another window,
  // a missed poll). Manual K/M/X edits do NOT change cull_counts, so they're never clobbered.
  const lastCullSig = useRef(null);
  const askedSettings = useRef(false);   // only prompt for cull settings once
  const capTouched = useRef(false);      // photographer has set/cleared the cap themselves
  const phaseRef = useRef({ stage: null, t0: 0, done0: 0 });
  const { setForeground } = useTasks();

  useEffect(() => { framesRef.current = frames; }, [frames]);

  // poll job for progress + stream frames as they ingest / get culled
  useEffect(() => {
    let alive = true, timer;
    const tick = async () => {
      try {
        const info = await api.getJob(jobId);
        if (!alive) return;
        setProgress(info.progress || null);
        setRunning(!!info.running);
        setCatalogPath(info.catalog_path || null);
        setCullWrite((info.clusters || {}).cull_write || null);
        setColorLabels(info.color_labels || null);
        // The exact-number cap defaults OFF and is NOT resurrected from the job's stored
        // value: a cap belongs to one delivery, not the photographer's taste, and a stale
        // job cap (e.g. a leftover 500) silently overrode the per-burst Keep count and
        // pushed every 2nd-best keeper into Extra. The photographer turns it on per run in
        // the settings panel; once they touch the control, their choice stands.
        // Surface a failed import instead of silently showing "0 photos".
        setJobError(info.state === "error"
          ? (info.errors?.[0] || info.progress?.message || "Import failed.")
          : null);

        // --- elapsed / ETA timing per phase ---
        const pr = info.progress || {};
        if (pr.stage === "ingest" || pr.stage === "cull") {
          const ph = phaseRef.current;
          if (ph.stage !== pr.stage) phaseRef.current = { stage: pr.stage, t0: Date.now(), done0: pr.done || 0 };
          const p = phaseRef.current;
          const elapsed = Date.now() - p.t0;
          const dprog = (pr.done || 0) - p.done0;
          let eta = null;
          if (dprog > 0 && pr.total) eta = ((pr.total - pr.done) / dprog) * elapsed;
          setTiming({ elapsed, eta });
        } else if (pr.stage === "done") {
          const ph = phaseRef.current;
          if (ph.stage === "cull" && ph.t0) {
            setLastRun({ label: "Culled", seconds: Math.round((Date.now() - ph.t0) / 1000) });
            // phaseRef is reset to "done" just below, so this fires ONCE per cull.
            // Un-minimize so the completion modal (with Open in Lightroom) pops up even
            // if they minimized the progress and walked away.
            setShowDone(true);
            setMinimized(false);
          } else if (ph.stage === "ingest" && ph.t0) {
            setLastRun({ label: "Imported", seconds: Math.round((Date.now() - ph.t0) / 1000) });
          }
          phaseRef.current = { stage: "done", t0: 0, done0: 0 };
          setTiming(null);
        }
        // Refetch only when there are MORE frames than we hold (ingest still adding), never
        // on any inequality: getFrames used to cap at 5000 while a 7,629-frame job reported
        // 7629, so this was permanently true and refetched + re-rendered every poll tick —
        // the grid thrashed so hard that clicking a filter tab appeared to do nothing.
        const changed = (info.frame_count || 0) > framesRef.current.length;
        const finishedCull = wasRunning.current && !info.running;
        // A cull result the grid hasn't loaded yet: the backend's cull_counts differ from what
        // we last refetched for. Fires when a cull finished without this view witnessing it run
        // (so `finishedCull` stayed false) — the exact case that left a stale grid after a
        // re-cull. cull_counts changes ONLY on a cull, never on a manual edit, so this is safe.
        const cc = (info.clusters || {}).cull_counts;
        const ccSig = cc ? `${cc.Selected}/${cc.Extra}/${cc.Rejected}` : null;
        const cullResultChanged = !!ccSig && ccSig !== lastCullSig.current && !info.running;
        if (changed || finishedCull || cullResultChanged) {
          const fr = await api.getFrames(jobId);
          if (alive) {
            setFrames(fr.frames);
            setCur((c) => c || fid(fr.frames[0]));
            if (ccSig) lastCullSig.current = ccSig;
          }
        }
        wasRunning.current = !!info.running;

        // Previews are ready and nothing has been culled yet -> ask for the culling
        // settings BEFORE the cull runs, so the photographer decides how strict it is.
        // Fires once per session; closing the panel leaves them free to review by hand.
        if (!askedSettings.current && !info.running
            && info.state === "ingested" && (info.frame_count || 0) > 0) {
          askedSettings.current = true;
          if (alive) setShowCullSettings(true);
        }

        const stage = info.progress && info.progress.stage;
        const idle = (stage === "done" || stage === "error" || !stage) && !info.running;
        timer = setTimeout(tick, idle ? 3000 : 1100);
      } catch { timer = setTimeout(tick, 2000); }
    };
    tick();
    return () => { alive = false; clearTimeout(timer); };
  }, [jobId]);

  const counts = useMemo(() => {
    const c = { Selected: 0, Extra: 0, Rejected: 0, Unreviewed: 0 };
    for (const f of frames) c[f.bucket && c[f.bucket] !== undefined ? f.bucket : "Unreviewed"]++;
    return c;
  }, [frames]);

  const view = useMemo(() => {
    const filtered = filter === "All" ? frames
      : filter === "Unreviewed" ? frames.filter((f) => !f.bucket)
      : frames.filter((f) => f.bucket === filter);
    const fn = SORTS[sort]?.fn;
    // Sort a COPY (never mutate `frames`); "Cull order" keeps the backend ranking untouched.
    return fn ? [...filtered].sort(fn) : filtered;
  }, [frames, filter, sort]);

  // When the filter changes the current photo often is not in the new view. findIndex
  // returns -1 and Math.max(0, -1) silently pinned it to 0, while `curFrame` could still
  // fall back to a frame OUTSIDE the active filter — so Loupe showed a photo the tab you
  // just clicked does not contain. Snap the cursor into the view instead.
  const foundIndex = view.findIndex((f) => fid(f) === cur);
  const curIndex = foundIndex >= 0 ? foundIndex : 0;
  const curFrame = view[curIndex] || null;

  useEffect(() => {
    if (view.length && foundIndex < 0) setCur(fid(view[0]));
  }, [view, foundIndex]);

  const go = useCallback((delta) => {
    if (!view.length) return;
    const i = Math.min(view.length - 1, Math.max(0, curIndex + delta));
    setCur(fid(view[i]));
  }, [view, curIndex]);

  const mark = useCallback(async (bucket) => {
    if (!curFrame) return;
    const bn = fid(curFrame);
    setFrames((fs) => fs.map((f) => (fid(f) === bn ? { ...f, bucket } : f)));
    // advance: if filtering Unreviewed, the item leaves the view so same index shows next
    if (filter === "Unreviewed") {
      const nextList = view.filter((f) => fid(f) !== bn);
      setCur(nextList.length ? fid(nextList[Math.min(curIndex, nextList.length - 1)]) : bn);
    } else {
      go(1);
    }
    try { await api.setBucket(jobId, bn, bucket); } catch { /* keep optimistic */ }
  }, [curFrame, filter, view, curIndex, go, jobId]);

  // Mark ANY frame (grid tiles / compare panes), without moving the cursor.
  const markFrame = useCallback(async (basename, bucket) => {
    setFrames((fs) => fs.map((f) => (fid(f) === basename ? { ...f, bucket } : f)));
    try { await api.setBucket(jobId, basename, bucket); } catch { /* keep optimistic */ }
  }, [jobId]);

  // Mark EVERY photo in the current view at once. Marking 5,000 photos one key at a time
  // is not a workflow — Cmd/Ctrl+A keeps them all, and with a filter active it applies to
  // exactly what is on screen (e.g. filter Rejected, then keep them all back).
  const markAllInView = useCallback(async (bucket) => {
    const names = view.map((f) => fid(f));
    if (!names.length) return;
    setFrames((fs) => fs.map((f) => (names.includes(fid(f)) ? { ...f, bucket } : f)));
    setBulkMsg(`${bucket === "Selected" ? "Kept" : bucket} ${names.length.toLocaleString()} photos`);
    // Sequential on purpose: 5,000 parallel POSTs would swamp the local backend.
    for (const bn of names) {
      try { await api.setBucket(jobId, bn, bucket); } catch { /* keep optimistic */ }
    }
  }, [view, jobId]);

  // The photo currently open in the loupe overlay, and stepping through the SAME view.
  const viewIdx = useMemo(() => view.findIndex((f) => fid(f) === viewId), [view, viewId]);
  const viewFrame = viewIdx >= 0 ? view[viewIdx] : null;
  const viewGo = useCallback((d) => {
    setViewId((curId) => {
      const i = view.findIndex((f) => fid(f) === curId);
      if (i < 0) return curId;
      const j = Math.min(view.length - 1, Math.max(0, i + d));
      return fid(view[j]);
    });
  }, [view]);

  // keyboard shortcuts
  useEffect(() => {
    const onKey = (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      // Loupe open: arrows step, Esc closes, K/M/X verdict the OPEN photo.
      if (viewId) {
        if (e.key === "Escape") { setViewId(null); return; }
        if (e.key === "ArrowRight") { e.preventDefault(); viewGo(1); return; }
        if (e.key === "ArrowLeft") { e.preventDefault(); viewGo(-1); return; }
        const vk = e.key.toLowerCase();
        if (vk === "k") { markFrame(viewId, "Selected"); return; }
        if (vk === "m") { markFrame(viewId, "Extra"); return; }
        if (vk === "x") { markFrame(viewId, "Rejected"); return; }
        return;
      }
      const key = e.key.toLowerCase();
      // Select-all: Cmd+A (mac) / Ctrl+A. Shift adds them as Extra, Alt rejects.
      if (key === "a" && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        markAllInView(e.shiftKey ? "Extra" : e.altKey ? "Rejected" : "Selected");
        return;
      }
      if (key === "k") mark("Selected");
      else if (key === "m") mark("Extra");
      else if (key === "x") mark("Rejected");
      else if (e.key === "ArrowRight") go(1);
      else if (e.key === "ArrowLeft") go(-1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mark, go, markAllInView, viewId, viewGo, markFrame]);

  // cap: a number = exactly that many Selected; null/0 = no cap. 0 is sent explicitly
  // because the backend treats null as "fall back to the job's stored cap", which is
  // what let a stale cap keep applying after the photographer had cleared it.
  async function startAuto(opts = cullOpts, cap = deliveryCap) {
    setLastRun(null);
    setShowDone(false);
    setMinimized(false);   // a fresh run opens the centered modal
    // optimistic reset so the user sees a fresh cull begin (not stale verdicts)
    setFrames((fs) => fs.map((f) => ({ ...f, bucket: null })));
    phaseRef.current = { stage: "cull", t0: Date.now(), done0: 0 };
    try { await api.startCulling(jobId, cap ?? 0, opts); setRunning(true); wasRunning.current = true; } catch {}
  }

  // Cancel an in-flight run. The backend stops it at the next progress checkpoint and drops the
  // job back to a resting state (imported thumbnails kept), so it can simply be re-run. We
  // optimistically leave the modal; the poll then confirms the job is no longer running.
  const [cancelling, setCancelling] = useState(false);
  async function cancelRun() {
    if (cancelling) return;
    setCancelling(true);
    try { await api.cancelJob(jobId); } catch {}
    setRunning(false);
    wasRunning.current = false;
    setMinimized(false);
    setShowDone(false);
  }
  // Export (XMP sidecars) is gone from this screen: the cull is now written straight into
  // the catalog, and Lightroom ignores sidecars for photos it already has — so the button
  // promised something it could not deliver here.
  async function openLightroom() {
    if (!catalogPath) return;
    const r = await dialogs.openLightroom(catalogPath);
    if (r && r.ok === false) alert(r.error || "Could not open Lightroom.");
  }

  // Retry saving the cull verdicts into the catalog (or sidecars) WITHOUT re-culling — used
  // after the photographer closes Lightroom, which had blocked the automatic write.
  const [writingCat, setWritingCat] = useState(false);
  async function retryWriteCatalog() {
    if (writingCat) return;
    setWritingCat(true);
    try {
      const r = await api.writeCatalog(jobId);
      setCullWrite(r);
      if (r && r.ok === false && r.lightroom_open) {
        alert("Lightroom still has the catalog open. Fully quit Lightroom (⌘Q), then try again.");
      }
    } catch (e) {
      alert("Could not write to the catalog: " + (e?.message || e));
    } finally {
      setWritingCat(false);
    }
  }

  const ingesting = progress && progress.stage === "ingest";
  const culling = progress && progress.stage === "cull";
  const inProgress = ingesting || culling || running;

  // Once the run has actually stopped, re-enable the Cancel control for any future run.
  useEffect(() => { if (!inProgress && cancelling) setCancelling(false); }, [inProgress, cancelling]);

  // This screen owns the run's on-screen indicator while it's mounted — the centered modal
  // when open, the top-bar chip when minimized. Either way, suppress the global corner dock
  // for the same job so the one cull isn't reported twice at once. Leaving the screen
  // unmounts this effect, releasing the job so the dock takes over as the background badge.
  useEffect(() => {
    setForeground(jobId, inProgress);
    return () => setForeground(jobId, false);
  }, [inProgress, jobId, setForeground]);
  const pct = progress && progress.total ? Math.round((progress.done / progress.total) * 100) : 0;

  const reviewed = counts.Selected + counts.Extra + counts.Rejected;
  const donePct = frames.length ? Math.round((reviewed / frames.length) * 100) : 0;
  const R = 26, C = 2 * Math.PI * R;
  // The run modal: no known total yet => indeterminate (spinner), else a real percentage.
  // Pipeline stepper — Prepare (thumbnails) -> Analyze (cull) -> Deliver (write to catalog).
  const indeterminate = inProgress && !(progress && progress.total);
  const stageIdx = ingesting ? 0 : 1;

  return (
    <div className={s.wrap} style={bucketVars(colorLabels)}>
      {/* Slim top bar — the photo is the point, so chrome stays out of the way. */}
      <div className={s.bar}>
        <button className={s.back} onClick={onBack}><IconArrowLeft width={16} height={16} /> Home</button>
        <span className={s.name}>{jobName}</span>
        <span className={s.count}>{frames.length} photos</span>
        {/* tile size */}
        {(
          <div className={s.zoom}>
            <button onClick={() => setZoom((z) => Math.max(1, z - 1))} disabled={zoom <= 1}>−</button>
            <span>{["XL", "L", "M", "S", "XS"][zoom - 1]}</span>
            <button onClick={() => setZoom((z) => Math.min(5, z + 1))} disabled={zoom >= 5}>+</button>
          </div>
        )}
        {/* Sort the grid — capture time, quality, name, verdict, or the cull ranking. */}
        <label className={s.sort}>
          <span className={s.sortLabel}>Sort</span>
          <select value={sort} onChange={(e) => setSort(e.target.value)} aria-label="Sort photos by">
            {SORT_KEYS.map((k) => <option key={k} value={k}>{SORTS[k].label}</option>)}
          </select>
        </label>
        <div className={s.spacer} />
        {/* When minimized, the progress collapses to this compact chip — click to reopen
            the centered task modal. When NOT minimized, the modal itself shows it. */}
        {inProgress && minimized ? (
          <button className={s.prog} onClick={() => setMinimized(false)} title="Show task">
            <span className={s.spinner} />
            <div className={s.progInner}>
              <div className={s.progTop}>
                <span className={s.progLabel}>
                  {progress?.message || (ingesting ? "Preparing thumbnails" : "Culling")}
                </span>
                <span className={s.progPct}>{pct}%</span>
              </div>
              <div className={s.progBar}><div className={s.progFill} style={{ width: `${pct}%` }} /></div>
              <div className={s.progMeta}>
                {progress?.total ? `${progress.done}/${progress.total}` : "starting…"}
                {timing?.eta != null && pct < 100 ? ` · ${fmtDur(timing.eta)} left` : ""}
              </div>
            </div>
          </button>
        ) : bulkMsg ? (
          <div className={s.doneChip}>✓ {bulkMsg}</div>
        ) : lastRun ? (
          <div className={s.doneChip}>✓ {lastRun.label} {frames.length} in {fmtDur(lastRun.seconds * 1000)}</div>
        ) : null}
        <button className={s.cogBtn} onClick={() => setShowCullSettings(true)}
          title="Culling settings — duplicates, blur, closed eyes, faces">⚙</button>
        {/* Culling always goes THROUGH the settings, so the run is never a surprise. */}
        <button className={`${k.btn} ${k.btnGold} ${s.btnBar}`}
          onClick={() => setShowCullSettings(true)} disabled={running || !frames.length}>
          <IconSliders width={15} height={15} /> {running ? "Culling…" : "Start Culling"}
        </button>
        {/* Only live once the cull is done and written — opening Lightroom mid-cull would
            show a catalog that has no verdicts yet. */}
        <button className={`${k.btn} ${k.btnGhost}`} onClick={openLightroom}
          disabled={!catalogPath || inProgress || reviewed === 0}
          title={!catalogPath ? "This job did not come from a catalog"
            : inProgress ? "Available when culling finishes"
            : reviewed === 0 ? "Run a cull first"
            : catalogPath}>
          Open Lightroom
        </button>
      </div>

      {/* Centered task modal — the run takes over the screen so its progress and, on
          completion, the "Open in Lightroom" step are unmissable. Minimize collapses it to
          the top-bar chip so the grid is visible while it keeps running. */}
      {!minimized && (inProgress || showDone) && (
        <div className={s.taskOverlay}>
          <div className={s.taskModal}>
            {inProgress ? (
              <>
                <div className={s.taskSteps}>
                  {["Prepare", "Analyze", "Deliver"].map((label, i) => (
                    <div key={label} className={
                      `${s.taskStep} ${i < stageIdx ? s.taskStepDone : ""} ${i === stageIdx ? s.taskStepOn : ""}`}>
                      <span className={s.taskStepDot} />{label}
                    </div>
                  ))}
                </div>
                <div className={`${s.taskRing} ${indeterminate ? s.taskRingSpin : ""}`}>
                  <svg viewBox="0 0 64 64" className={s.taskRingSvg}>
                    <defs>
                      <linearGradient id="taskGrad" x1="0" y1="0" x2="1" y2="1">
                        <stop offset="0%" stopColor="var(--accent)" />
                        <stop offset="100%" stopColor="color-mix(in oklab, var(--accent) 55%, #fff)" />
                      </linearGradient>
                    </defs>
                    <circle className={s.taskRingBg} cx="32" cy="32" r={R} />
                    <circle className={s.taskRingFg} cx="32" cy="32" r={R}
                      strokeDasharray={indeterminate ? `${C * 0.28} ${C}` : C}
                      strokeDashoffset={indeterminate ? 0 : C * (1 - pct / 100)} />
                  </svg>
                  <span className={s.taskRingPct}>
                    {indeterminate ? <span className={s.taskRingDot} /> : `${pct}%`}
                  </span>
                </div>
                <div className={s.taskTitle}>
                  {progress?.message || (ingesting ? "Preparing thumbnails" : "Analyzing quality, faces & bursts")}
                </div>
                <div className={s.taskBar}>
                  <div className={`${s.taskBarFill} ${indeterminate ? s.taskBarIndet : ""}`}
                    style={indeterminate ? undefined : { width: `${pct}%` }} />
                </div>
                <div className={s.taskMeta}>
                  {progress?.total ? `${progress.done.toLocaleString()} / ${progress.total.toLocaleString()}` : "starting…"}
                  {timing?.eta != null && pct < 100 ? ` · ${fmtDur(timing.eta)} left` : ""}
                </div>
                <div className={s.taskActions}>
                  <button className={`${k.btn} ${k.btnGhost}`} onClick={() => setMinimized(true)}>
                    Minimize
                  </button>
                  <button className={`${k.btn} ${k.btnGhost}`} onClick={cancelRun}
                    disabled={cancelling} style={{ color: "#e5695b" }}
                    title="Stop this run — imported thumbnails are kept so you can re-run">
                    {cancelling ? "Cancelling…" : "Cancel"}
                  </button>
                </div>
                <div className={s.taskHint}>Minimize to watch the grid fill while it runs.</div>
              </>
            ) : (
              <>
                <div className={s.taskIconDone}>✓</div>
                <div className={s.taskTitle}>Culling done</div>
                <div className={s.taskMeta}>
                  {counts.Selected} selected · {counts.Extra} extra · {counts.Rejected} rejected
                  {lastRun ? ` · ${fmtDur(lastRun.seconds * 1000)}` : ""}
                </div>
                <div className={cullWrite && !cullWrite.ok ? s.taskWarn : s.taskCatalog}>
                  {cullWrite && (cullWrite.ok
                    ? `Written to your catalog — ${cullWrite.updated} photos`
                    : `NOT written to your catalog: ${cullWrite.error || "unknown error"}`)}
                </div>
                <div className={s.taskActions}>
                  {/* Write was blocked (Lightroom had the catalog open) -> retry after they
                      close it, WITHOUT re-culling all the photos. */}
                  {cullWrite && !cullWrite.ok && (
                    <button className={`${k.btn} ${k.btnGold}`} onClick={retryWriteCatalog}
                      disabled={writingCat}>
                      {writingCat ? "Saving…" : "Save to catalog (close Lightroom first)"}
                    </button>
                  )}
                  {catalogPath && (
                    <button className={`${k.btn} ${k.btnGhost}`} onClick={openLightroom}>
                      Open in Lightroom
                    </button>
                  )}
                  <button className={`${k.btn} ${k.btnGhost}`}
                    onClick={() => { setShowDone(false); setShowCullSettings(true); }}>
                    Re-cull
                  </button>
                  <button className={`${k.btn} ${k.btnGhost}`} onClick={() => setShowDone(false)}>
                    Review photos
                  </button>
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {/* Minimized-done indicator: a compact bar with the same next-steps. */}
      {showDone && !inProgress && minimized && (
        <div className={s.doneBar}>
          <span className={s.doneIcon}>✓</span>
          <div className={s.doneText}>
            <strong>Culling done</strong>
            <span className={s.doneSub}>
              {counts.Selected} selected · {counts.Extra} extra · {counts.Rejected} rejected
              {lastRun ? ` · ${fmtDur(lastRun.seconds * 1000)}` : ""}
              {/* Be honest about the catalog: silence here would read as success. */}
              {cullWrite && (cullWrite.ok
                ? ` — written to your catalog (${cullWrite.updated} photos)`
                : ` — NOT written to your catalog: ${cullWrite.error || "unknown error"}`)}
            </span>
          </div>
          <div className={s.doneActions}>
            {catalogPath && (
              <button className={`${k.btn} ${k.btnGold}`} onClick={openLightroom}>
                Open in Lightroom
              </button>
            )}
            <button className={`${k.btn} ${k.btnGhost}`}
              onClick={() => { setShowDone(false); setShowCullSettings(true); }}>
              Re-cull
            </button>
            <button className={s.doneClose} onClick={() => setShowDone(false)} title="Dismiss">×</button>
          </div>
        </div>
      )}

      <div className={s.body}>
        {/* ── left deck: progress ring + verdict filters, stacked vertically ── */}
        <aside className={s.deck}>
          <div className={s.ring}>
            <svg viewBox="0 0 64 64" className={s.ringSvg}>
              <circle cx="32" cy="32" r={R} className={s.ringBg} />
              <circle cx="32" cy="32" r={R} className={s.ringFg}
                strokeDasharray={C} strokeDashoffset={C - (C * donePct) / 100} />
            </svg>
            <div className={s.ringText}>
              <b>{donePct}%</b>
              <span>reviewed</span>
            </div>
          </div>

          {/* the cull at a glance — one stacked bar of Selected · Extra · Rejected */}
          <div className={s.dist} title={`Selected ${counts.Selected} · Extra ${counts.Extra} · Rejected ${counts.Rejected}`}>
            <span className={s.dSelSeg} style={{ flexGrow: counts.Selected || 0 }} />
            <span className={s.dExtSeg} style={{ flexGrow: counts.Extra || 0 }} />
            <span className={s.dRejSeg} style={{ flexGrow: counts.Rejected || 0 }} />
          </div>

          <div className={s.deckList}>
            {FILTERS.map((f) => {
              const n = f === "All" ? frames.length : counts[f] ?? 0;
              const tone = f === "Selected" ? s.dSel : f === "Extra" ? s.dExt
                : f === "Rejected" ? s.dRej : s.dNeutral;
              return (
                <button key={f} className={`${s.deckItem} ${tone} ${filter === f ? s.deckOn : ""}`}
                  onClick={() => setFilter(f)}>
                  <span className={s.deckDot} />
                  <span className={s.deckName}>{f}</span>
                  <span className={s.deckNum}>{n}</span>
                </button>
              );
            })}
          </div>

          <div className={s.hint}>
            <div><kbd>K</kbd> keep</div>
            <div><kbd>M</kbd> extra</div>
            <div><kbd>X</kbd> reject</div>
            <div><kbd>←</kbd><kbd>→</kbd> move</div>
            <div><kbd>⌘</kbd><kbd>A</kbd> keep all shown</div>
          </div>
        </aside>

        {/* ── stage: the whole-shoot grid ── */}
        <div className={`${s.stage} ${s.stageGrid}`}>
          {/* GRID — scan the whole shoot at once, mark straight from a tile */}
          {view.length ? (
            <div className={s.gridWrap} style={{ "--cols": [2, 3, 4, 6, 8][zoom - 1] }}>
              {view.map((f) => (
                <GridTile key={fid(f)} jobId={jobId} frame={f}
                  active={fid(f) === cur}
                  onPick={() => setCur(fid(f))}
                  onView={() => setViewId(fid(f))}
                  onMark={(b) => markFrame(fid(f), b)} />
              ))}
            </div>
          ) : jobError ? (
            <div className={s.jobErr}>
              <div className={s.jobErrTitle}>Couldn’t import these photos</div>
              <div className={s.jobErrMsg}>{jobError}</div>
              <button className={`${k.btn} ${k.btnGhost}`} onClick={onBack}>Back to Home</button>
            </div>
          ) : (
            <div className={s.loupeEmpty}>{ingesting ? "Preparing thumbnails…" : "No photos in this view."}</div>
          )}
        </div>
      </div>

      {viewFrame && (
        <Lightbox jobId={jobId} frame={viewFrame} index={viewIdx} total={view.length}
          onClose={() => setViewId(null)} onGo={viewGo}
          onMark={(b) => markFrame(fid(viewFrame), b)} />
      )}

      {showCullSettings && (
        <CullSettings value={cullOpts} photoCount={frames.length} deliveryCap={deliveryCap}
          onApply={(v, cap) => {
            capTouched.current = true;
            setCullOpts(v); setDeliveryCap(cap); startAuto(v, cap);
          }}
          onClose={() => setShowCullSettings(false)} />
      )}

    </div>
  );
}

/** Grid tile — scan the whole shoot at once and mark without leaving the grid. */
function GridTile({ jobId, frame, active, onPick, onView, onMark }) {
  const [err, setErr] = useState(false);
  const b = frame.bucket;
  const bcls = b === "Selected" ? s.gSel : b === "Extra" ? s.gExt : b === "Rejected" ? s.gRej : "";
  return (
    <div className={`${s.tile} ${bcls} ${active ? s.tileActive : ""}`}
      onClick={onPick} onDoubleClick={onView}
      title={frame.reason ? `${frame.bucket}: ${frame.reason}` : frame.basename}>
      {err
        ? <div className={s.thumbPh}>{frame.basename}</div>
        : <img loading="lazy" src={api.framePreviewUrl(jobId, fid(frame), 500)}
            alt={frame.basename} onError={() => setErr(true)} />}
      {/* Open the photo full-screen (also: double-click the tile). */}
      <button className={s.tileView} title="Open — view larger"
        onClick={(e) => { e.stopPropagation(); onView(); }}>⤢</button>
      {b && <span className={`${s.tileTag} ${b === "Selected" ? s.tSel : b === "Extra" ? s.tExt : s.tRej}`}>
        {b === "Selected" ? "K" : b === "Extra" ? "E" : "X"}
      </span>}
      <div className={s.tileBar}>
        <button className={`${s.tileAct} ${s.tRejBtn} ${b === "Rejected" ? s.tileOn : ""}`}
          onClick={(e) => { e.stopPropagation(); onMark("Rejected"); }} title="Reject">✕</button>
        <button className={`${s.tileAct} ${s.tExtBtn} ${b === "Extra" ? s.tileOn : ""}`}
          onClick={(e) => { e.stopPropagation(); onMark("Extra"); }} title="Extra">◐</button>
        <button className={`${s.tileAct} ${s.tSelBtn} ${b === "Selected" ? s.tileOn : ""}`}
          onClick={(e) => { e.stopPropagation(); onMark("Selected"); }} title="Keep">✓</button>
      </div>
      <span className={s.tileName}>{frame.basename}</span>
      {frame.reason && <span className={s.tileReason}>{frame.reason}</span>}
    </div>
  );
}

/** Full-screen loupe overlay — open a photo, step through the current view, verdict it.
 *  Esc closes, ← / → step, K / M / X keep / extra / reject (handled by the page). */
function Lightbox({ jobId, frame, index, total, onClose, onGo, onMark }) {
  const [err, setErr] = useState(false);
  const b = frame.bucket;
  return (
    <div className={s.lbOverlay} onClick={onClose}>
      <button className={s.lbClose} onClick={onClose} title="Close (Esc)">×</button>
      <button className={`${s.lbNav} ${s.lbPrev}`} disabled={index <= 0}
        onClick={(e) => { e.stopPropagation(); onGo(-1); }} title="Previous (←)">‹</button>
      <div className={s.lbStage} onClick={(e) => e.stopPropagation()}>
        {err
          ? <div className={s.lbPh}>{frame.basename}</div>
          : <img className={s.lbImg} src={api.framePreviewUrl(jobId, fid(frame), 2000)}
              alt={frame.basename} onError={() => setErr(true)} />}
        <div className={s.lbBar}>
          <span className={s.lbName}>{frame.basename}</span>
          {frame.reason && <span className={s.lbReason}>{frame.reason}</span>}
          <span className={s.lbSpacer} />
          <button className={`${s.lbBtn} ${s.tRejBtn} ${b === "Rejected" ? s.tileOn : ""}`}
            onClick={() => onMark("Rejected")} title="Reject (X)">✕ Reject</button>
          <button className={`${s.lbBtn} ${s.tExtBtn} ${b === "Extra" ? s.tileOn : ""}`}
            onClick={() => onMark("Extra")} title="Extra (M)">◐ Extra</button>
          <button className={`${s.lbBtn} ${s.tSelBtn} ${b === "Selected" ? s.tileOn : ""}`}
            onClick={() => onMark("Selected")} title="Keep (K)">✓ Keep</button>
        </div>
      </div>
      <button className={`${s.lbNav} ${s.lbNext}`} disabled={index >= total - 1}
        onClick={(e) => { e.stopPropagation(); onGo(1); }} title="Next (→)">›</button>
      <span className={s.lbCount}>{index + 1} / {total}</span>
    </div>
  );
}
