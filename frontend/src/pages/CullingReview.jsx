import React, { useEffect, useMemo, useRef, useState, useCallback } from "react";
import k from "../theme/kit.module.css";
import s from "./CullingReview.module.css";
import { api, dialogs } from "../api.js";
import { IconArrowLeft, IconSliders, IconFilter, IconChevronDown, IconLayout, IconList, IconChevronRight, IconMinimize, IconClose, IconInfo, IconCheck, IconAlert, IconClock, IconSparkles, IconTimer, IconCheckCircle, IconAlertCircle, IconFolder, IconCatalog } from "../icons.jsx";
import CullSettings, { loadCullSettings } from "../CullSettings.jsx";
import ClassificationSettings from "../components/ClassificationSettings.jsx";
import { bucketVars } from "../lib/bucketColors.js";
import { useTasks } from "../TaskManager.jsx";
import { buildTreeFromFolders, subtreePaths } from "../lib/folderTree.js";

// The directory a photo lives in, from its real ingested path — this is what makes the
// tree "REAL": counts and structure come from the job's actual frames, never invented.
const dirOf = (rawPath) => {
  const p = rawPath || "";
  const i = p.lastIndexOf("/");
  return i >= 0 ? p.slice(0, i) : "";
};

const findDirNode = (node, path) => {
  if (!node) return null;
  if (node.path === path) return node;
  for (const c of node.children || []) {
    const hit = findDirNode(c, path);
    if (hit) return hit;
  }
  return null;
};

const BUCKET_OF = { Keep: "Selected", Extra: "Extra", Reject: "Rejected" };

// A frame's IDENTITY. Never `basename`: a camera's counter wraps, so one catalog here has
// 3,029 duplicate basenames and a single job had 1,122 — selecting one photo and marking a
// different one. `uid` is derived from the full path server-side; the fallback is only for
// jobs saved before it existed. basename stays as the DISPLAY name.
const fid = (f) => (f && (f.uid || f.basename));
// "Error" is NOT "Unreviewed". Unreviewed means nobody has judged the frame yet;
// Error means the app could not read or score it, so there is nothing to judge.
// "All" first (it's how you clear a status filter back to everything); the rest in the
// order the culling-status card reads best in: what's decided, then what's left.
const FILTERS = ["All", "Selected", "Unreviewed", "Rejected", "Extra", "Error"];

// Grid sort orders. `cull` is the backend's ranked order; the rest let the
// photographer regroup the SAME view without re-culling. Every comparator falls through to
// the basename so the order is deterministic (no tile ever jitters between renders).
const _name = (a, b) => String(a.basename || "").localeCompare(String(b.basename || ""),
  undefined, { numeric: true, sensitivity: "base" });
const _num = (x, d) => (typeof x === "number" ? x : d);
const _bucketRank = (f) => ({ Selected: 0, Extra: 1, Rejected: 2 }[f.bucket] ?? 3);
const SORTS = {
  cull:    { label: "Cull order",    fn: null },   // backend's ranked order, as delivered
  capture: { label: "Capture time",  fn: (a, b) => _num(a.capture_epoch, Infinity) - _num(b.capture_epoch, Infinity) || _name(a, b) },
  // "AI Score" — this is genuinely what quality_score is: the culling model's ranking
  // signal, not a human star rating. "Rating" and "Similarity" sorts are NOT added
  // here: there is no per-frame star rating field and no reference-frame similarity
  // metric computed anywhere in the pipeline, and faking either would be worse than
  // not offering them.
  score:   { label: "AI Score", fn: (a, b) => _num(b.quality_score, -1) - _num(a.quality_score, -1) || _name(a, b) },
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

// Analysis Progress Modal Component
function AnalysisProgressModal({ 
  isOpen, 
  onClose, 
  onMinimize, 
  onCancel, 
  onRetry, 
  onRestore, 
  isMinimized, 
  progress, 
  clusters, 
  timing, 
  stage, 
  jobId, 
  frameCount, 
  counts, 
  lastRun, 
  cullWrite, 
  catalogPath, 
  analyzedCount, 
  stats = {}, 
  error = null 
}) {
  const [hoverMinimize, setHoverMinimize] = useState(false);
  const [hoverCancel, setHoverCancel] = useState(false);

  const R = 70;
  const C = 2 * Math.PI * R;
  const pct = progress && progress.total ? Math.round((progress.done / progress.total) * 100) : 0;
  const indeterminate = progress && !progress.total;
  const ingesting = progress && progress.stage === "ingest";
  const culling = progress && progress.stage === "cull";

  // Stage configurations for the 3-step workflow
  const stages = [
    { id: "prepare", label: "Prepare", description: "Preparing thumbnails" },
    { id: "analyze", label: "Analyze", description: "Analyzing quality, faces & bursts" },
    { id: "deliver", label: "Deliver", description: "Writing results to catalog" },
  ];

  // Current stage info
  const getCurrentStageInfo = () => {
    if (ingesting) return { stage: 0, title: "Prepare", desc: "Preparing thumbnails and loading photos" };
    if (culling) return { stage: 1, title: "Analyze", desc: progress?.message || "Analyzing quality, faces & bursts" };
    return { stage: 2, title: "Deliver", desc: "Writing results to catalog" };
  };

  const currentStage = getCurrentStageInfo();

  // Dynamic statistics from real analysis results
  const statistics = useMemo(() => [
    {
      key: "processed",
      label: "Photos Processed",
      value: stats.photosProcessed ?? analyzedCount ?? (progress?.done ?? 0),
      total: frameCount,
      icon: <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="3" width="18" height="18" rx="2" /><path d="M9 3v2M15 3v2M9 21v2M15 21v2M3 9h2M3 15h2M21 9h2M21 15h2" /></svg>,
      color: "var(--accent)",
      available: (stats.photosProcessed ?? analyzedCount ?? progress?.done ?? 0) > 0,
    },
    {
      key: "scenes",
      label: "Scenes Detected",
      value: stats.scenesDetected ?? clusters?.sceneCount ?? "—",
      icon: <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d="M12 3v1m0 16v1m9-9h-1m4 4h-1m-15.4-9.4l-.7.7m12.7-.7l-.7.7m0 11.3l.7.7M3.4 6.7l.7.7" /></svg>,
      color: "#f5a524", // amber
      available: !!(stats.scenesDetected ?? clusters?.sceneCount),
    },
    {
      key: "groups",
      label: "Groups Created",
      value: stats.groupsCreated ?? clusters?.groupCount ?? "—",
      icon: <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2" /><circle cx="9" cy="7" r="4" /><path d="M23 21v-2a4 4 0 0 0-4-4h-8a4 4 0 0 0-4 4v2" /><circle cx="15" cy="17" r="4" /></svg>,
      color: "var(--selected)",
      available: !!(stats.groupsCreated ?? clusters?.groupCount),
    },
    {
      key: "timeSaved",
      label: "Time Saved",
      value: stats.timeSaved ? `~${stats.timeSaved} min` : "—",
      icon: <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10" /><path d="M12 6v6l4 2" /></svg>,
      color: "#8b5cf6", // purple
      available: !!stats.timeSaved,
    },
    {
      key: "similar",
      label: "Similar Photos Found",
      value: stats.similarPhotos ? stats.similarPhotos.toLocaleString() : "—",
      icon: <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d="M12 3v1m0 16v1m9-9h-1m4 4h-1m-15.4-9.4l-.7.7m12.7-.7l-.7.7m0 11.3l.7.7M3.4 6.7l.7.7" /></svg>,
      color: "#22d3ee", // cyan/teal
      available: !!stats.similarPhotos,
    },
  ], [stats, analyzedCount, progress, frameCount, clusters]);

  const hasError = error || (cullWrite && !cullWrite.ok);
  const errorMessage = error || (cullWrite && cullWrite.error) || "An unexpected error occurred";

  // Minimized floating panel
  if (isMinimized) {
    return (
      <div className={s.minimizedPanel} onClick={onRestore} role="button" tabIndex={0} onKeyDown={(e) => e.key === "Enter" && onRestore()}>
        <div className={s.miniProgressRing}>
          <svg viewBox="0 0 64 64" className={s.miniRingSvg}>
            <circle className={s.miniRingBg} cx="32" cy="32" r="28" />
            <circle className={s.miniRingFg} cx="32" cy="32" r="28"
              strokeDasharray={indeterminate ? `${C * 0.28} ${C}` : C}
              strokeDashoffset={indeterminate ? 0 : C * (1 - pct / 100)} />
          </svg>
          <span className={s.miniPct}>
            {indeterminate ? <span className={s.miniDot} /> : `${pct}%`}
          </span>
        </div>
        <div className={s.miniInfo}>
          <div className={s.miniTitle}>
            {ingesting ? "Preparing thumbnails" : culling ? "Analyzing photos" : "Delivering results"}
          </div>
          <div className={s.miniMeta}>
            {progress?.total ? `${progress.done.toLocaleString()} / ${progress.total.toLocaleString()}` : "starting…"}
            {timing?.eta != null && pct < 100 ? ` · ${fmtDur(timing.eta)} left` : ""}
          </div>
        </div>
        <button className={s.miniRestore} onClick={(e) => { e.stopPropagation(); onRestore(); }} title="Restore">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M8 3H5a2 2 0 0 0-2 2v3" /><path d="M21 8V5a2 2 0 0 0-2-2h-3" /><path d="M3 16v3a2 2 0 0 0 2 2h3" /><path d="M21 16v3a2 2 0 0 1-2 2h-3" />
          </svg>
        </button>
      </div>
    );
  }

  // Full modal
  if (!isOpen) return null;

  return (
    <div className={s.analysisOverlay} onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className={s.analysisModal} role="dialog" aria-modal="true" aria-label="Analysis progress">
        <div className={s.analysisHeader}>
          <div className={s.analysisTitle}>
            <h3>{ingesting ? "Preparing" : culling ? "Analyzing" : "Delivering"}</h3>
            <span className={s.analysisSub}>{frameCount} photos · {progress?.total ? `${progress.done.toLocaleString()} / ${progress.total.toLocaleString()}` : "processing…"}</span>
          </div>
          <div className={s.analysisControls}>
            <button className={`${s.analysisBtn} ${hoverMinimize ? s.hover : ""}`}
              onMouseEnter={() => setHoverMinimize(true)} onMouseLeave={() => setHoverMinimize(false)}
              onClick={onMinimize} title="Minimize to corner" disabled={isMinimized}>
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M21 8V5a2 2 0 0 0-2-2h-3" /><path d="M3 16v3a2 2 0 0 0 2 2h3" /><path d="M8 3H5a2 2 0 0 0-2 2v3" /><path d="M21 16v3a2 2 0 0 1-2 2h-3" />
              </svg>
            </button>
            <button className={`${s.analysisBtn} ${hoverCancel ? s.hover : ""}`}
              onMouseEnter={() => setHoverCancel(true)} onMouseLeave={() => setHoverCancel(false)}
              onClick={onCancel} title="Cancel">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" />
              </svg>
            </button>
          </div>
        </div>

        <div className={s.analysisBody}>
          {/* Progress ring + stage */}
          <div className={s.progressSection}>
            <svg viewBox="0 0 160 160" className={s.apRingSvg}>
              <circle className={s.apRingBg} cx="80" cy="80" r={R} />
              <circle className={s.apRingFg} cx="80" cy="80" r={R}
                strokeDasharray={indeterminate ? `${C * 0.28} ${C}` : C}
                strokeDashoffset={indeterminate ? 0 : C * (1 - pct / 100)} />
            </svg>
            <div className={s.ringCenter}>
              <span className={s.pct}>{indeterminate ? <span className={s.dot} /> : `${pct}%`}</span>
              <span className={s.stageLabel}>
                {ingesting ? "Preparing thumbnails" : culling ? "Analyzing quality, faces & bursts" : "Delivering results"}
              </span>
            </div>
          </div>

          {/* Stage indicator */}
          <div className={s.stageBar}>
            {stages.map((st, i) => (
              <div key={st.id} className={`${s.stepRow} ${i === currentStage.stage ? s.stageActive : ""} ${i < currentStage.stage ? s.stageDone : ""}`}>
                <div className={s.stageDot} />
                <div className={s.stageInfo}>
                  <span className={s.stageName}>{st.label}</span>
                  <span className={s.stageDesc}>{i === currentStage.stage ? currentStage.desc : st.description}</span>
                </div>
              </div>
            ))}
          </div>

          {/* Statistics grid */}
          <div className={s.statsGrid}>
            {statistics.map((stat) => stat.available && (
              <div key={stat.key} className={s.statCard}>
                <div className={s.statIcon} style={{ color: stat.color }}>{stat.icon}</div>
                <div className={s.statContent}>
                  <span className={s.statValue}>{stat.value}</span>
                  <span className={s.statLabel}>{stat.label}</span>
                  {stat.total && <span className={s.statTotal}>of {stat.total.toLocaleString()}</span>}
                </div>
              </div>
            ))}
          </div>

          {/* Error state */}
          {hasError && (
            <div className={s.errorSection}>
              <div className={s.errorIcon}>
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <circle cx="12" cy="12" r="10" /><line x1="12" y1="8" x2="12" y2="12" /><line x1="12" y1="16" x2="12.01" y2="16" />
                </svg>
              </div>
              <div className={s.errorContent}>
                <strong>Analysis failed</strong>
                <span>{errorMessage}</span>
              </div>
              <button className={s.retryBtn} onClick={onRetry}>
                <IconRotateCcw width={16} height={16} /> Retry
              </button>
            </div>
          )}

          {/* Completion actions */}
          {pct === 100 && !hasError && !ingesting && (
            <div className={s.completeSection}>
              <div className={s.completeIcon}>
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <polyline points="20 6 9 17 4 12" />
                </svg>
              </div>
              <div className={s.completeContent}>
                <strong>Analysis complete</strong>
                <span>{frameCount} photos analyzed</span>
              </div>
              <div className={s.completeActions}>
                {catalogPath && (
                  <button className={`${k.btn} ${k.btnGold}`} onClick={() => { onClose(); window.open(`/api/catalog/${jobId}/open-lightroom`, "_blank"); }}>
                    Open in Lightroom
                  </button>
                )}
                <button className={`${k.btn} ${k.btnGhost}`} onClick={onClose}>Close</button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default function CullingReview({ jobId, jobName, onBack }) {
  const [frames, setFrames] = useState([]);
  const [filter, setFilter] = useState("All");
  const [sort, setSort] = useState("capture");
  const [viewId, setViewId] = useState(null);
  const [cur, setCur] = useState(null);
  // Index into [2,3,4,6,8] columns; 4 -> 6 columns, matching the reference layout's
  // large-desktop density. Still fully adjustable via the density control.
  const [zoom, setZoom] = useState(4);
  const [progress, setProgress] = useState(null);
  const [bulkMsg, setBulkMsg] = useState(null);
  const [jobError, setJobError] = useState(null);
  const [cullOpts, setCullOpts] = useState(loadCullSettings);
  const [showCullSettings, setShowCullSettings] = useState(false);
  const [running, setRunning] = useState(false);
  const [timing, setTiming] = useState(null);
  const [lastRun, setLastRun] = useState(null);
  // Left directory panel: which real folder (from the job's own ingested paths) is
  // currently isolated. null = the whole job — the tree's own root row.
  const [dirPath, setDirPath] = useState(null);
  // Smart Groups — the AI classification manifest (Bride Portraits, Ceremony, ...),
  // fetched only for a catalog-sourced job. null = not fetched / not run yet; the UI
  // must never invent a group or a count while this is null.
  const [catData, setCatData] = useState(null);
  const [classifyRunning, setClassifyRunning] = useState(false);
  const [groupFilter, setGroupFilter] = useState(null);       // a Smart Group name, or null
  const [aiFacet, setAiFacet] = useState(null);                // "duplicate" | "blink" | "blur" | null
  const [showAiGroups, setShowAiGroups] = useState(false);
  // Smart search (spec section 9) — a set of matched basenames, or null when no query
  // is active. Kept separate from `groupFilter` so the two can't fight over one slot.
  const [catQuery, setCatQuery] = useState("");
  const [catSearchMatched, setCatSearchMatched] = useState(null);
  const [catSearchBusy, setCatSearchBusy] = useState(false);
  const [showClassifySettings, setShowClassifySettings] = useState(false);
  // Rename/merge: a group name picked with the row's ⋯ menu, plus a merge selection
  // when the photographer is folding several groups into one.
  const [groupMenuFor, setGroupMenuFor] = useState(null);
  const [renamingGroup, setRenamingGroup] = useState(null);   // [name, key] or null
  const [mergeMode, setMergeMode] = useState(false);
  const [mergeSelection, setMergeSelection] = useState(() => new Set());
  const [dirExpanded, setDirExpanded] = useState(() => new Set());
  // How many of `view` are actually mounted to the DOM at once. Real windowing, not a
  // cosmetic label: thousands of <img> tags at once is what makes a big shoot feel slow,
  // so raising this is a genuine (if blunt) trade of memory for "show me everything now".
  const [pageSize, setPageSize] = useState(144);
  const [catalogPath, setCatalogPath] = useState(null);
  const [cullWrite, setCullWrite] = useState(null);
  const [colorLabels, setColorLabels] = useState(null);
  // Progress modal: centered while a run is in flight, collapsed to a chip when the
  // photographer minimizes it so they can review photos while culling finishes.
  const [minimized, setMinimized] = useState(false);
  // The "Culling done" bar, shown once a run finishes and dismissed by hand or by
  // starting another run.
  const [showDone, setShowDone] = useState(false);
  // Delivery cap: a number = exactly that many Selected, null = no cap. Owned here
  // because CullSettings only proposes one via onApply; startAuto defaults to it.
  const [deliveryCap, setDeliveryCap] = useState(null);
  const framesRef = useRef([]);
  const wasRunning = useRef(false);
  const lastCullSig = useRef(null);
  const askedSettings = useRef(false);
  const capTouched = useRef(false);
  const phaseRef = useRef({ stage: null, t0: 0, done0: 0 });
  const { setForeground } = useTasks();

  // New state for analysis modal
  const [showAnalysisModal, setShowAnalysisModal] = useState(false);
  const [analysisMinimized, setAnalysisMinimized] = useState(false);
  const [clusters, setClusters] = useState(null);
  const [analysisStats, setAnalysisStats] = useState({});


  // The backend reports failures on the job as `cull_errors`; fall back to frames
  // whose bucket is Error so the panel still works for a job saved before that field.
  const errorFrames = useMemo(() => {
    const fromJob = clusters?.cull_errors;
    if (Array.isArray(fromJob) && fromJob.length) return fromJob;
    return frames.filter((f) => f.bucket === "Error").map((f) => ({
      frame_id: f.frame_id, basename: f.basename, path: f.raw_path,
      reason_code: "UNKNOWN", stage: "—",
    }));
  }, [clusters, frames]);

  // counts stays JOB-WIDE — it feeds the "Culling done" summary and the progress modal,
  // which report on the whole run regardless of which folder is being looked at.
  const counts = useMemo(() => {
    const c = { Selected: 0, Extra: 0, Rejected: 0, Error: 0, Unreviewed: 0 };
    for (const f of frames) c[f.bucket && c[f.bucket] !== undefined ? f.bucket : "Unreviewed"]++;
    return c;
  }, [frames]);

  // Real directory tree from the job's own ingested file paths — no invented names, no
  // hardcoded counts. Rebuilds whenever the frame list changes (e.g. ingest streaming
  // in more thumbnails), so counts are always the actual current contents.
  const dirTree = useMemo(() => {
    const counted = new Map();
    for (const f of frames) {
      const d = dirOf(f.raw_path);
      if (d) counted.set(d, (counted.get(d) || 0) + 1);
    }
    const rows = [...counted.entries()].map(([path, count]) => ({ path, count }));
    return buildTreeFromFolders(rows, jobName || "This job");
  }, [frames, jobName]);

  // Expand the root and its immediate children the first time the tree has content —
  // exactly the pattern the catalog import picker already uses.
  useEffect(() => {
    if (dirTree.children?.length && dirExpanded.size === 0) {
      setDirExpanded(new Set([dirTree.path, ...dirTree.children.map((c) => c.path)]));
    }
  }, [dirTree, dirExpanded.size]);

  const dirNode = useMemo(
    () => (dirPath ? findDirNode(dirTree, dirPath) : null),
    [dirTree, dirPath]
  );
  // Every real folder path under the selected node (inclusive) — a photo's directory
  // must be exactly one of these to belong to the current folder.
  const dirMatch = useMemo(
    () => (dirNode ? new Set(subtreePaths(dirNode)) : null),
    [dirNode]
  );
  const dirFrames = useMemo(
    () => (dirMatch ? frames.filter((f) => dirMatch.has(dirOf(f.raw_path))) : frames),
    [frames, dirMatch]
  );
  // The breadcrumb / "CURRENT FOLDER" chain, root to selection — used by both the top
  // toolbar breadcrumb and the sidebar's current-folder readout.
  const dirChain = useMemo(() => {
    const trail = [];
    const walk = (node) => {
      trail.push(node);
      if (node === dirNode) return true;
      for (const c of node.children || []) if (walk(c)) return true;
      trail.pop();
      return false;
    };
    if (dirNode) walk(dirTree);
    else trail.push(dirTree);
    return trail;
  }, [dirTree, dirNode]);

  // The root's displayed name — "Lightroom Catalog" for a catalog-sourced job, so the
  // breadcrumb and Current Folder card agree with the Folders tree root below them,
  // instead of showing the source three different ways on one screen.
  const dirNodeLabel = (node, i) => (i === 0 && catalogPath ? "Lightroom Catalog" : node.name);

  // Folder-scoped verdict counts, for the compact CULLING STATUS list under the tree —
  // deliberately separate from job-wide `counts` above.
  const folderCounts = useMemo(() => {
    const c = { Selected: 0, Extra: 0, Rejected: 0, Error: 0, Unreviewed: 0 };
    for (const f of dirFrames) c[f.bucket && c[f.bucket] !== undefined ? f.bucket : "Unreviewed"]++;
    return c;
  }, [dirFrames]);

  // Smart Groups / AI classification — available for ANY job, catalog or plain folder.
  // This used to be gated on isCatalogMode ("Catalog Culling additionally gets Smart
  // Groups"), but that was a UI-only restriction with no backend basis: /jobs/{id}/
  // classify runs on job.frames + preview_path, which every job has, catalog-sourced
  // or not — it never reads catalog_path. That gate just hid the whole feature (Smart
  // Groups, search, per-photo category chips, "Run AI classification") from every
  // folder-imported job, with no visible reason and no way to discover it existed.
  useEffect(() => {
    if (!jobId) return;
    let cancelled = false;
    let timer = null;
    const poll = async () => {
      try {
        const [cats, status] = await Promise.all([
          api.getCategories(jobId).catch(() => null),
          api.classifyStatus(jobId).catch(() => null),
        ]);
        if (cancelled) return;
        if (cats) setCatData(cats);
        const running = !!status?.running;
        setClassifyRunning(running);
        if (running) timer = setTimeout(poll, 2500);
      } catch { /* classification simply hasn't run yet — not an error state */ }
    };
    poll();
    return () => { cancelled = true; if (timer) clearTimeout(timer); };
  }, [jobId]);

  // Smart search (spec section 9) — debounced so typing "bride haldi candid" doesn't
  // fire a request per keystroke. An empty query clears the filter rather than matching
  // everything, so the grid falls back to whatever status/group filter was already set.
  useEffect(() => {
    const q = catQuery.trim();
    if (!q || !jobId) { setCatSearchMatched(null); setCatSearchBusy(false); return; }
    setCatSearchBusy(true);
    const t = setTimeout(async () => {
      try {
        const r = await api.searchCategories(jobId, q);
        setCatSearchMatched(new Set(r.matched || []));
      } catch {
        setCatSearchMatched(new Set());   // not classified yet / no match — empty, not an error
      } finally {
        setCatSearchBusy(false);
      }
    }, 350);
    return () => clearTimeout(t);
  }, [catQuery, jobId]);

  // {basename -> Set of Smart Group names that frame actually earned}. Keyed by
  // basename rather than array position — the classification pass and the live frame
  // list are two separate fetches and must not be assumed to stay index-aligned.
  const frameGroups = useMemo(() => {
    const m = new Map();
    if (!catData?.frames) return m;
    for (const fc of catData.frames) {
      const names = (fc.categories || []).map((c) => c.name);
      if (names.length) m.set(fc.basename, new Set(names));
    }
    return m;
  }, [catData]);

  // Smart Groups list: exactly what the classifier found for THIS job, largest first.
  // A group that never occurs never appears — the taxonomy is not pre-rendered as a
  // zero-filled checklist.
  const smartGroups = useMemo(() => {
    const c = catData?.collections || {};
    return Object.entries(c).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1]);
  }, [catData]);

  // Per-group metadata for the sidebar row: a real thumbnail (the first frame that
  // actually earned the label) and a real average confidence — never invented, and
  // absent (not zero) for a group whose frames somehow carry no confidence at all.
  // Also the underlying taxonomy KEY (rename/merge address categories by key, since a
  // name is just display text and can itself be the thing being renamed).
  const groupMeta = useMemo(() => {
    const m = new Map();
    if (!catData?.frames) return m;
    for (const fc of catData.frames) {
      for (const c of (fc.categories || [])) {
        let g = m.get(c.name);
        if (!g) { g = { key: c.key, sample: fc.basename, sum: 0, n: 0 }; m.set(c.name, g); }
        g.sum += c.confidence || 0;
        g.n += 1;
      }
    }
    return m;
  }, [catData]);

  // AI Groups — derived straight from signals every frame already carries, whether or
  // not classification has ever run. "Best Expressions" is deliberately NOT included
  // here: there is no per-frame signal distinct from the quality ranking that already
  // drives Selected/Extra/Rejected, and inventing one would be exactly the kind of
  // fabricated metric this app avoids elsewhere.
  const aiGroups = useMemo(() => {
    const dupCounts = new Map();
    for (const f of dirFrames) {
      if (f.duplicate_group != null) dupCounts.set(f.duplicate_group, (dupCounts.get(f.duplicate_group) || 0) + 1);
    }
    let duplicates = 0;
    for (const n of dupCounts.values()) if (n > 1) duplicates += n;
    const blink = dirFrames.filter((f) => f.blink_flag).length;
    const blur = dirFrames.filter((f) => f.focus_flag).length;
    return [
      { key: "duplicate", label: "Similar / Duplicate Frames", count: duplicates },
      { key: "blink", label: "Eyes Closed", count: blink },
      { key: "blur", label: "Blur / Motion", count: blur },
    ].filter((g) => g.count > 0);
  }, [dirFrames]);

  const toggleDirExpand = useCallback((path) => {
    setDirExpanded((e) => {
      const n = new Set(e);
      n.has(path) ? n.delete(path) : n.add(path);
      return n;
    });
  }, []);

  // How many frames share each duplicate_group — used by the "duplicate" AI facet so
  // filtering means "actually part of a cluster", not merely "has a group id" (a
  // cluster of one is not a duplicate of anything).
  const dupGroupSizes = useMemo(() => {
    const c = new Map();
    for (const f of dirFrames) {
      if (f.duplicate_group != null) c.set(f.duplicate_group, (c.get(f.duplicate_group) || 0) + 1);
    }
    return c;
  }, [dirFrames]);

  // Position of each frame in the job's OWN stored order (from `frames`, not the
  // filtered/sorted `view`) — the backend analyzes frames in that same order, so this is
  // what lets a grid tile show "the analysis pass has reached this one yet" honestly,
  // regardless of what sort/filter the photographer currently has the grid set to.
  const frameOrderIndex = useMemo(() => {
    const m = new Map();
    frames.forEach((f, i) => m.set(fid(f), i));
    return m;
  }, [frames]);

  const view = useMemo(() => {
    let base = filter === "All" ? dirFrames
      : filter === "Unreviewed" ? dirFrames.filter((f) => !f.bucket)
      : dirFrames.filter((f) => f.bucket === filter);
    // Smart Group facet: only frames the classifier actually placed in this group.
    if (groupFilter) {
      base = base.filter((f) => frameGroups.get(f.basename)?.has(groupFilter));
    }
    // AI facet: additive to the status filter, not a replacement for it.
    if (aiFacet === "duplicate") {
      base = base.filter((f) => f.duplicate_group != null && (dupGroupSizes.get(f.duplicate_group) || 0) > 1);
    } else if (aiFacet === "blink") {
      base = base.filter((f) => !!f.blink_flag);
    } else if (aiFacet === "blur") {
      base = base.filter((f) => !!f.focus_flag);
    }
    // Smart search — additive to every other filter, same as the AI facets.
    if (catSearchMatched) {
      base = base.filter((f) => catSearchMatched.has(f.basename));
    }
    const fn = SORTS[sort]?.fn;
    // Sort a COPY (never mutate `frames`); "Cull order" keeps the backend ranking untouched.
    return fn ? [...base].sort(fn) : base;
  }, [dirFrames, filter, sort, groupFilter, aiFacet, frameGroups, dupGroupSizes, catSearchMatched]);

  // A straight cap, not an offset — slice(0, N) always starts from the first photo in
  // the current view, so switching folder/filter can never leave a stale window behind.
  const visibleView = useMemo(() => view.slice(0, pageSize), [view, pageSize]);

  // When the filter changes the current photo often is not in the new view. findIndex
  // returns -1 and Math.max(0, -1) silently pinned it to 0, while `curFrame` could still
  // fall back to a frame OUTSIDE the active filter — so Loupe showed a photo the tab you
  // just clicked does not contain. Snap the cursor into the view instead.
  const foundIndex = view.findIndex((f) => fid(f) === cur);
  // curIndex still falls back to 0 — arrow-key navigation needs a valid starting point
  // even with nothing explicitly selected yet. curFrame does NOT: it must be null
  // whenever `cur` is null, or the inspector panel (rendered on `curFrame && ...`)
  // can never actually close — see the effect below for why this used to be impossible.
  const curIndex = foundIndex >= 0 ? foundIndex : 0;
  const curFrame = cur != null ? (view[curIndex] || null) : null;

  // Only re-snap `cur` when it pointed at a REAL selection that fell out of the current
  // filter/view (comment above — the case this effect exists for). Firing on `cur ===
  // null` too was the actual bug: clicking the inspector's × set cur to null, foundIndex
  // came back -1 (null matches nothing), and this effect immediately selected frame 0
  // again — "unable to close" the panel, reported directly. A deliberate close must stay
  // closed.
  useEffect(() => {
    if (cur != null && view.length && foundIndex < 0) setCur(fid(view[0]));
  }, [view, foundIndex, cur]);

  const go = useCallback((delta) => {
    if (!view.length) return;
    const i = Math.min(view.length - 1, Math.max(0, curIndex + delta));
    setCur(fid(view[i]));
  }, [view, curIndex]);

  // Serialize frame signals for active learning
  const serializeSignals = (frame) => ({
    quality_score: frame.quality_score,
    blink_flag: frame.blink_flag,
    focus_flag: frame.focus_flag,
    phash: frame.phash,
    exposure_ok: frame.exposure_ok,
    composition: frame.composition,
    expression: frame.expression,
    n_faces: frame.n_faces,
    sharpness: frame.sharpness,
    sharp_norm: frame.sharp_norm,
    eye_score: frame.eye_score,
    face_prominence: frame.face_prominence,
    tone: frame.tone,
    aesthetic: frame.aesthetic,
    iqa_score: frame.iqa_score,
    intent: frame.intent,
    subject_sharpness: frame.subject_sharpness,
    creative_intent: frame.creative_intent,
    creative_score: frame.creative_score,
    background_separation: frame.background_separation,
    embrace: frame.embrace,
    moment: frame.moment,
    moment_conf: frame.moment_conf,
    moment_weight: frame.moment_weight,
    moment_must_keep: frame.moment_must_keep,
    v_blur: frame.v_blur,
    v_composition: frame.v_composition,
    v_pose: frame.v_pose,
    v_subject: frame.v_subject,
    v_face_quality: frame.v_face_quality,
    v_eye_open: frame.v_eye_open,
    v_scene: frame.v_scene,
    v_scene_conf: frame.v_scene_conf,
    v_event: frame.v_event,
    v_event_conf: frame.v_event_conf,
  });

  const recordCorrectionIfChanged = async (frame, newBucket) => {
    const oldBucket = frame.bucket;
    if (oldBucket === newBucket) return; // No actual change
    if (!oldBucket && newBucket === "Unreviewed") return; // Unreviewed -> Unreviewed
    try {
      await api.recordCorrection(jobId, fid(frame), newBucket, serializeSignals(frame));
    } catch { /* silent - active learning is best effort */ }
  };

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
    try { 
      await api.setBucket(jobId, bn, bucket); 
      await recordCorrectionIfChanged(curFrame, bucket);
    } catch { /* keep optimistic */ }
  }, [curFrame, filter, view, curIndex, go, jobId]);

  // Mark ANY frame (grid tiles / compare panes), without moving the cursor.
  const markFrame = useCallback(async (basename, bucket) => {
    const frame = frames.find((f) => fid(f) === basename);
    setFrames((fs) => fs.map((f) => (fid(f) === basename ? { ...f, bucket } : f)));
    try { 
      await api.setBucket(jobId, basename, bucket); 
      if (frame) await recordCorrectionIfChanged(frame, bucket);
    } catch { /* keep optimistic */ }
  }, [jobId, frames]);

  // Mark EVERY photo in the current view at once. Marking 5,000 photos one key at a time
  // is not a workflow — Cmd/Ctrl+A keeps them all, and with a filter active it applies to
  // exactly what is on screen (e.g. filter Rejected, then keep them all back).
  const markAllInView = useCallback(async (bucket) => {
    const framesToMark = view.filter((f) => f.bucket !== bucket);
    if (!framesToMark.length) return;
    setFrames((fs) => fs.map((f) => (framesToMark.some((m) => fid(m) === fid(f)) ? { ...f, bucket } : f)));
    setBulkMsg(`${bucket === "Selected" ? "Kept" : bucket} ${framesToMark.length.toLocaleString()} photos`);
    // Sequential on purpose: 5,000 parallel POSTs would swamp the local backend.
    for (const frame of framesToMark) {
      try { 
        await api.setBucket(jobId, fid(frame), bucket); 
        await recordCorrectionIfChanged(frame, bucket);
      } catch { /* keep optimistic */ }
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
      // Space opens the selected photo full-screen — the keyboard equivalent of double-
      // clicking a tile (or its hover toolbar's zoom button), for anyone who never
      // discovers that gesture on their own. preventDefault so the grid doesn't also
      // page-scroll underneath the photo that just opened.
      else if (e.key === " " && curFrame) { e.preventDefault(); setViewId(fid(curFrame)); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mark, go, markAllInView, viewId, viewGo, markFrame, curFrame]);

  // cap: a number = exactly that many Selected; null/0 = no cap. 0 is sent explicitly
  // because the backend treats null as "fall back to the job's stored cap", which is
  // what let a stale cap keep applying after the photographer had cleared it.
  async function startAuto(opts = cullOpts, cap = deliveryCap) {
    setLastRun(null);
    setShowDone(false);
    setMinimized(false);
    // The actual rendered progress UI is AnalysisProgressModal, gated on
    // showAnalysisModal/analysisMinimized — not the legacy `minimized` flag above. Nothing
    // ever opened it, so starting a cull showed no progress bar at all: the "Culling…"
    // button changed label, and that was the only visible sign anything was happening.
    setShowAnalysisModal(true);
    setAnalysisMinimized(false);
    // optimistic reset so the user sees a fresh cull begin (not stale verdicts)
    setFrames((fs) => fs.map((f) => ({ ...f, bucket: null })));
    phaseRef.current = { stage: "cull", t0: Date.now(), done0: 0 };
    setTiming(null);   // no ETA until the next poll tick has a real rate to compute it from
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

  // New Analysis Modal handlers
  const handleAnalysisMinimize = useCallback(() => {
    setAnalysisMinimized(true);
  }, []);

  const handleAnalysisRestore = useCallback(() => {
    setAnalysisMinimized(false);
  }, []);

  const handleAnalysisCancel = useCallback(async () => {
    await cancelRun();
    setShowAnalysisModal(false);
    setAnalysisMinimized(false);
  }, [cancelRun]);

  const handleAnalysisRetry = useCallback(async () => {
    await retryWriteCatalog();
  }, [retryWriteCatalog]);

  const handleAnalysisRestoreFromMinimized = useCallback(() => {
    setAnalysisMinimized(false);
  }, []);

  const handleAnalysisClose = useCallback(() => {
    setShowAnalysisModal(false);
    setAnalysisMinimized(false);
  }, []);

  const ingesting = progress && progress.stage === "ingest";
  const culling = progress && progress.stage === "cull";
  const inProgress = ingesting || culling || running;

  // Once the run has actually stopped, re-enable the Cancel control for any future run.
  useEffect(() => { if (!inProgress && cancelling) setCancelling(false); }, [inProgress, cancelling]);

  // A run has FINISHED when it was running and no longer is. `wasRunning` is a ref, not
  // state, so this fires exactly once per run rather than on every poll tick, and a
  // cancel clears it before we get here so cancelling never shows "Culling done".
  useEffect(() => {
    if (inProgress || !wasRunning.current) return;
    wasRunning.current = false;
    setShowDone(true);
  }, [inProgress]);

  // Load the job, START INGEST if it has never run, and keep polling while it works.
  //
  // Three things were missing here, and together they were why a folder imported with
  // 6,782 photos showed "0 photos · No photos in this view":
  //
  //   1. NOTHING EVER STARTED INGEST. `POST /jobs` only creates the record; the job sat
  //      at state "created" with frames: [] forever. This screen renders a "Preparing
  //      thumbnails" stage that nothing could trigger.
  //   2. THERE WAS NO POLL. `setProgress` was never called from anywhere, so `progress`
  //      stayed null, `ingesting`/`culling` were permanently false, and the frame list
  //      was fetched exactly once — before ingest could have produced anything.
  //   3. FRAMES CAME FROM THE WRONG PLACE. `GET /jobs/{id}` returns `frame_count`, NOT
  //      `frames`, so `job.frames || []` was always []. The list lives at
  //      `GET /jobs/{id}/frames`.
  //
  // The backend also names its progress fields `processed` / `current_label`, while this
  // screen reads `done` / `message`, so the payload is mapped rather than passed through.
  useEffect(() => {
    let cancelled = false;
    let timer = null;
    let askedIngest = false;

    const tick = async () => {
      try {
        const job = await api.getJob(jobId);
        if (cancelled) return;

        if (job.color_labels) setColorLabels(job.color_labels);
        if (job.catalog_path) setCatalogPath(job.catalog_path);
        if (job.counts) setClusters((c) => c ?? job.clusters ?? null);

        const p = job.progress || {};
        setProgress(p.stage ? {
          stage: p.stage,
          done: p.processed ?? 0,
          total: p.total ?? 0,
          message: p.current_label || "",
          state: p.state,
        } : null);

        // Estimated time remaining — phaseRef and the `timing` state both already existed
        // (fed into the progress UI's "· Xm left" text) but nothing ever computed a value,
        // so the ETA never appeared. A stage boundary (ingest -> cluster -> cull, or a
        // stage that restarts on resume) resets the clock rather than averaging a rate
        // across two different kinds of work — each stage gets its own fresh measurement.
        if (p.stage && p.total) {
          const ph = phaseRef.current;
          if (ph.stage !== p.stage) {
            phaseRef.current = { stage: p.stage, t0: Date.now(), done0: p.processed ?? 0 };
            setTiming(null);          // no rate yet for the new stage
          } else {
            const elapsed = Date.now() - ph.t0;
            const doneSince = (p.processed ?? 0) - ph.done0;
            if (elapsed > 1500 && doneSince > 0) {
              const rate = doneSince / elapsed;                    // items / ms
              const remaining = Math.max(0, p.total - (p.processed ?? 0));
              setTiming({ eta: Math.round(remaining / rate) });
            }
          }
        } else {
          setTiming(null);
        }

        setRunning(Boolean(job.running));
        if (job.running) wasRunning.current = true;
        setJobError((job.errors && job.errors.length) ? job.errors.join("; ") : null);

        // Photos appear as ingest writes them, so the wall fills while it runs rather
        // than staying empty until the very end.
        if (job.frame_count > 0) {
          const r = await api.getFrames(jobId);
          if (!cancelled && r?.frames) setFrames(r.frames);
        }

        // A job that has never been ingested has no thumbnails to show. Start it once,
        // and only when nothing is already running, so a reopened screen never kicks
        // off a second pass over the same folder.
        //
        // "created" used to be the ONLY state this checked, so a job left mid-flight —
        // backend restarted, app closed, anything that killed the worker without
        // finishing — sat forever with nothing running and nothing to re-trigger it:
        // not "created" (so this never fired), and if it had already ingested some
        // frames before being interrupted (mid-cluster, mid-cull), frame_count > 0 hid
        // it from even the old narrower check. That's a permanently stuck "0 photos /
        // Preparing thumbnails…" screen, OR a fully-loaded grid that can never finish
        // grouping or culling — no way out but deleting the job. `job.interrupted`
        // (same "work in flight, nobody alive to finish it" check History already
        // uses) now covers both: any orphaned job gets one resume kick, which already
        // knows how to pick up from wherever it actually stopped.
        if (!askedIngest && !job.running && (job.frame_count === 0 || job.interrupted)) {
          askedIngest = true;
          const kick = job.state === "created" ? api.startIngest(jobId) : api.resumeJob(jobId);
          // This is the other real entry point into a running job besides the "Start
          // Culling" button — an auto-resumed ingest needs the same progress modal a
          // manually-started cull gets, or a reopened screen sits on a blank grid with
          // no visible sign anything is happening.
          setShowAnalysisModal(true);
          setAnalysisMinimized(false);
          phaseRef.current = { stage: "ingest", t0: Date.now(), done0: 0 };
          try { await kick; } catch (e) {
            setJobError(`Could not start preparing this folder: ${e.message || e}`);
          }
        }

        // Poll only while there is something to watch; otherwise settle down.
        const busy = Boolean(job.running) || (p.stage && p.state === "running");
        timer = setTimeout(tick, busy ? 700 : 2500);
      } catch (e) {
        if (!cancelled) {
          console.error("Failed to load job:", e);
          timer = setTimeout(tick, 3000);
        }
      }
    };

    tick();
    return () => { cancelled = true; if (timer) clearTimeout(timer); };
  }, [jobId]);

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
  // Folder-scoped equivalents, for anything reporting on the CURRENT view rather than
  // the whole job (the toolbar readout, the Catalog Overview strip).
  const folderReviewed = folderCounts.Selected + folderCounts.Extra + folderCounts.Rejected;
  const folderDonePct = dirFrames.length ? Math.round((folderReviewed / dirFrames.length) * 100) : 0;
  // The run modal: no known total yet => indeterminate (spinner), else a real percentage.
  // Pipeline stepper — Prepare (thumbnails) -> Analyze (cull) -> Deliver (write to catalog).
  const indeterminate = inProgress && !(progress && progress.total);
  const stageIdx = ingesting ? 0 : 1;

  return (
    <div className={s.wrap} style={bucketVars(colorLabels)}>
      {/* Slim top bar — the photo is the point, so chrome stays out of the way. */}
      <div className={s.bar}>
        {/* ── LEFT: back / home / breadcrumb / count ── */}
        <div className={s.barLeft}>
          <button className={s.back} onClick={onBack}><IconArrowLeft width={16} height={16} /> Home</button>
          {/* Real breadcrumb: each segment is an actual node in the directory tree built
              from this job's own file paths, so clicking one genuinely re-scopes the grid —
              it is not decorative. */}
          <nav className={s.crumbs} aria-label="Folder path">
            {dirChain.map((node, i) => (
              <React.Fragment key={node.path}>
                {i > 0 && <span className={s.crumbSep}>›</span>}
                <button
                  className={`${s.crumb} ${i === dirChain.length - 1 ? s.crumbCurrent : ""}`}
                  onClick={() => setDirPath(i === 0 ? null : node.path)}
                  disabled={i === dirChain.length - 1}
                >
                  {dirNodeLabel(node, i)}
                </button>
              </React.Fragment>
            ))}
          </nav>
          <span className={s.count}>{dirFrames.length.toLocaleString()} photos</span>
        </div>

        {/* ── CENTER: sort — grid density lives in the bottom bar now ── */}
        <div className={s.barCenter}>
          <label className={s.sort}>
            <span className={s.sortLabel}>Sort</span>
            <select value={sort} onChange={(e) => setSort(e.target.value)} aria-label="Sort photos by">
              {SORT_KEYS.map((k) => <option key={k} value={k}>{SORTS[k].label}</option>)}
            </select>
          </label>
        </div>

        {/* ── RIGHT: reviewed count, run status, culling actions ── */}
        <div className={s.barRight}>
          <span className={s.selCount}>{folderReviewed.toLocaleString()} / {dirFrames.length.toLocaleString()} reviewed</span>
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
      </div>

      {/* New Analysis Progress Modal */}
      <AnalysisProgressModal
        isOpen={showAnalysisModal}
        onClose={handleAnalysisClose}
        onMinimize={handleAnalysisMinimize}
        onCancel={handleAnalysisCancel}
        onRetry={handleAnalysisRetry}
        onRestore={handleAnalysisRestoreFromMinimized}
        isMinimized={analysisMinimized}
        progress={progress}
        clusters={clusters}
        timing={timing}
        stage={progress?.stage}
        jobId={jobId}
        frameCount={frames.length}
        counts={counts}
        lastRun={lastRun}
        cullWrite={cullWrite}
        catalogPath={catalogPath}
        analyzedCount={progress?.done}
        stats={analysisStats}
        error={jobError}
      />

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

      <div className={`${s.body} ${curFrame ? s.bodyWithInspector : ""}`}>
        {/* ── left deck: progress ring + verdict filters, stacked vertically ── */}
        <aside className={s.deck}>
          {/* CURRENT FOLDER — tells the photographer, at a glance, which real folder
              the grid on the right is showing right now. */}
          <div className={s.dirCurrent}>
            <div className={s.dirCurrentLabel}>Current folder</div>
            <div className={s.dirCurrentPath} title={dirChain.map(dirNodeLabel).join(" / ")}>
              {dirChain.map(dirNodeLabel).join(" / ")}
            </div>
            <div className={s.dirCurrentCount}>{dirFrames.length.toLocaleString()} photos</div>
          </div>

          {/* CATALOG — status counts, scoped to the current folder so they read
              consistently with the count above. Same data as before; renamed to match
              the Catalog Culling vocabulary since it applies in both modes. */}
          <div className={s.statusSection}>
            <div className={s.dirHeader}>Catalog</div>
            <div className={s.statusList}>
              {FILTERS.map((f) => {
                const n = f === "All" ? dirFrames.length : folderCounts[f] ?? 0;
                const tone = f === "Selected" ? s.dSel : f === "Extra" ? s.dExt
                  : f === "Rejected" ? s.dRej : f === "Error" ? s.dErr : s.dNeutral;
                if (f === "Error" && !n) return null;
                return (
                  <button key={f} className={`${s.statusItem} ${tone} ${filter === f && !groupFilter ? s.deckOn : ""}`}
                    onClick={() => { setFilter(f); setGroupFilter(null); }}>
                    <span className={s.deckDot} />
                    <span className={s.deckName}>{f}</span>
                    <span className={s.deckNum}>{n}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* SMART GROUPS — real output of the AI classification pipeline, never a
              pre-rendered taxonomy. Visually distinct from FOLDERS below: a small
              accent dot instead of a folder glyph, so "the AI thinks this is a bride
              portrait" reads as categorically different from "this file lives here".
              Available for any job — folder-imported or catalog-sourced. */}
          {!!jobId && (
            <div className={s.groupSection}>
              {/* Smart search (spec section 9) — an attribute filter over the same
                  manifest Smart Groups reads, so it composes with the status/group
                  filters rather than replacing them. */}
              {!!smartGroups.length && (
                <div className={s.searchBox}>
                  <input className={s.searchInput} type="text" value={catQuery}
                    placeholder="Search e.g. bride haldi candid…"
                    onChange={(e) => setCatQuery(e.target.value)} />
                  {catQuery.trim() && (
                    <div className={s.searchHint}>
                      {catSearchBusy ? "Searching…"
                        : `${catSearchMatched ? catSearchMatched.size : 0} match${catSearchMatched?.size === 1 ? "" : "es"}`}
                    </div>
                  )}
                </div>
              )}

              <div className={s.groupSectionHead}>
                <div className={s.dirHeader} style={{ marginBottom: 0 }}>Smart groups</div>
                {!!smartGroups.length && (
                  <div className={s.groupHeadBtns}>
                    <button className={`${s.groupIconBtn} ${mergeMode ? "on" : ""}`}
                      title={mergeMode ? "Cancel merge" : "Merge groups"}
                      onClick={() => { setMergeMode((v) => !v); setMergeSelection(new Set()); }}>
                      ⇄
                    </button>
                    <button className={s.groupIconBtn} title="Classification settings"
                      onClick={() => setShowClassifySettings(true)}>⚙</button>
                  </div>
                )}
              </div>

              {mergeMode && (
                <div className={s.mergeBar}>
                  <span>{mergeSelection.size ? `${mergeSelection.size} selected` : "Pick groups to merge"}</span>
                  <span style={{ display: "flex", gap: 6 }}>
                    <button className={s.mergeBarCancel}
                      onClick={() => { setMergeMode(false); setMergeSelection(new Set()); }}>Cancel</button>
                    <button disabled={mergeSelection.size < 2}
                      onClick={async () => {
                        const names = [...mergeSelection];
                        const into = names[names.length - 1];
                        const intoKey = groupMeta.get(into)?.key;
                        const fromKeys = names.slice(0, -1)
                          .map((n) => groupMeta.get(n)?.key).filter(Boolean);
                        if (!intoKey || !fromKeys.length) return;
                        try {
                          const r = await api.mergeCategories(jobId, fromKeys, intoKey);
                          setCatData((d) => d ? { ...d, collections: r.collections } : d);
                          const cats = await api.getCategories(jobId).catch(() => null);
                          if (cats) setCatData(cats);
                        } catch { /* backend already reports 422/404 to the console via fetch */ }
                        setMergeMode(false); setMergeSelection(new Set());
                      }}>
                      Merge into last picked
                    </button>
                  </span>
                </div>
              )}

              {smartGroups.length ? (
                <div className={s.statusList}>
                  {smartGroups.map(([name, n]) => {
                    const meta = groupMeta.get(name);
                    const avgConf = meta && meta.n ? Math.round((meta.sum / meta.n) * 100) : null;
                    return (
                      <div key={name} style={{ position: "relative" }}>
                        <button
                          className={`${s.groupItem} ${groupFilter === name ? s.deckOn : ""}`}
                          onClick={() => {
                            if (mergeMode) {
                              setMergeSelection((sel) => {
                                const next = new Set(sel);
                                next.has(name) ? next.delete(name) : next.add(name);
                                return next;
                              });
                              return;
                            }
                            setGroupFilter(groupFilter === name ? null : name);
                          }}>
                          {mergeMode
                            ? <input type="checkbox" className={s.groupCheck}
                                checked={mergeSelection.has(name)} readOnly />
                            : meta?.sample
                              ? <img className={s.groupThumb}
                                  src={api.framePreviewUrl(jobId, meta.sample, 60)}
                                  alt="" loading="lazy" />
                              : <span className={s.groupDot} />}
                          <span className={s.deckName}>{name}</span>
                          {avgConf != null && <span className={s.groupConf}>{avgConf}%</span>}
                          <span className={s.deckNum}>{n}</span>
                          {!mergeMode && (
                            <span className={`${s.groupMenuBtn} ${groupMenuFor === name ? s.groupMenuOpen : ""}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                setGroupMenuFor(groupMenuFor === name ? null : name);
                              }}>⋯</span>
                          )}
                        </button>
                        {groupMenuFor === name && (
                          <div className={s.groupMenuPop}>
                            <button onClick={() => {
                              setRenamingGroup([name, meta?.key]);
                              setGroupMenuFor(null);
                            }}>Rename…</button>
                            <button onClick={() => {
                              setMergeMode(true);
                              setMergeSelection(new Set([name]));
                              setGroupMenuFor(null);
                            }}>Merge…</button>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : (
                <button className={s.classifyBtn} disabled={classifyRunning}
                  onClick={async () => {
                    setClassifyRunning(true);
                    try { await api.startClassify(jobId); } catch { setClassifyRunning(false); }
                  }}>
                  {classifyRunning ? "Classifying…" : "Run AI classification"}
                </button>
              )}
            </div>
          )}

          {/* FOLDERS — the job's REAL folder structure, built from every frame's
              actual ingested path. No invented names, no hardcoded counts: a folder
              that holds no photos never appears, and every count is a live sum over
              `frames`. Clicking a row scopes the grid AND the status counts above.
              A catalog-sourced job is a NATIVE entry here, not a separate workflow —
              same tree, same rows, same click-to-scope — just its root reads "Lightroom
              Catalog" with a catalog glyph (IconCatalog, not a literal Lightroom logo)
              instead of "All photos" with a folder glyph, so the source is obvious at a
              glance without ever leaving this screen. */}
          <div className={s.dirSection}>
            <div className={s.dirHeader}>Folders</div>
            <div className={s.dirTree}>
              <DirRow node={dirTree} depth={0}
                label={catalogPath ? "Lightroom Catalog" : "All photos"}
                icon={catalogPath ? <IconCatalog width={13} height={13} /> : undefined}
                expanded={dirExpanded} onToggleExpand={toggleDirExpand}
                selectedPath={dirPath} onSelect={(p) => setDirPath(p)} />
            </div>
          </div>

          {/* The reviewed-% ring used to render here, directly under Folders. Reported
              three times as rendering oversized and overlapping the folder rows above
              it — every static check (compiled CSS, class-name hashing, JSX structure)
              came back correct, so rather than keep asking for a fourth screenshot to
              chase what may be a runtime/DPI-specific rendering issue I can't reproduce
              here, it's removed from this spot outright. Nothing is lost: the same
              reviewed count is already live in the top bar (`{folderReviewed} /
              {dirFrames.length} reviewed`, just above the grid) — this was a second,
              redundant copy of the same number. */}

          {/* the cull at a glance — one stacked bar of Selected · Extra · Rejected */}
          <div className={s.dist} title={`Selected ${counts.Selected} · Extra ${counts.Extra} · Rejected ${counts.Rejected}`}>
            <span className={s.dSelSeg} style={{ flexGrow: counts.Selected || 0 }} />
            <span className={s.dExtSeg} style={{ flexGrow: counts.Extra || 0 }} />
            <span className={s.dRejSeg} style={{ flexGrow: counts.Rejected || 0 }} />
          </div>

          {/* FILES THAT COULD NOT BE READ.
              Non-blocking on purpose: the cull succeeded for everything else and the
              photographer should be able to carry on. But the frames are NAMED, because
              "3 files failed" with no list is not something anyone can act on. Error is
              kept out of Rejected — Rejected is a judgement about a photograph, Error is
              a statement about the run. */}
          {!!errorFrames.length && (
            <div className={s.errPanel} role="status">
              <div className={s.errHead}>
                <span className={s.errDot} aria-hidden="true" />
                <span className={s.errTitle}>
                  {errorFrames.length} file{errorFrames.length === 1 ? "" : "s"} could not be read
                </span>
              </div>
              <p className={s.errLead}>
                These were not culled and no sidecar was written for them. Every other frame
                was judged normally.
              </p>
              <ul className={s.errList}>
                {errorFrames.slice(0, 12).map((e) => (
                  <li key={e.frame_id || e.basename} className={s.errRow}>
                    <span className={s.errName} title={e.path || e.basename}>{e.basename}</span>
                    <span className={s.errCode}>{e.reason_code}</span>
                    <span className={s.errStage}>{e.stage}</span>
                  </li>
                ))}
              </ul>
              {errorFrames.length > 12 && (
                <div className={s.errMore}>+{errorFrames.length - 12} more</div>
              )}
            </div>
          )}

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
          {/* CATALOG OVERVIEW — one thin strip, real numbers only, so the photographer
              always knows where they stand without hunting the sidebar for it. */}
          <div className={s.overview}>
            <span className={s.ovStat}><b>{dirFrames.length.toLocaleString()}</b> Photos</span>
            <span className={s.ovStat}><b className={s.ovNeutral}>{folderReviewed.toLocaleString()}</b> Reviewed</span>
            <span className={s.ovStat}><b className={s.ovSel}>{folderCounts.Selected}</b> Selected</span>
            <span className={s.ovStat}><b className={s.ovRej}>{folderCounts.Rejected}</b> Rejected</span>
            <span className={s.ovStat}><b className={s.ovExt}>{folderCounts.Extra}</b> Extra</span>
            <div className={s.ovBar}><div className={s.ovBarFill} style={{ width: `${folderDonePct}%` }} /></div>
            {/* AI Groups — compact and collapsed by default, exactly per spec: it must
                never dominate. Only rendered at all when there is something real to
                group, so it can't show as an empty shell on a job with no duplicates,
                blinks or blur. */}
            {aiGroups.length > 0 && (
              <button className={s.aiGroupsToggle} onClick={() => setShowAiGroups((v) => !v)}>
                AI Groups {showAiGroups ? "▾" : "▸"}
              </button>
            )}
          </div>
          {showAiGroups && aiGroups.length > 0 && (
            <div className={s.aiGroupsRow}>
              {aiGroups.map((g) => (
                <button key={g.key}
                  className={`${s.aiGroupChip} ${aiFacet === g.key ? s.aiGroupChipOn : ""}`}
                  onClick={() => setAiFacet(aiFacet === g.key ? null : g.key)}>
                  {g.label} <span className={s.aiGroupCount}>{g.count}</span>
                </button>
              ))}
            </div>
          )}
          {/* GRID — scan the whole shoot at once, mark straight from a tile.
              Live progress, IN the grid, not just in a modal that has to be open: a slim
              bar plus which tiles the analysis pass has actually reached so far — built
              from the real `progress.done` count against each frame's position in the
              job's OWN stored order (frames array), which is the order the backend
              analyzes in, independent of whatever sort the grid is currently showing. */}
          {culling && progress?.total > 0 && (
            <div className={s.gridProgress}>
              <div className={s.gridProgressBar}>
                <div className={s.gridProgressFill} style={{ width: `${pct}%` }} />
              </div>
              <span className={s.gridProgressLabel}>
                {progress.message || "Analyzing"} — {progress.done.toLocaleString()} / {progress.total.toLocaleString()} ({pct}%)
                {timing?.eta != null && pct < 100 ? ` · ${fmtDur(timing.eta)} left` : ""}
              </span>
            </div>
          )}
          {view.length ? (
            <>
              <div className={s.gridWrap} style={{ "--cols": [2, 3, 4, 6, 8][zoom - 1] }}>
                {visibleView.map((f) => (
                  <GridTile key={fid(f)} jobId={jobId} frame={f}
                    active={fid(f) === cur}
                    pending={culling && (frameOrderIndex.get(fid(f)) ?? 0) >= (progress?.done ?? 0)}
                    aiGroups={frameGroups.get(fid(f))}
                    onPick={() => setCur(fid(f))}
                    onView={() => setViewId(fid(f))}
                    onMark={(b) => markFrame(fid(f), b)} />
                ))}
              </div>
              {visibleView.length < view.length && (
                <button className={s.loadMore}
                  onClick={() => setPageSize((n) => n + Math.max(n, 144))}>
                  Show {Math.min(view.length - visibleView.length, Math.max(pageSize, 144)).toLocaleString()} more
                  {" "}({view.length - visibleView.length} remaining)
                </button>
              )}
            </>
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

        {/* RIGHT INSPECTOR — only when a photo is selected, and only real fields.
            No Dimensions (the Frame model doesn't carry width/height), no Face Quality
            or Composition scores (no per-frame signal distinct from the ranking that
            already drives Selected/Extra/Rejected) — an absent stat is omitted rather
            than shown as a guess. */}
        {curFrame && (
          <aside className={s.inspector}>
            <div className={s.inspHead}>
              <span className={s.inspTitle}>{curFrame.basename}</span>
              <button className={s.inspClose} onClick={() => setCur(null)} title="Close">×</button>
            </div>

            {/* A real, larger preview — the inspector used to be metadata text only, with
                no way to actually SEE the photo without opening the full-screen viewer.
                Click (or Space) opens that viewer; this is the "look at it right here"
                middle ground. */}
            <button className={s.inspPreview} onClick={() => setViewId(fid(curFrame))}
              title="Open full screen (Space)">
              <img src={api.framePreviewUrl(jobId, fid(curFrame), 640)} alt={curFrame.basename} />
            </button>

            <div className={s.inspSection}>
              <div className={s.dirHeader}>Image</div>
              <dl className={s.inspList}>
                {curFrame.capture_time && <><dt>Capture time</dt><dd>{curFrame.capture_time}</dd></>}
                {curFrame.camera && <><dt>Camera</dt><dd>{curFrame.camera}</dd></>}
                {curFrame.lens && <><dt>Lens</dt><dd>{curFrame.lens}</dd></>}
                {curFrame.iso != null && <><dt>ISO</dt><dd>{curFrame.iso}</dd></>}
                {curFrame.aperture != null && <><dt>Aperture</dt><dd>f/{curFrame.aperture}</dd></>}
                {curFrame.shutter && <><dt>Shutter</dt><dd>{curFrame.shutter}</dd></>}
              </dl>
            </div>

            <div className={s.inspSection}>
              <div className={s.dirHeader}>AI analysis</div>
              <dl className={s.inspList}>
                {curFrame.vision?.sharpness != null &&
                  <><dt>Sharpness</dt><dd>{Math.round(curFrame.vision.sharpness)}</dd></>}
                {curFrame.resolved_exposure != null &&
                  <><dt>Exposure</dt><dd>{curFrame.resolved_exposure > 0 ? "+" : ""}{curFrame.resolved_exposure.toFixed(2)} EV</dd></>}
                {curFrame.blink_flag != null &&
                  <><dt>Eyes</dt><dd className={curFrame.blink_flag ? s.inspBad : s.inspGood}>
                    {curFrame.blink_flag ? "Closed" : "Open"}</dd></>}
                {curFrame.focus_flag != null &&
                  <><dt>Focus</dt><dd className={curFrame.focus_flag ? s.inspBad : s.inspGood}>
                    {curFrame.focus_flag ? "Soft / motion" : "Sharp"}</dd></>}
                {/* This is the trained style/WB model's confidence in its predicted edit
                    for this photo (app/wb/resolver.py), not a culling-decision score —
                    labelled precisely so it can't be misread as the latter. */}
                {curFrame.confidence != null &&
                  <><dt>Edit model confidence</dt><dd>{Math.round(curFrame.confidence * 100)}%</dd></>}
              </dl>
              {!!jobId && (
                <CategoryChips jobId={jobId} basename={curFrame.basename}
                  catData={catData} setCatData={setCatData} groupMeta={groupMeta} />
              )}
            </div>

            <div className={s.inspSection}>
              <div className={s.dirHeader}>Cull status</div>
              {/* Large, unmistakable status controls — the verdict for THIS photo is the
                  single most consequential decision on this panel, so it gets full-width
                  labeled buttons instead of the grid tile's compact icon row. The current
                  state is a filled pill in its own colour; the other two stay outlined. */}
              <div className={s.cullStatusRow}>
                <button
                  className={`${s.cullStatusBtn} ${s.csSel} ${curFrame.bucket === "Selected" ? s.csOn : ""}`}
                  onClick={() => markFrame(fid(curFrame), "Selected")}>
                  <IconCheck width={14} height={14} /> Keep
                </button>
                <button
                  className={`${s.cullStatusBtn} ${s.csExt} ${curFrame.bucket === "Extra" ? s.csOn : ""}`}
                  onClick={() => markFrame(fid(curFrame), "Extra")}>
                  ◐ Extra
                </button>
                <button
                  className={`${s.cullStatusBtn} ${s.csRej} ${curFrame.bucket === "Rejected" ? s.csOn : ""}`}
                  onClick={() => markFrame(fid(curFrame), "Rejected")}>
                  ✕ Reject
                </button>
              </div>
              {!curFrame.bucket && <div className={s.cullStatusUnreviewed}>Unreviewed</div>}
              {curFrame.reason && <div className={s.inspReason}>{curFrame.reason}</div>}
            </div>
          </aside>
        )}
      </div>

      {/* ── bottom bar: a workspace strip, not a page footer — real counts only ── */}
      {view.length > 0 && (
        <div className={s.bottomBar}>
          <span className={s.bbLeft}>
            Showing 1–{visibleView.length.toLocaleString()} of {view.length.toLocaleString()}
          </span>
          <div className={s.bbDensity}>
            {[72, 144, 288].map((n) => (
              <button key={n}
                className={`${s.bbDensityBtn} ${pageSize === n ? s.bbDensityOn : ""}`}
                onClick={() => setPageSize(n)}>
                {n}
              </button>
            ))}
          </div>
          <div className={s.bbRight}>
            <div className={s.zoom}>
              <button onClick={() => setZoom((z) => Math.max(1, z - 1))} disabled={zoom <= 1}>−</button>
              <span>{["XL", "L", "M", "S", "XS"][zoom - 1]}</span>
              <button onClick={() => setZoom((z) => Math.min(5, z + 1))} disabled={zoom >= 5}>+</button>
            </div>
          </div>
        </div>
      )}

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

      {/* AI Classification settings — thresholds + Auto Classification ON/OFF (spec
          section 7). Built earlier but never reachable from any screen; this is that
          screen. Scoped to THIS job by default so a change here can't silently move
          every other project's thresholds. */}
      {showClassifySettings && (
        <div className={s.analysisOverlay} onMouseDown={(e) => e.target === e.currentTarget && setShowClassifySettings(false)}>
          <div className={s.groupMenuPop} style={{ position: "relative", margin: 0, width: 340, maxWidth: "90vw", padding: 16 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
              <b style={{ fontSize: 13 }}>AI Classification</b>
              <button className={s.groupIconBtn} onClick={() => setShowClassifySettings(false)}>✕</button>
            </div>
            <ClassificationSettings jobId={jobId} />
          </div>
        </div>
      )}

      {/* Rename a Smart Group for this job (spec section 10). Relabels every occurrence
          already on disk; never edits the shared taxonomy other projects use. */}
      {renamingGroup && (
        <div className={s.analysisOverlay} onMouseDown={(e) => e.target === e.currentTarget && setRenamingGroup(null)}>
          <div className={s.groupMenuPop} style={{ position: "relative", margin: 0, width: 320, maxWidth: "90vw", padding: 16 }}>
            <b style={{ fontSize: 13, display: "block", marginBottom: 10 }}>Rename "{renamingGroup[0]}"</b>
            <input className={s.searchInput} autoFocus defaultValue={renamingGroup[0]}
              onKeyDown={async (e) => {
                if (e.key !== "Enter") return;
                const name = e.currentTarget.value.trim();
                const [, key] = renamingGroup;
                if (!name || !key) { setRenamingGroup(null); return; }
                try {
                  const r = await api.renameCategory(jobId, key, name);
                  setCatData((d) => d ? { ...d, collections: r.collections } : d);
                  const cats = await api.getCategories(jobId).catch(() => null);
                  if (cats) setCatData(cats);
                } catch { /* rejected — the field stays open for another try */ return; }
                setRenamingGroup(null);
              }} />
            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 12 }}>
              <button className={s.mergeBarCancel} onClick={() => setRenamingGroup(null)}>Cancel</button>
            </div>
          </div>
        </div>
      )}

    </div>
  );
}

/** One row of the real directory tree. `label` overrides the display name for the
 * root row only (the tree's own root node is named after the job, which reads better
 * as "All photos" in the sidebar than as a folder). */
function DirRow({ node, depth, label, icon, expanded, onToggleExpand, selectedPath, onSelect }) {
  const kids = node.children || [];
  const isRoot = depth === 0;
  const isOpen = expanded.has(node.path);
  const isSelected = isRoot ? selectedPath == null : selectedPath === node.path;
  return (
    <div>
      <button
        className={`${s.dirRow} ${isSelected ? s.dirRowOn : ""}`}
        style={{ paddingLeft: 10 + depth * 14 }}
        onClick={() => onSelect(isRoot ? null : node.path)}
      >
        {kids.length ? (
          <span
            className={s.dirChev}
            onClick={(e) => { e.stopPropagation(); onToggleExpand(node.path); }}
          >
            {isOpen ? "▾" : "▸"}
          </span>
        ) : <span className={s.dirChevSpacer} />}
        {icon || <IconFolder width={13} height={13} />}
        <span className={s.dirName}>{label || node.name}</span>
        <span className={s.dirCount}>{(node.count || 0).toLocaleString()}</span>
      </button>
      {isOpen && kids.map((c) => (
        <DirRow key={c.path} node={c} depth={depth + 1}
          expanded={expanded} onToggleExpand={onToggleExpand}
          selectedPath={selectedPath} onSelect={onSelect} />
      ))}
    </div>
  );
}

/** One photo's category chips in the inspector — real labels, each removable, plus an
 * add control drawn from the taxonomy this job's classifier already produced (spec
 * sections 10-11). A correction is sent as the frame's COMPLETE desired key set, which
 * is exactly what the backend's /categories endpoint (apply_manual) expects: the axis
 * a correction touches is overridden wholesale, never patched key-by-key. */
function CategoryChips({ jobId, basename, catData, setCatData, groupMeta }) {
  const [adding, setAdding] = useState(false);
  const [busy, setBusy] = useState(false);
  const fc = catData?.frames?.find((f) => f.basename === basename);
  const cats = fc?.categories || [];
  const manualSet = new Set(fc?.manual || []);

  const commit = async (keys) => {
    setBusy(true);
    try {
      await api.correctFrameCategories(jobId, basename, keys);
      const fresh = await api.getCategories(jobId).catch(() => null);
      if (fresh) setCatData(fresh);
    } catch { /* the backend already validated; a stale UI here just won't update */ }
    setBusy(false);
  };

  // Adding starts from every key currently held (manual ones, or — for a frame with no
  // correction yet — the automatic ones), so one add doesn't silently drop the rest.
  const currentKeys = () => (manualSet.size ? [...manualSet] : cats.map((c) => c.key));

  if (!fc && !catData) return null;

  const options = [...groupMeta.entries()]
    .filter(([, m]) => m.key && !cats.some((c) => c.key === m.key))
    .sort((a, b) => a[0].localeCompare(b[0]));

  return (
    <div className={s.inspGroups}>
      {cats.map((c) => (
        <span key={c.key} className={s.inspGroupChip} title={`${Math.round((c.confidence || 0) * 100)}% confidence${c.source === "manual" ? " · manual" : ""}`}>
          {c.name}
          <button type="button" disabled={busy}
            onClick={() => commit(currentKeys().filter((k) => k !== c.key))}
            style={{ background: "none", border: "none", color: "inherit", marginLeft: 5, cursor: "pointer", padding: 0, opacity: 0.6 }}
            title="Remove this category">×</button>
        </span>
      ))}
      {adding ? (
        <select autoFocus disabled={busy} value=""
          onChange={(e) => { if (e.target.value) commit([...currentKeys(), e.target.value]); setAdding(false); }}
          onBlur={() => setAdding(false)}>
          <option value="">Add category…</option>
          {options.map(([name, m]) => <option key={m.key} value={m.key}>{name}</option>)}
        </select>
      ) : (
        <span className={s.inspGroupChip} style={{ cursor: "pointer", opacity: 0.7 }}
          onClick={() => setAdding(true)}>+ Add</span>
      )}
    </div>
  );
}

/** Grid tile — scan the whole shoot at once and mark without leaving the grid. */
function GridTile({ jobId, frame, active, pending, aiGroups, onPick, onView, onMark }) {
  const [err, setErr] = useState(false);
  const b = frame.bucket;
  const bcls = b === "Selected" ? s.gSel : b === "Extra" ? s.gExt : b === "Rejected" ? s.gRej : "";
  const primaryGroup = aiGroups && aiGroups.size ? [...aiGroups][0] : null;

  // Extract folder name from frame path for display
  const folderName = frame.raw_path ? frame.raw_path.split('/').slice(-2, -1)[0] : '';

  return (
    <div className={`${s.tile} ${bcls} ${active ? s.tileActive : ""} ${pending ? s.tilePending : ""}`}
      onClick={onPick} onDoubleClick={onView}
      title={frame.reason ? `${frame.bucket}: ${frame.reason}`
        : pending ? "Not analyzed yet" : frame.basename}>
    {err
      ? <div className={s.thumbPh}>{frame.basename}</div>
      : <img loading="lazy" src={api.framePreviewUrl(jobId, fid(frame), 300)}
          alt={frame.basename} onError={() => setErr(true)} />}
      {/* A photo the analysis pass hasn't swept over yet — real, from progress.done
          against this frame's position in the job's own stored order, not a guess at
          which exact photo is "currently" being read. */}
      {pending && <span className={s.tilePendingDot} title="Waiting to be analyzed" />}
      {/* AI classification badge — real Smart Groups output, never invented; shows the
          first (highest-confidence) group this frame actually earned. Suppressed while
          `pending` occupies the same corner, so the two indicators never overlap. */}
      {!pending && primaryGroup && (
        <span className={s.tileAI} title={aiGroups.size > 1 ? [...aiGroups].join(", ") : primaryGroup}>
          <span className={s.tileAIDot} />
          <span>{primaryGroup}{aiGroups.size > 1 ? ` +${aiGroups.size - 1}` : ""}</span>
        </span>
      )}
      {/* Small circular status dot — the verdict edge glow (via --verdict on .tile)
          already carries the colour; this exists so the state reads even in a dense
          grid where the glow is only a couple of pixels wide. No letter: a colour and
          a hover tooltip is enough, and it keeps the photo itself uncovered. */}
      {b && <span className={`${s.tileDot} ${b === "Selected" ? s.tSel : b === "Extra" ? s.tExt : s.tRej}`}
        title={b} />}
      {/* One minimal hover group: Keep / Extra / Reject / Zoom — nothing else appears
          on the tile while scanning, so the grid stays a contact sheet, not a toolbar. */}
      <div className={s.tileBar}>
        <button className={`${s.tileAct} ${s.tRejBtn} ${b === "Rejected" ? s.tileOn : ""}`}
          onClick={(e) => { e.stopPropagation(); onMark("Rejected"); }} title="Reject">✕</button>
        <button className={`${s.tileAct} ${s.tExtBtn} ${b === "Extra" ? s.tileOn : ""}`}
          onClick={(e) => { e.stopPropagation(); onMark("Extra"); }} title="Extra">◐</button>
        <button className={`${s.tileAct} ${s.tSelBtn} ${b === "Selected" ? s.tileOn : ""}`}
          onClick={(e) => { e.stopPropagation(); onMark("Selected"); }} title="Keep">✓</button>
        <button className={s.tileAct} onClick={(e) => { e.stopPropagation(); onView(); }}
          title="Zoom — open larger">⤢</button>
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
          : <img className={s.lbImg} src={api.framePreviewUrl(jobId, fid(frame), 800)}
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
