import React, { useEffect, useMemo, useRef, useState, useCallback } from "react";
import k from "../theme/kit.module.css";
import s from "./CullingReview.module.css";
import { api, dialogs } from "../api.js";
import { IconArrowLeft, IconSliders, IconFilter, IconChevronDown, IconLayout, IconList, IconChevronRight, IconMinimize, IconClose, IconInfo, IconCheck, IconAlert, IconClock, IconSparkles, IconTimer, IconCheckCircle, IconAlertCircle } from "../icons.jsx";
import CullSettings, { loadCullSettings } from "../CullSettings.jsx";
import { bucketVars } from "../lib/bucketColors.js";
import { useTasks } from "../TaskManager.jsx";

const BUCKET_OF = { Keep: "Selected", Extra: "Extra", Reject: "Rejected" };

// A frame's IDENTITY. Never `basename`: a camera's counter wraps, so one catalog here has
// 3,029 duplicate basenames and a single job had 1,122 — selecting one photo and marking a
// different one. `uid` is derived from the full path server-side; the fallback is only for
// jobs saved before it existed. basename stays as the DISPLAY name.
const fid = (f) => (f && (f.uid || f.basename));
// "Error" is NOT "Unreviewed". Unreviewed means nobody has judged the frame yet;
// Error means the app could not read or score it, so there is nothing to judge.
const FILTERS = ["All", "Unreviewed", "Selected", "Extra", "Rejected", "Error"];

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
  const [sort, setSort] = useState("capture");
  const [viewId, setViewId] = useState(null);
  const [cur, setCur] = useState(null);
  const [zoom, setZoom] = useState(3);
  const [progress, setProgress] = useState(null);
  const [bulkMsg, setBulkMsg] = useState(null);
  const [jobError, setJobError] = useState(null);
  const [cullOpts, setCullOpts] = useState(loadCullSettings);
  const [showCullSettings, setShowCullSettings] = useState(false);
  const [running, setRunning] = useState(false);
  const [timing, setTiming] = useState(null);
  const [lastRun, setLastRun] = useState(null);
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

  const BUCKET_OF = { Keep: "Selected", Extra: "Extra", Reject: "Rejected" };

// A frame's IDENTITY. Never `basename`: a camera's counter wraps, so one catalog here has
// 3,029 duplicate basenames and a single job had 1,122 — selecting one photo and marking a
// different one. `uid` is derived from the full path server-side; the fallback is only for
// jobs saved before it existed. basename stays as the DISPLAY name.
const fid = (f) => (f && (f.uid || f.basename));
// "Error" is NOT "Unreviewed". Unreviewed means nobody has judged the frame yet;
// Error means the app could not read or score it, so there is nothing to judge.
const FILTERS = ["All", "Unreviewed", "Selected", "Extra", "Rejected", "Error"];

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
            {timing?.eta != null && pct < 100 ? ` · ${formatDuration(timing.eta)} left` : ""}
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
    <div className={s.overlay} onClick={onClose} role="dialog" aria-modal="true" aria-labelledby="analysis-title">
      <div className={s.modal} onClick={(e) => e.stopPropagation()} role="document">
        {/* Header */}
        <header className={s.header}>
          <div className={s.headerLeft}>
            <div className={s.titleArea}>
              <h1 id="analysis-title" className={s.title}>Analyzing Photos</h1>
              <p className={s.subtitle}>AI is analyzing and clustering your photos. This may take a few minutes.</p>
            </div>
          </div>
          <div className={s.headerRight}>
            <button
              className={s.iconBtnMinimize}
              onClick={(e) => { e.stopPropagation(); onMinimize(); }}
              onMouseEnter={() => setHoverMinimize(true)}
              onMouseLeave={() => setHoverMinimize(false)}
              title="Minimize"
              aria-label="Minimize analysis"
            >
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d="M15 3h6v6M9 3h-6v6M9 21v6M21 21v-6" /></svg>
              {hoverMinimize && <span className={s.tooltip}>Minimize</span>}
            </button>
            <button
              className={s.iconBtnClose}
              onClick={(e) => { e.stopPropagation(); onCancel(); }}
              onMouseEnter={() => setHoverCancel(true)}
              onMouseLeave={() => setHoverCancel(false)}
              title="Cancel analysis"
              aria-label="Cancel analysis"
            >
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d="M6 6l12 12M18 6L6 18" /></svg>
              {hoverCancel && <span className={s.tooltip}>Cancel</span>}
            </button>
          </div>
        </header>

        <div className={s.divider} />

        {/* Workflow Stepper */}
        <div className={s.stepper}>
          {stages.map((stage, i) => (
            <React.Fragment key={stage.id}>
              <div className={`${s.step} ${i < currentStage.stage ? s.stepDone : ""} ${i === currentStage.stage ? s.stepActive : ""}`}>
                <span className={s.stepDot} />
                <span className={s.stepLabel}>{stage.label}</span>
              </div>
              {i < stages.length - 1 && <span className={s.stepConnector} />}
            </React.Fragment>
          ))}
        </div>

        <div className={s.divider} />

        {/* Main Analysis Area - Horizontal Split */}
        <div className={s.mainArea}>
          {/* LEFT: Circular Progress */}
          <section className={s.progressSection} aria-label="Analysis progress">
            <div className={s.progressRingWrapper}>
              <svg viewBox="0 0 180 180" className={s.mainRingSvg} role="img" aria-label={`Progress: ${pct}%`}>
                <defs>
                  <linearGradient id="mainGrad" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stopColor="var(--accent)" />
                    <stop offset="100%" stopColor="color-mix(in oklab, var(--accent) 55%, #fff)" />
                  </linearGradient>
                </defs>
                <circle className={s.mainRingBg} cx="90" cy="90" r={R} />
                <circle className={s.mainRingFg} cx="90" cy="90" r={R}
                  strokeDasharray={indeterminate ? `${C * 0.28} ${C}` : C}
                  strokeDashoffset={indeterminate ? 0 : C * (1 - pct / 100)}
                  stroke="url(#mainGrad)" />
              </svg>
              <div className={s.progressCenter}>
                <div className={s.progressPct}>
                  {indeterminate ? (
                    <span className={s.progressDot} />
                  ) : (
                    <>
                      <span className={s.pctValue}>{pct}%</span>
                      <span className={s.pctLabel}>Completed</span>
                    </>
                  )}
                </div>
                {pct >= 100 && !indeterminate && (
                  <div className={s.checkmark} role="img" aria-label="Completed">
                    <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round">
                      <polyline points="20 6 9 17 4 12" />
                    </svg>
                  </div>
                )}
              </div>
            </div>

            {/* Current Stage Info */}
            <div className={s.stageInfo}>
              <div className={s.stageBadge} style={{ background: `color-mix(in oklab, var(--accent) 15%, var(--bg))`, borderColor: `color-mix(in oklab, var(--accent) 40%, transparent)` }}>
                <span className={s.stageBadgeDot} />
                <span>{currentStage.title}</span>
              </div>
              <p className={s.stageDescription}>{currentStage.desc}</p>
            </div>

            {/* Progress Bar & Meta */}
            <div className={s.progressBarWrapper}>
              <div className={s.progressBarTrack}>
                <div className={`${s.progressBarFill} ${indeterminate ? s.barIndeterminate : ""}`}
                  style={indeterminate ? undefined : { width: `${pct}%` }} />
              </div>
            </div>
            <div className={s.progressMeta}>
              <span>{progress?.total ? `${progress.done.toLocaleString()} / ${progress.total.toLocaleString()}` : "starting…"}</span>
              {timing?.eta != null && pct < 100 && <span className={s.eta}>· {formatDuration(timing.eta)} left</span>}
            </div>
          </section>

          {/* RIGHT: Details & Message */}
          <section className={s.detailsSection} aria-label="Analysis details">
            {/* Current Operation Message */}
            <div className={s.currentOperation}>
              <div className={s.operationIcon} style={{ background: "color-mix(in oklab, var(--accent) 15%, var(--bg))" }}>
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d="M12 3v1m0 16v1m9-9h-1m4 4h-1m-15.4-9.4l-.7.7m12.7-.7l-.7.7m0 11.3l.7.7M3.4 6.7l.7.7" /></svg>
              </div>
              <div className={s.operationText}>
                <h3 className={s.operationTitle}>{currentStage.title}</h3>
                <p className={s.operationDesc}>{currentStage.desc}</p>
              </div>
            </div>

            {/* Processing Stage Detail */}
            <div className={s.stageDetail}>
              {progress?.stage === "cull" && <span className={s.detailBadge}>Clustering lighting scenes</span>}
              {progress?.stage === "ingest" && <span className={s.detailBadge}>Preparing thumbnails</span>}
              {!progress?.stage && <span className={s.detailBadge}>Initializing</span>}
            </div>

            {/* Progress Count */}
            <div className={s.progressCount}>
              <span className={s.countValue}>
                {progress?.total ? `${progress.done.toLocaleString()} / ${progress.total.toLocaleString()}` : "—"}
              </span>
              <span className={s.countLabel}>photos processed</span>
            </div>

            {/* Error State */}
            {hasError && (
              <div className={s.errorPanel} role="alert">
                <div className={s.errorIcon}>
                  <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" /><line x1="12" y1="9" x2="12" y2="13" /><line x1="12" y1="17" x2="12.01" y2="17" /></svg>
                </div>
                <div className={s.errorContent}>
                  <h4 className={s.errorTitle}>Analysis Failed</h4>
                  <p className={s.errorMessage}>{errorMessage}</p>
                </div>
                <div className={s.errorActions}>
                  <button className={`${k.btn} ${k.btnGold}`} onClick={onRetry} disabled={writingCat}>
                    {writingCat ? "Retrying…" : "Retry Analysis"}
                  </button>
                  <button className={`${k.btn} ${k.btnGhost}`} onClick={onClose}>
                    Return to Culling
                  </button>
                </div>
              </div>
            )}

            {/* Success State */}
            {!hasError && pct >= 100 && !indeterminate && (
              <div className={s.successPanel}>
                <div className={s.successIcon}>
                  <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round"><polyline points="20 6 9 17 4 12" /></svg>
                </div>
                <h4 className={s.successTitle}>Analysis completed successfully!</h4>
                <p className={s.successDesc}>All photos have been analyzed and grouped.</p>
              </div>
            )}
          </section>
        </div>

        {/* Statistics Bar */}
        <div className={s.statsBar} role="region" aria-label="Analysis statistics">
          {statistics.map((stat, i) => (
            <div key={stat.key} className={s.statItem}>
              {i > 0 && <div className={s.statSeparator} />}
              <div className={s.statContent}>
                <div className={s.statIcon} style={{ background: `color-mix(in oklab, ${stat.color} 15%, var(--bg))`, color: stat.color }}>
                  {stat.icon}
                </div>
                <div className={s.statValueWrapper}>
                  <span className={s.statValue} style={{ color: stat.available ? "var(--text)" : "var(--text-faint)" }}>
                    {stat.available ? stat.value : "—"}
                  </span>
                  <span className={s.statLabel}>{stat.label}</span>
                </div>
              </div>
            </div>
          ))}
        </div>

        {/* Info Panel */}
        <div className={s.infoPanel}>
          <div className={s.infoIcon}>
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10" /><line x1="12" y1="16" x2="12" y2="12" /><line x1="12" y1="8" x2="12.01" y2="8" /></svg>
          </div>
          <div className={s.infoContent}>
            <strong className={s.infoTitle}>Great job! Your photos have been analyzed.</strong>
            <p className={s.infoDesc}>You can minimize this window and continue culling while analysis results are applied in the background.</p>
          </div>
        </div>

        <div className={s.footerDivider} />

        {/* Bottom Action Area */}
        <footer className={s.footer}>
          <div className={s.footerLeft}>
            <button
              className={s.minimizeBtn}
              onClick={onMinimize}
              disabled={!inProgress}
            >
              <div className={s.btnContent}>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d="M15 3h6v6M9 3h-6v6M9 21v6M21 21v-6" /></svg>
                <div className={s.btnText}>
                  <span className={s.btnLabel}>Minimize</span>
                  <span className={s.btnHint}>Continue culling while analysis runs in background</span>
                </div>
              </div>
            </button>
          </div>

          <div className={s.footerRight}>
            <button
              className={`${s.cancelBtn} ${inProgress ? "" : s.cancelDisabled}`}
              onClick={onCancel}
              disabled={!inProgress}
            >
              <div className={s.btnContent}>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10" /><line x1="15" y1="9" x2="9" y2="15" /><line x1="9" y1="9" x2="15" y2="15" /></svg>
                <div className={s.btnText}>
                  <span className={s.btnLabel}>Cancel</span>
                  <span className={s.btnHint}>Stop analysis and return to culling</span>
                </div>
              </div>
            </button>
          </div>
        </footer>
      </div>
    </div>
  );
}

function formatDuration(ms) {
  if (!ms || !isFinite(ms)) return "";
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60), r = s % 60;
  if (m < 60) return `${m}m ${String(r).padStart(2, "0")}s`;
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
}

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

  const counts = useMemo(() => {
    const c = { Selected: 0, Extra: 0, Rejected: 0, Error: 0, Unreviewed: 0 };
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
        if (!askedIngest && !job.running && job.frame_count === 0
            && job.state === "created") {
          askedIngest = true;
          try { await api.startIngest(jobId); } catch (e) {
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

          <div className={s.deckList}>
            {FILTERS.map((f) => {
              const n = f === "All" ? frames.length : counts[f] ?? 0;
              const tone = f === "Selected" ? s.dSel : f === "Extra" ? s.dExt
                : f === "Rejected" ? s.dRej : f === "Error" ? s.dErr : s.dNeutral;
              // Error is hidden until something actually failed — an always-visible
              // zero would imply the app expects to fail.
              if (f === "Error" && !n) return null;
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
