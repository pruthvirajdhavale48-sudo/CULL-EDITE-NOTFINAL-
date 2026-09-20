import { learnedEditSelection } from "../lib/learnerEditPrefs.js";
import { useAuthEmail } from "../auth/session.js";
import { isAdminEmail } from "../lib/licenseClient.js";
import React, { useEffect, useMemo, useRef, useState, useCallback } from "react";
import k from "../theme/kit.module.css";
import s from "./CatalogEdit.module.css";
import { api, dialogs } from "../api.js";
import { IconArrowLeft, IconChevron, IconFolder, IconImage } from "../icons.jsx";
import FiltersPanel from "../FiltersPanel.jsx";
import { useTasks, etaOf, fmtDur } from "../TaskManager.jsx";
import { useProgress } from "../lib/ProgressContext";

// Collect all descendant folder paths (inclusive) of a node.
function subtreePaths(node, out = []) {
  out.push(node.path);
  (node.children || []).forEach((c) => subtreePaths(c, out));
  return out;
}
// Folders that actually hold RAW files directly (what we run edits on).
function leafFolders(node, out = []) {
  if (node.direct > 0) out.push(node);
  (node.children || []).forEach((c) => leafFolders(c, out));
  return out;
}

/** What the LEARNER has contributed to each Trained-edits switch.
 *
 * Deliberately NOT the model's overall training history. This machine's model carries
 * 153,201 photos across 11 catalogs trained in-app before the Learner existed; showing that
 * here would credit the Learner with work it never did, and would read identically on all
 * three switches even when only one was ever pushed. Zero is the honest answer until a push
 * arrives, and it tells the photographer exactly what to do about it.
 */
function learnerTrainedLabel(link) {
  if (!link) return "checking…";
  const up = link.updating || {};
  if (up.running) return `updating from Learner push… ${Math.round(Number(up.pct) || 0)}%`;
  if (!link.installed) return "model not installed";
  const st = link.stats || {};
  const photos = Number(st.photos) || 0;
  if (!photos) return "no Learner data yet — push from CULL&EDIT Agent";
  const cats = Number(st.catalogs) || 0;
  const from = cats ? ` from ${cats} catalog${cats === 1 ? "" : "s"}` : "";
  const pushes = Number(st.pushes) || 0;
  const pushed = pushes ? ` · ${pushes} push${pushes === 1 ? "" : "es"}` : "";
  return `${photos.toLocaleString()} photos${from}${pushed}`;
}

export default function CatalogEdit({ root, tree, onBack, onReload }) {
  const { show: showProgress, hide: hideProgress, complete, updateProgress, updateStatus, updatePhotos, updateTime, config } = useProgress();
  const [expanded, setExpanded] = useState(() => new Set([tree.path]));
  const [selected, setSelected] = useState(() => new Set());
  const [presets, setPresets] = useState([]);
  // Catalog filters (star rating / label / flag / camera / file type). null = all photos.
  const [filters, setFilters] = useState(null);
  const [showFilters, setShowFilters] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  // We can write straight into the catalog only when the workspace IS a .lrcat.
  const isCatalog = /\.lrcat$/i.test(root || "");
  // What the INSTALLED model actually learned, read from its weights (not the manifest —
  // the manifest records what was asked for). A toggle looks identical whether the model
  // knows anything or not, which is how "I trained 62,225 photos" and "nothing changed"
  // can both be true and invisible.
  const [learnerLinks, setLearnerLinks] = useState(null);
  // Training counts are admin-only (cullandedit@gmail.com); everyone else sees just the switches.
  const isAdmin = isAdminEmail(useAuthEmail());
  const [learnerBusy, setLearnerBusy] = useState(null);
  const [learnerError, setLearnerError] = useState("");
  const refreshLearnerLinks = useCallback(() => {
    return api.learnerLinks().then(data => {
      setLearnerLinks(prev => {
        // Force new object reference to trigger re-render
        if (!prev) return data;
        // Deep compare to avoid unnecessary renders
        const prevStr = JSON.stringify(prev);
        const newStr = JSON.stringify(data);
        return prevStr === newStr ? prev : data;
      });
      setLearnerError("");
    }).catch(() => setLearnerError("Could not read local trained-model settings. Retry when the editing service is ready."));
  }, []);
  const [trained, setTrained] = useState(null);
  // LIVE trained data. The backend streams a snapshot as soon as this page opens and another
  // the moment a Learner push is installed (or a switch/progress changes), so counts, the
  // "installed" state and the ✓ trained tags update without reopening anything.
  useEffect(() => {
    refreshLearnerLinks();
    api.modelInfo().then(setTrained).catch(() => setTrained(null));
    let source = null;
    let live = false;                      // true while the stream is connected
    if (typeof EventSource !== "undefined") {
      source = new EventSource(api.learnerLinkEventsUrl());
      source.onopen = () => { live = true; };
      source.onerror = () => { live = false; };   // EventSource reconnects on its own (1 s)
      source.onmessage = event => {
        try {
          const snap = JSON.parse(event.data);
          if (snap.links) {
            setLearnerLinks(prev => (prev && JSON.stringify(prev) === JSON.stringify(snap.links)) ? prev : snap.links);
            setLearnerError("");
          }
          if (snap.model_info !== undefined) setTrained(snap.model_info);
        } catch { /* a malformed frame is ignored; the next one replaces it */ }
      };
    }
    // Fallback while the stream is down (e.g. an older backend without it): the old 15 s poll.
    const timer = setInterval(() => { if (!live) refreshLearnerLinks(); }, 15000);
    return () => { clearInterval(timer); if (source) source.close(); };
  }, [refreshLearnerLinks]);
  async function changeLearnerLink(scope, enabled) {
    setLearnerBusy(scope);
    try {
      const result = await api.setLearnerLink(scope, enabled);
      setLearnerLinks(current => ({ ...current, [scope]: result.link }));
      setLearnerError("");
    } catch (error) { setLearnerError("Could not save the trained-model switch: " + error.message); }
    finally { setLearnerBusy(null); }
  }

  const [prefs, setPrefs] = useState({
    aiProfile: true, profileId: "", colorProfile: "Adobe Standard", wb: true,
    wbWarmthIndoor: 0, wbWarmthOutdoor: 0, wbTint: 0, wbSkin: false, wbAdaptiveTint: false, exposure: true,
    cropping: true, cropStrength: "Aggressive", cropRatio: "Default", straighten: true, masking: false,
    maskIntent: "subject_brighten", maskIntensity: "medium", maskType: "radial",
    maskAuto: true, hideHistory: false,
    highlightRecovery: false,
    writeCatalog: true, catalogBackup: true,
  });
  const MASK_INTENTS = [
    { key: "subject_brighten", label: "Brighten Subject" },
    { key: "subject_pop", label: "Pop Subject" },
    { key: "background_darken", label: "Darken Background" },
    { key: "background_soften", label: "Soften Background" },
  ];
  const MASK_INTENSITIES = [
    { key: "subtle", label: "Subtle" },
    { key: "medium", label: "Medium" },
    { key: "strong", label: "Strong" },
  ];
  const MASK_TYPES = [
    { key: "auto_dark", label: "AI Detects Darkness" },
    { key: "subject", label: "Subject Mask" },
    { key: "brush", label: "Brush Mask" },
    { key: "radial", label: "Radial Mask" },
  ];
  const [models, setModels] = useState(null);
  const tasks = useTasks();
  const [myTask, setMyTask] = useState(null);   // id of the edit this screen started
  const [counting, setCounting] = useState(false);
  // The run itself lives in the global task manager, so it survives tab switches.
  const running = tasks.tasks.find((x) => x.id === myTask) || null;
  const showOverlay = running && !running.minimized;

  // Leaving this screen (switching to Culling, opening another catalog) must NOT lose a
  // running edit. Its overlay unmounts with the component, so drop it into the corner
  // dock instead — otherwise it would keep running but be invisible until it finished.
  const liveTask = useRef(null);
  useEffect(() => { liveTask.current = running && !running.finished ? running.id : null; },
            [running]);
  useEffect(() => () => { if (liveTask.current) tasks.minimize(liveTask.current); }, []);

  // Update progress modal from running task
  useEffect(() => {
    const task = tasks?.tasks?.find((x) => x.id === myTask);
    if (task && task.total && task.total > 0) {
      const pct = Math.round((task.done / task.total) * 100);
      updateProgress(pct);
      if (task.msg) {
        updateStatus(task.msg);
      }
      // Update photos processed and time remaining.
      //
      // task.done is a fractional VIRTUAL progress value (TaskManager blends multiple
      // stages/folders with weights — see its `show(...)` calls), not a literal photo
      // count; rounding it here is what stopped the modal showing "136.35 / 478"
      // (TaskManager's own dock view already rounds the same field: `Math.round(t.done)`
      // at TaskManager.jsx's task-row render).
      if (task.done !== undefined) {
        updatePhotos(Math.round(task.done), task.total);
      }
      // `task.eta` was never a real field — no code anywhere sets it, so this branch
      // never ran and the modal stayed on its initial "Calculating..." forever. The
      // actual ETA logic already exists (etaOf/fmtDur, the same functions TaskManager's
      // own dock view uses); reuse it here instead of a field that was never populated.
      const remaining = etaOf(task);
      updateTime(remaining != null ? `${fmtDur(remaining)} left` : "Calculating...");
    }
    // Mark as complete when the task finishes
    if (task && task.finished && !task.minimized) {
      const failed = !!(task.fatal || task.errors?.length);
      // Non-fatal: AI White Balance skipped some frames (originals offline, no camera
      // anchor) and truthfully kept their existing WB. Surfaced alongside "complete" so
      // it isn't mistaken for "WB was corrected" — appended, not swapped in, so a
      // successful edit still reads as successful.
      const warningText = !failed && task.warnings?.length ? task.warnings.join(" ") : "";
      complete({
        failed,
        statusText: failed ? task.errors.join("; ")
                   : warningText ? `✓ Edits complete — ⚠ ${warningText}`
                   : "✓ Edits complete",
        photosProcessed: task.catalogWritten || task.delivered || 0,
        totalPhotos: task.total,
        timeRemaining: "0s left",
        quality: "High quality",
      });
    }
  }, [tasks?.tasks, myTask, config?.totalPhotos, updateProgress, updateStatus, updatePhotos, updateTime, complete]);

  useEffect(() => { api.listPresets("user").then(setPresets).catch(() => setPresets([])); }, []);
  useEffect(() => { api.models().then(setModels).catch(() => setModels(null)); }, []);
  // AI Masking always works (classical subject fallback); models raise accuracy.
  const maskingHiRes = !!(models?.sam2?.available || models?.modnet?.available);

  const selectedPreset = presets.find((p) => p.id === prefs.profileId);
  const detectedProfile = selectedPreset?.color_profile || null;

  // Color Profile options = standard + any profile detected in imported presets.
  const colorOptions = [...new Set([
    "Adobe Standard", "Adobe Color", "Camera Neutral", "Camera Standard", "Camera Faithful",
    ...presets.map((p) => p.color_profile).filter(Boolean),
    prefs.colorProfile,
  ])];

  // When a profile with a baked-in camera profile is picked, auto-select it.
  function selectProfile(id) {
    const p = presets.find((x) => x.id === id);
    setPrefs((pr) => ({ ...pr, profileId: id, colorProfile: p?.color_profile || pr.colorProfile }));
  }

  const allLeaves = useMemo(() => leafFolders(tree), [tree]);
  const selectedLeaves = useMemo(
    () => allLeaves.filter((f) => selected.has(f.path)), [allLeaves, selected]);
  const rawSelectedCount = selectedLeaves.reduce((a, f) => a + f.direct, 0);
  // Photo-bearing folders the user ticked — the Filters panel counts only these.
  const selectedLeafPaths = useMemo(
    () => selectedLeaves.map((l) => l.path), [selectedLeaves]);

  // With Filters on, the folder totals are NOT what gets edited — only the photos
  // matching the filters are. Ask the catalog for the real number so the footer and
  // the Edit button never promise more than the run will actually touch.
  const [filteredCount, setFilteredCount] = useState(null);
  const leafKey = selectedLeafPaths.join("|");
  const filterKey = JSON.stringify(filters);
  useEffect(() => {
    if (!isCatalog || !filters) { setFilteredCount(null); return; }
    let dead = false;
    const folders = selectedLeafPaths.length ? selectedLeafPaths : allLeaves.map((l) => l.path);
    if (!folders.length) { setFilteredCount(null); return; }
    api.filterCount(root, folders, filters)
      .then((d) => { if (!dead) setFilteredCount(d.count); })
      .catch(() => { if (!dead) setFilteredCount(null); });
    return () => { dead = true; };
  }, [isCatalog, root, leafKey, filterKey, allLeaves]);

  // What the run will actually edit.
  const willEdit = filteredCount != null
    ? filteredCount
    : (rawSelectedCount || tree.count);
  const selectedCount = filteredCount != null ? filteredCount : rawSelectedCount;

  const toggleExpand = (p) => setExpanded((e) => { const n = new Set(e); n.has(p) ? n.delete(p) : n.add(p); return n; });

  const toggleSelect = useCallback((node) => {
    setSelected((sel) => {
      const n = new Set(sel);
      const paths = subtreePaths(node);
      const allOn = paths.every((p) => n.has(p));
      paths.forEach((p) => (allOn ? n.delete(p) : n.add(p)));
      return n;
    });
  }, []);

  const selectAll = () => {
    setSelected((sel) => {
      const all = subtreePaths(tree);
      const allOn = all.every((p) => sel.has(p));
      return allOn ? new Set() : new Set(all);
    });
  };

  /** Says whether the installed model learned this aspect, and from how many photos.
   *
   *  `aspect === null` means crop/straightening, which are NOT slider targets — they are
   *  geometric engines. They used to be flatly "built-in rules", and that was true until
   *  Train AI gained "Crop & Straightening". Now the engines take their tolerances (how
   *  far you rotate, how tight you crop) from your catalogs when a style has been learned,
   *  so the tag has to report BOTH states honestly rather than always claiming untrained. */
  function TrainedTag({ aspect }) {
    // "straighten" and "crop" are trained SEPARATELY, so each reports its own state —
    // a photographer who taught the model their straightening but not their cropping must
    // not see cropping claim to be learned.
    if (aspect === "straighten" || aspect === "crop") {
      const cs = trained?.crop_style;
      const learned = aspect === "straighten" ? cs?.has_straighten : cs?.has_crop;
      if (cs && learned) {
        const detail = aspect === "straighten"
          ? (cs.max_rotation != null ? ` · up to ${cs.max_rotation.toFixed(1)}°` : "")
          : (cs.median_keep != null ? ` · keeps ~${Math.round(cs.median_keep * 100)}%` : "");
        return (
          <span className={`${s.trainTag} ${s.trainOn}`}>
            ✓ learned from your catalogs · {Number(cs.n_with_crop).toLocaleString()} photos{detail}
          </span>
        );
      }
      const name = aspect === "straighten" ? "Straightening" : "Cropping";
      return <span className={s.trainTag}>built-in rules · train “{name}” to learn yours</span>;
    }
    if (aspect === null) {
      return <span className={s.trainTag}>built-in rules · not learned from your catalogs</span>;
    }
    if (!trained?.installed) return <span className={s.trainTag}>no model installed</span>;
    const ok = trained?.trained_aspects?.[aspect];
    const n = trained?.n_samples;
    return ok
      ? <span className={`${s.trainTag} ${s.trainOn}`}>
          ✓ trained{n ? ` · ${Number(n).toLocaleString()} photos` : ""}
        </span>
      : <span className={`${s.trainTag} ${s.trainOff}`}>not trained — your catalogs never moved it</span>;
  }

  async function runEdits() {
    const leaves = selectedLeaves.length ? selectedLeaves : allLeaves;
    if (!leaves.length) return;
    const use = learnedEditSelection(prefs, learnerLinks);
    const groups = ["tone", "presence", "color"];
    if (use.exposure) groups.push("exposure");
    if (use.wb) groups.push("wb");
    // Crop group is needed for EITHER feature — they're independent.
    if (prefs.cropping || prefs.straighten) groups.push("crop");
    const opts = {
      // AI Straightening is just on or off. Its thresholds are calibrated against real
      // galleries (backend/app/straighten/settings.py) — they aren't the photographer's
      // problem to tune, so nothing is sent and the backend uses its own defaults.
      straighten: prefs.straighten,
      // WB taste knobs — read at WB-resolve time (TaskManager passes `wb` to resolveWb),
      // separate from the delivery options. Independent warmth for indoor vs daylight.
      wb: {
        learned_scopes: use.learned,
        wb_warmth_indoor: prefs.wbWarmthIndoor,
        wb_warmth_outdoor: prefs.wbWarmthOutdoor,
        wb_tint: prefs.wbTint,
        wb_skin: prefs.wbSkin,
        adaptive_tint: prefs.wbAdaptiveTint,
      },
      highlight_recovery: prefs.highlightRecovery,
      crop_ratio: prefs.cropping ? prefs.cropRatio : "Default",
      crop_strength: prefs.cropStrength,
      preset_id: prefs.profileId || null,
      ai_profile: use.basic,
      color_profile: prefs.colorProfile,
      hide_history: prefs.hideHistory,
      masking: prefs.masking,
      mask_intent: prefs.maskIntent,
      mask_intensity: prefs.maskIntensity,
      mask_type: prefs.maskType,
      mask_auto: prefs.maskAuto,
      write_catalog: isCatalog && prefs.writeCatalog,
      catalog_path: isCatalog ? root : null,
      catalog_backup: prefs.catalogBackup,
    };

    // With Filters on, a folder's raw count is NOT what gets edited — only the
    // photos matching the filters are. Ask the catalog for the real per-folder
    // number so the bar reads "x / 3,206" and not "x / 6,941".
    let weights = leaves.map((l) => l.direct || 0);
    if (isCatalog && filters) {
      setCounting(true);
      try {
        weights = await Promise.all(leaves.map((l) =>
          api.filterCount(root, [l.path], filters)
            .then((d) => d.count)
            .catch(() => l.direct || 0)));
      } finally { setCounting(false); }
    }

    // Hand the run to the GLOBAL task manager: it lives above the router, so the
    // edit keeps going while you switch tabs, start a cull, or edit another shoot.
    // Name the task after the SHOOT, not "4 folders" — the deepest folder every
    // selected leaf shares (e.g. "06 / 06 Pak & Aman Hindu"), so the dock card says
    // something the photographer recognises.
    const label = (() => {
      if (leaves.length === 1) return leaves[0].name;
      const segs = leaves.map((l) => l.path.split("/").filter(Boolean));
      let i = 0;
      while (segs.every((s) => s[i] && s[i] === segs[0][i])) i++;
      const shared = segs[0][i - 1];
      return shared ? `${shared} · ${leaves.length} folders` : `${leaves.length} folders`;
    })();

    // Show the new progress modal
    showProgress({
      progress: 0,
      statusText: `Editing ${label}...`,
      photosProcessed: 0,
      totalPhotos: willEdit,
      timeRemaining: "Calculating...",
      quality: "High quality",
      catalogPath: root,
    });

    // Returns the id right away; the run itself continues in the task manager.
    const tid = tasks.startEdit({
      leaves, weights, groups, opts, filters, root, isCatalog, label,
    });
    setMyTask(tid);
  }

  const rootAllSelected = subtreePaths(tree).every((p) => selected.has(p)) && selected.size > 0;

  return (
    <div className={s.wrap}>
      <div className={s.bar}>
        <button className={k.crumbLink} onClick={onBack}><IconArrowLeft width={16} height={16} /> Back</button>
        <span className={k.crumbSep}>·</span>
        <span className={k.crumbActive}>Edit — {tree.name}</span>
        {/* Open ANOTHER catalog to edit at the same time. Any edit already running keeps
            going in the background (the dock), so you can stack several catalogs. */}
        <button className={`${k.btn} ${k.btnGhost} ${s.anotherBtn}`} onClick={onBack}>
          + Edit another catalog</button>
      </div>

      <div className={s.body}>
        {/* LEFT: catalog tree */}
        <div className={s.left}>
          <div className={s.leftHead}>
            <div className={s.leftTitle}>Your Folders</div>
            <button className={s.refresh} disabled={refreshing}
              onClick={async () => {
                setRefreshing(true);
                try { await onReload(); } finally { setRefreshing(false); }
              }}>
              {refreshing ? "Refreshing…" : "↻ Refresh"}
            </button>
          </div>
          <div className={s.selectAll}>
            <span className={s.selAllLeft}>
              <label className={s.selAllTick} onClick={selectAll}>
                <span className={`${s.check} ${rootAllSelected ? s.checkOn : selected.size ? s.checkPartial : ""}`}>
                  {rootAllSelected ? "✓" : ""}
                </span>
                Select All
              </label>
              {/* Filters sits right next to Select All (star rating / label / flag / camera). */}
              {isCatalog && (
                <button className={`${s.filterBtn} ${filters ? s.filterBtnOn : ""}`}
                  onClick={() => setShowFilters(true)}
                  title="Filter by star rating, colour label, flag or camera">
                  ⛃ Filters{filters ? ` · ${Object.values(filters).reduce((n, a) => n + a.length, 0)}` : ""}
                </button>
              )}
            </span>
            <span className={s.totalCount}>{tree.count.toLocaleString()} photos</span>
          </div>

          {filters && (
            <div className={s.filterChips}>
              {Object.entries(filters).map(([key, vals]) => (
                <span key={key} className={s.chip}>
                  {key}: {vals.map((v) => (key === "ratings" ? `${v}★` : v)).join(", ")}
                </span>
              ))}
              <button className={s.chipClear} onClick={() => setFilters(null)}>Clear</button>
            </div>
          )}

          {showFilters && (
            <FiltersPanel catalogPath={root} folders={selectedLeafPaths} value={filters}
              onApply={setFilters} onClose={() => setShowFilters(false)} />
          )}
          <div className={s.tree}>
            {tree.children?.length ? tree.children.map((c) => (
              <TreeNode key={c.path} node={c} depth={0} expanded={expanded} selected={selected}
                onToggleExpand={toggleExpand} onToggleSelect={toggleSelect} />
            )) : <div className={s.empty}>No image folders found here.</div>}
          </div>
        </div>

        {/* RIGHT: edit preferences */}
        <div className={s.right}>
          <div className={s.rTitle}>Edit Preferences</div>

          <div className={s.learnerPanel}>
            <div className={s.fieldLabel} style={{display: 'flex', alignItems: 'center', justifyContent: 'space-between'}}>
              <span>Trained edits</span>
              <button 
                type="button" 
                onClick={refreshLearnerLinks}
                disabled={learnerBusy}
                style={{fontSize: 11, padding: '2px 8px', opacity: 0.7}}
                title="Refresh trained data counts"
              >
                ↻ Refresh
              </button>
            </div>
            {[["white_balance", "White Balance"], ["exposure", "Exposure"], ["basic", "Basic Settings"]].map(([scope, label]) => (
              <div className={s.toggleRow} key={scope}>
                <span className={s.toggleLabel} id={`learner-${scope}`}>{label}
                  {isAdmin && <small className={s.profileHint}> — {learnerTrainedLabel(learnerLinks?.[scope])}</small>}
                </span>
                <Toggle on={!!learnerLinks?.[scope]?.enabled}
                  labelId={`learner-${scope}`}
                  disabled={!learnerLinks || learnerBusy === scope}
                  onChange={value => changeLearnerLink(scope, value)} />
              </div>
            ))}
            <div className={s.profileHint}>Apply your learned edits to each photo. White balance keeps each camera’s own reference; exposure is checked with the final tone settings to protect faces and highlights. Training is stored in CULL&EDIT, so Learner can stay closed. These switches are independent of the AI controls below.</div>
            {learnerError && <div role="status" className={s.profileHint}>
              {learnerError} <button type="button" onClick={refreshLearnerLinks}>Retry</button>
            </div>}
          </div>


          <div className={s.field}>
            <div className={s.toggleRow}>
              <span className={s.toggleLabel}>AI Profile</span>
              <Toggle on={prefs.aiProfile} onChange={(v) => setPrefs({ ...prefs, aiProfile: v })} />
            </div>
            <TrainedTag aspect="profile" />
            {/* Optional preset — pick one for its Look/profile; with AI Profile on,
                the AI's learned adjustments layer on top. */}
            <div className={s.fieldLabel} style={{ marginTop: 12 }}>Preset</div>
            <div className={s.selectWrap} style={{ marginTop: 6 }}>
              <select className={s.select} value={prefs.profileId}
                onChange={(e) => selectProfile(e.target.value)}>
                <option value="">{prefs.aiProfile ? "No preset — pure AI look" : "Select a preset…"}</option>
                {presets.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
              </select>
              <span className={s.chev}><IconChevron width={16} height={16} /></span>
            </div>
          </div>

          <div className={s.field}>
            <div className={s.fieldLabel}>Color Profile</div>
            <div className={s.selectWrap}>
              <select className={s.select} value={prefs.colorProfile}
                onChange={(e) => setPrefs({ ...prefs, colorProfile: e.target.value })}>
                {colorOptions.map((c) => <option key={c}>{c}</option>)}
              </select>
              <span className={s.chev}><IconChevron width={16} height={16} /></span>
            </div>
            {!prefs.aiProfile && !detectedProfile && (
              <div className={s.profileHint}>This preset has no embedded camera profile — using your selection above.</div>
            )}
            {detectedProfile && (
              <div className={s.profileHintOk}>Detected from preset: {detectedProfile}</div>
            )}
          </div>

          <div className={s.field}>
            <div className={s.toggleRow}>
              <span className={s.toggleLabel}>AI White Balance</span>
              <Toggle on={prefs.wb} onChange={(v) => setPrefs({ ...prefs, wb: v })} />
            </div>
            <TrainedTag aspect="wb" />
            {prefs.wb && (
              <div className={s.subPanel}>
                {/* WB is set to each photo's true neutral. These two knobs are TASTE: warm
                    or cool indoor and outdoor light INDEPENDENTLY. Each photo is sorted
                    into indoor (warm light) or outdoor (daylight) by its own measured
                    colour temperature, so warming the reception never touches the ceremony. */}
                {[["wbWarmthIndoor", "Indoor warmth", "warm-lit photos"],
                  ["wbWarmthOutdoor", "Outdoor warmth", "daylight photos"]].map(([key, label]) => (
                  <div className={s.sliderRow} key={key}>
                    <label>
                      {label}
                      <span className={s.sliderVal}>
                        {prefs[key] === 0 ? "Neutral"
                          : prefs[key] > 0 ? `+${prefs[key]} warm` : `${prefs[key]} cool`}
                      </span>
                    </label>
                    <input type="range" min="-100" max="100" step="10"
                      value={prefs[key]}
                      onChange={(e) => setPrefs({ ...prefs, [key]: +e.target.value })} />
                  </div>
                ))}
                {/* TINT taste dial (green <-> magenta), applied on top of each photo's
                    measured neutral tint — for when the whole shoot wants a touch more
                    magenta or green. */}
                <div className={s.sliderRow}>
                  <label>
                    Tint
                    <span className={s.sliderVal}>
                      {prefs.wbTint === 0 ? "Neutral"
                        : prefs.wbTint > 0 ? `+${prefs.wbTint} magenta` : `${prefs.wbTint} green`}
                    </span>
                  </label>
                  <input type="range" min="-100" max="100" step="10"
                    className={s.tintTrack}
                    value={prefs.wbTint}
                    onChange={(e) => setPrefs({ ...prefs, wbTint: +e.target.value })} />
                </div>
                <div className={s.sliderHint}>
                  White balance is set to the true neutral of each photo. Warm or cool indoor
                  and outdoor light on their own, and add a touch of magenta or green with
                  Tint — leave all three at Neutral for pure measured WB.
                </div>
                <div className={s.toggleRow} style={{ marginTop: 6, marginBottom: 0 }}>
                  <span className={s.toggleLabel} style={{ fontSize: 12.5 }}>Neutralize skin tones</span>
                  <Toggle on={prefs.wbSkin} onChange={(v) => setPrefs({ ...prefs, wbSkin: v })} />
                </div>
                <div className={s.sliderHint} style={{ marginTop: 6 }}>
                  Reads each face and gently pulls a clearly blue or orange skin tone back
                  toward natural (small, capped). Best on mixed indoor light; leave off if
                  you prefer a cool or warm look.
                </div>
                <div className={s.toggleRow} style={{ marginTop: 6, marginBottom: 0 }}>
                  <span className={s.toggleLabel} style={{ fontSize: 12.5 }}>Adaptive per-photo tint</span>
                  <Toggle on={prefs.wbAdaptiveTint}
                    onChange={(v) => setPrefs({ ...prefs, wbAdaptiveTint: v })} />
                </div>
                <div className={s.sliderHint} style={{ marginTop: 6 }}>
                  Keeps one consistent tint per scene (best for galleries), but lets a photo
                  keep its own tint when it clearly needs one — flash, LED stage light, mixed
                  light or a sunset. Off = fully scene-consistent.
                </div>
              </div>
            )}
          </div>

          <div className={s.field}>
            <div className={s.toggleRow}>
              <span className={s.toggleLabel}>AI Exposure</span>
              <Toggle on={prefs.exposure} onChange={(v) => setPrefs({ ...prefs, exposure: v })} />
            </div>
            <TrainedTag aspect="exposure" />
          </div>

          <div className={s.field}>
            <div className={s.toggleRow}>
              <span className={s.toggleLabel}>AI Cropping</span>
              <Toggle on={prefs.cropping} onChange={(v) => setPrefs({ ...prefs, cropping: v })} />
            </div>
            <TrainedTag aspect="crop" />
            {prefs.cropping && (
              <div className={s.twoSelect}>
                <div className={s.selectWrap}>
                  <select className={s.select} value={prefs.cropStrength}
                    onChange={(e) => setPrefs({ ...prefs, cropStrength: e.target.value })}>
                    {["Subtle", "Balanced", "Aggressive"].map((c) => <option key={c}>{c}</option>)}
                  </select>
                  <span className={s.chev}><IconChevron width={14} height={14} /></span>
                </div>
                <div className={s.selectWrap}>
                  <select className={s.select} value={prefs.cropRatio}
                    onChange={(e) => setPrefs({ ...prefs, cropRatio: e.target.value })}>
                    {["Default", "Original", "1:1", "4:5", "16:9"].map((c) => <option key={c}>{c}</option>)}
                  </select>
                  <span className={s.chev}><IconChevron width={14} height={14} /></span>
                </div>
              </div>
            )}
          </div>

          <div className={s.field}>
            <div className={s.toggleRow}>
              <span className={s.toggleLabel}>AI Straightening</span>
              <Toggle on={prefs.straighten}
                onChange={(v) => setPrefs({ ...prefs, straighten: v })} />
            </div>
            <TrainedTag aspect="straighten" />
            <div className={s.toggleRow}>
              <span className={s.toggleLabel}>AI Highlight Recovery</span>
              <Toggle on={prefs.highlightRecovery}
                onChange={(v) => setPrefs({ ...prefs, highlightRecovery: v })} />
            </div>
            <div className={s.toggleRow}>
              <span className={s.toggleLabel}>
                AI Masking
                {/* Only surface the caveat that a catalog mask is a radial gradient
                    (not a true cut-out). The model name is internal — never shown. */}
                {prefs.masking && !maskingHiRes && (
                  <span className={s.reqModel} title="Catalog masks are radial gradients placed on the detected subject. A true cut-out mask can only be made inside Lightroom.">
                    radial mask
                  </span>
                )}
              </span>
              <Toggle on={prefs.masking} onChange={(v) => setPrefs({ ...prefs, masking: v })} />
            </div>
            {prefs.masking && (
              <>
                <div className={s.selectWrap} style={{ marginTop: 10 }}>
                  <select className={s.select} value={prefs.maskType}
                    onChange={(e) => setPrefs({ ...prefs, maskType: e.target.value })}>
                    {MASK_TYPES.map((m) => <option key={m.key} value={m.key}>{m.label}</option>)}
                  </select>
                  <span className={s.chev}><IconChevron width={16} height={16} /></span>
                </div>
                {prefs.maskType === "subject" && (
                  <div className={s.profileHint} style={{ marginTop: 6 }}>
                    Writes an AI subject mask; Lightroom builds the exact cut-out on open
                    (or via Masking ▸ Update AI Settings).
                  </div>
                )}
                {prefs.maskType === "auto_dark" ? (
                  <div className={s.profileHint} style={{ marginTop: 6 }}>
                    Fully automatic — the AI detects dark or backlit subjects and brightens
                    only those, skipping well-exposed photos. Choose the strength below.
                  </div>
                ) : (
                  <div className={s.selectWrap} style={{ marginTop: 8 }}>
                    <select className={s.select} value={prefs.maskIntent}
                      onChange={(e) => setPrefs({ ...prefs, maskIntent: e.target.value })}>
                      {MASK_INTENTS.map((m) => <option key={m.key} value={m.key}>{m.label}</option>)}
                    </select>
                    <span className={s.chev}><IconChevron width={16} height={16} /></span>
                  </div>
                )}
                <div className={s.selectWrap} style={{ marginTop: 8 }}>
                  <select className={s.select} value={prefs.maskIntensity}
                    onChange={(e) => setPrefs({ ...prefs, maskIntensity: e.target.value })}>
                    {MASK_INTENSITIES.map((m) => (
                      <option key={m.key} value={m.key}>Intensity · {m.label}</option>
                    ))}
                  </select>
                  <span className={s.chev}><IconChevron width={16} height={16} /></span>
                </div>
                {prefs.maskType !== "auto_dark" && (
                  <>
                    <div className={s.toggleRow} style={{ marginTop: 10 }}>
                      <span className={s.toggleLabel} style={{ fontSize: 13, opacity: 0.85 }}>
                        Only when needed
                      </span>
                      <Toggle on={prefs.maskAuto}
                        onChange={(v) => setPrefs({ ...prefs, maskAuto: v })} />
                    </div>
                    <div className={s.profileHint}>
                      {prefs.maskAuto
                        ? "Masks only photos that need it — e.g. brightens the subject only when it’s dark or backlit."
                        : "Masks every photo, regardless of how the subject is already exposed."}
                    </div>
                  </>
                )}
              </>
            )}
          </div>

          <div className={s.field}>
            <div className={s.toggleRow}>
              <span className={s.toggleLabel}>Hide Edit History</span>
              <Toggle on={prefs.hideHistory} onChange={(v) => setPrefs({ ...prefs, hideHistory: v })} />
            </div>
          </div>

          {/* Writing into the catalog + backup happen automatically in the
              background when editing a .lrcat — no toggles shown. */}
        </div>
      </div>

      <div className={s.footer}>
        <div className={s.footInfo}>
          <b>{willEdit.toLocaleString()}</b> photos selected
          {filteredCount != null && rawSelectedCount > 0 && (
            <span className={s.footFiltered}>
              filtered from {rawSelectedCount.toLocaleString()}
            </span>
          )}
          {rawSelectedCount === 0 && filteredCount == null && " · nothing selected edits all"}
        </div>
        <button className={`${k.btn} ${k.btnGold}`} onClick={runEdits}
          disabled={(running && !running.finished) || counting || willEdit === 0}>
          {running ? "Editing…" : `Edit ${willEdit.toLocaleString()} Photos`}
        </button>
      </div>
    </div>
  );
}

function TreeNode({ node, depth, expanded, selected, onToggleExpand, onToggleSelect }) {
  const isOpen = expanded.has(node.path);
  const hasKids = node.children && node.children.length > 0;
  const paths = subtreePaths(node);
  const allSel = paths.every((p) => selected.has(p));
  const someSel = !allSel && paths.some((p) => selected.has(p));

  return (
    <div className={s.node}>
      <div className={s.row} style={{ paddingLeft: 10 + depth * 16 }}>
        {hasKids
          ? <span className={`${s.caret} ${isOpen ? s.caretOpen : ""}`} onClick={() => onToggleExpand(node.path)}>
              <IconChevron width={14} height={14} />
            </span>
          : <span className={s.caretSpace} />}
        <span className={`${s.check} ${allSel ? s.checkOn : someSel ? s.checkPartial : ""}`}
          onClick={() => onToggleSelect(node)}>{allSel ? "✓" : ""}</span>
        <span className={s.folderIco}><IconFolder width={15} height={15} /></span>
        <span className={s.name} onClick={() => hasKids && onToggleExpand(node.path)}>{node.name}</span>
        <span className={s.count}>{node.count.toLocaleString()}</span>
      </div>
      {isOpen && hasKids && node.children.map((c) => (
        <TreeNode key={c.path} node={c} depth={depth + 1} expanded={expanded} selected={selected}
          onToggleExpand={onToggleExpand} onToggleSelect={onToggleSelect} />
      ))}
    </div>
  );
}

function Toggle({ on, disabled, onChange, labelId }) {
  return (
    <label className={k.switch} style={disabled ? { opacity: 0.4 } : undefined}>
      <input type="checkbox" checked={on} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span className={k.slider} />
    </label>
  );
}
