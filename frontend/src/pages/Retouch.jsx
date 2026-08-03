import React, { useCallback, useEffect, useRef, useState } from "react";
import k from "../theme/kit.module.css";
import s from "./Retouch.module.css";
import { api, dialogs, droppedPaths } from "../api.js";
import { IconUpload } from "../icons.jsx";
import RetouchEditor, { emptySliders, ALL_KEYS } from "../retouch/RetouchEditor.jsx";
import ExportDialog from "../retouch/ExportDialog.jsx";

const IMG_RE = /\.(jpe?g|png|tiff?)$/i;
const hasEdits = (sl) => ALL_KEYS.some((key) => (sl[key] || 0) > 0);

export default function Retouch() {
  const [files, setFiles] = useState([]);          // flat list of image paths
  const [sel, setSel] = useState(0);
  const [drag, setDrag] = useState(false);
  const [sliders, setSliders] = useState(emptySliders);
  const [subject, setSubject] = useState("All Subjects");
  const [showFace, setShowFace] = useState(false);
  const [preview, setPreview] = useState(null);    // object URL of the retouched render
  const [rendering, setRendering] = useState(false);
  const [before, setBefore] = useState(false);     // hold to compare
  const [debug, setDebug] = useState(false);       // F9 — flyaway detection overlay
  const [faces, setFaces] = useState(null);
  const [showExport, setShowExport] = useState(false);
  const [prog, setProg] = useState(null);
  const [msg, setMsg] = useState(null);
  const poll = useRef(null);
  const lastUrl = useRef(null);

  const cur = files[sel] || null;

  // --- add photos / folders ------------------------------------------------ //
  const addPaths = useCallback(async (paths) => {
    const out = [];
    for (const p of paths) {
      if (p.isDirectory) {
        try { const r = await api.retouchList(p.path); out.push(...r.files); } catch { /* ignore */ }
      } else if (IMG_RE.test(p.path)) out.push(p.path);
    }
    if (!out.length) { setMsg("Drop photos (JPEG/PNG/TIFF) or a folder."); return; }
    setMsg(null);
    setFiles((cur0) => {
      const seen = new Set(cur0);
      return [...cur0, ...out.filter((p) => !seen.has(p))];
    });
  }, []);

  function onDrop(e) { e.preventDefault(); setDrag(false); addPaths(droppedPaths(e)); }
  async function browse() {
    const f = await dialogs.selectFile([{ name: "Images", extensions: ["jpg", "jpeg", "png", "tif", "tiff"] }]);
    if (Array.isArray(f)) addPaths(f.map((p) => ({ path: p, isDirectory: false })));
    else if (f) addPaths([{ path: f, isDirectory: false }]);
  }
  async function browseFolder() { const f = await dialogs.selectFolder(); if (f) addPaths([{ path: f, isDirectory: true }]); }

  // --- live preview (debounced) ------------------------------------------- //
  useEffect(() => {
    if (!cur) return;
    let cancelled = false;
    if (!hasEdits(sliders)) { setPreview(null); return; }   // show original
    setRendering(true);
    const t = setTimeout(async () => {
      try {
        const url = await api.retouchPreviewLive(cur, sliders, 1500);
        if (cancelled) { URL.revokeObjectURL(url); return; }
        if (lastUrl.current) URL.revokeObjectURL(lastUrl.current);
        lastUrl.current = url; setPreview(url);
      } catch (e) { setMsg("Preview failed: " + (e?.message || e)); }
      finally { if (!cancelled) setRendering(false); }
    }, 350);
    return () => { cancelled = true; clearTimeout(t); };
  }, [cur, sliders]);

  // reset preview + fetch faces when the selected photo changes
  useEffect(() => {
    setPreview(null); setFaces(null);
    if (cur && showFace) api.retouchFaces(cur).then(setFaces).catch(() => {});
  }, [cur]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (cur && showFace && !faces) api.retouchFaces(cur).then(setFaces).catch(() => {});
  }, [showFace, cur, faces]);

  // --- export progress ----------------------------------------------------- //
  const tick = useCallback(() => { api.retouchRunProgress().then(setProg).catch(() => {}); }, []);
  useEffect(() => {
    const running = prog?.running;
    if (running && !poll.current) poll.current = setInterval(tick, 1000);
    else if (!running && poll.current) { clearInterval(poll.current); poll.current = null; }
    return () => { if (poll.current && !running) { clearInterval(poll.current); poll.current = null; } };
  }, [prog?.running, tick]);

  async function runExport(settings) {
    setShowExport(false);
    if (!files.length) { setMsg("Add photos first."); return; }
    try {
      const r = await api.retouchRunFolder({ ...settings, files, sliders });
      if (r.started === false && r.already_running) { setMsg("A run is already in progress."); return; }
      setProg({ running: true, done: 0, total: r.total, out_dir: r.out_dir }); tick();
    } catch (e) { setMsg("Could not start: " + (e?.message || e)); }
  }

  // F9 toggles the flyaway detection debug overlay
  useEffect(() => {
    const onKey = (e) => { if (e.key === "F9") { e.preventDefault(); setDebug((d) => !d); } };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const setSlider = (key, v) => setSliders((s0) => ({ ...s0, [key]: v }));
  const resetGroup = (g) => setSliders((s0) => { const n = { ...s0 }; g.keys.forEach(([key]) => (n[key] = 0)); return n; });
  const resetAll = () => setSliders(emptySliders());

  const pct = prog?.total ? Math.round((prog.done / prog.total) * 100) : 0;
  const finished = prog && !prog.running && prog.total > 0;
  const showingOriginal = before || !preview;
  const displaySrc = debug && cur
    ? api.retouchFlyawayDebugUrl(cur, sliders.flyaways || 60, 1500)
    : showingOriginal ? (cur ? api.retouchImageUrl(cur, 1500) : null) : preview;

  // --- empty state --------------------------------------------------------- //
  if (!files.length) {
    return (
      <div className={s.empty}>
        <div className={s.kicker}>AI RETOUCH · OFFLINE</div>
        <h1 className={s.title}>Natural retouching, every frame.</h1>
        <p className={s.sub}>Drag your photos in, dial each control per subject, compare before/after, and export — all local.</p>
        <div className={`${s.drop} ${drag ? s.dropOn : ""}`}
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)} onDrop={onDrop}>
          <div className={s.dropIcon}><IconUpload width={26} height={26} /></div>
          <div className={s.dropTitle}>Drag &amp; drop photos or a folder</div>
          <div className={s.dropSub}>JPEG · PNG · TIFF</div>
          <div className={s.dropActions}>
            <button className={s.browse} onClick={browse}>Choose photos…</button>
            <button className={s.browse} onClick={browseFolder}>Choose folder…</button>
          </div>
        </div>
        {msg && <div className={s.msg}>{msg}</div>}
      </div>
    );
  }

  // --- editor -------------------------------------------------------------- //
  return (
    <div className={s.editor}
      onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
      onDragLeave={() => setDrag(false)} onDrop={onDrop}>
      <div className={s.stage}>
        {/* preview */}
        <div className={s.viewport}>
          <div className={s.canvas}>
            {displaySrc && <img className={s.photo} src={displaySrc} alt="" draggable={false} />}
            {showFace && faces && (
              <FaceBoxes faces={faces} />
            )}
            {rendering && !before && !debug && <div className={s.spin}>rendering…</div>}
            {debug && <div className={s.debugPill}>FLYAWAY DEBUG · F9 · <span style={{ color: "#3cf05a" }}>hair</span> <span style={{ color: "#5c9cff" }}>zone</span> <span style={{ color: "#ff5555" }}>strands</span></div>}
          </div>
          <div className={s.stageBar}>
            <button className={`${s.toggle} ${before ? s.toggleBefore : ""}`}
              onClick={() => setBefore((v) => !v)} disabled={!preview}
              title="Switch between the original and the retouched result"
              role="switch" aria-checked={before}>
              <span className={s.toggleLabel}>Before</span>
              <span className={s.toggleTrack}><span className={s.toggleKnob} /></span>
              <span className={s.toggleLabel}>After</span>
            </button>
            <span className={s.fileName}>{cur ? base(cur) : ""} · {sel + 1}/{files.length}</span>
            <div className={s.stageRight}>
              <button className={s.ghost} onClick={resetAll}>Reset all</button>
              <button className={`${k.btn} ${k.btnGold} ${s.export}`} onClick={() => setShowExport(true)}
                disabled={prog?.running}>
                {prog?.running ? `Exporting ${prog.done}/${prog.total}` : `Export ${files.length}`}
              </button>
            </div>
          </div>
          {prog && prog.total > 0 && (
            <div className={s.progWrap}>
              <div className={s.progBar}><div className={s.progFill} style={{ width: `${pct}%` }} /></div>
              <span className={s.progMsg}>
                {prog.running ? `${prog.done}/${prog.total} · ${pct}%`
                  : finished ? `✓ ${prog.total} exported to ${shorten(prog.out_dir)}` : ""}
                {prog.error && <span className={s.err}> · {prog.error}</span>}
              </span>
            </div>
          )}
        </div>

        {/* editor panel */}
        <aside className={s.panelWrap}>
          <RetouchEditor
            sliders={sliders} onChange={setSlider} onResetGroup={resetGroup}
            onApplyPreset={setSliders}
            subject={subject} onSubject={setSubject}
            showFace={showFace} onShowFace={setShowFace} busy={false} />
        </aside>
      </div>

      {/* filmstrip */}
      <div className={s.strip}>
        {files.map((p, i) => (
          <button key={p} className={`${s.thumb} ${i === sel ? s.thumbOn : ""}`}
            onClick={() => setSel(i)} title={base(p)}>
            <img loading="lazy" src={api.retouchImageUrl(p, 180)} alt="" draggable={false} />
          </button>
        ))}
        <button className={s.thumbAdd} onClick={browse} title="Add photos">＋</button>
      </div>

      {msg && <div className={s.editorMsg}>{msg}</div>}
      {showExport && (
        <ExportDialog count={files.length} defaultDir={cur ? cur.split("/").slice(0, -1).join("/") : null}
          onExport={runExport} onClose={() => setShowExport(false)} />
      )}
    </div>
  );
}

function FaceBoxes({ faces }) {
  // draw boxes in the image's own coordinate space via a scaled SVG overlay
  return (
    <svg className={s.faceSvg} viewBox={`0 0 ${faces.width} ${faces.height}`} preserveAspectRatio="xMidYMid meet">
      {faces.faces.map((f, i) => (
        <rect key={i} x={f.x} y={f.y} width={f.w} height={f.h} className={s.faceRect} />
      ))}
    </svg>
  );
}

function base(p) { return p.split("/").pop(); }
function shorten(p) { if (!p) return ""; const a = p.split("/"); return a.length > 3 ? "…/" + a.slice(-2).join("/") : p; }
