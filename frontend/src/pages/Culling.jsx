import React, { useState, useEffect, useMemo } from "react";
import k from "../theme/kit.module.css";
import s from "./Culling.module.css";
import { api, dialogs, droppedPath, parentDir } from "../api.js";
import { buildTreeFromFolders, leafFolders, subtreePaths } from "../lib/folderTree.js";
import { IconFolder, IconCatalog, IconClose, IconChevron, IconImage } from "../icons.jsx";
import CullingReview from "./CullingReview.jsx";
import FiltersPanel from "../FiltersPanel.jsx";
import { GENRES, GENRE_HINT, loadCullSettings, saveCullSettings } from "../CullSettings.jsx";
import Dropdown from "../Dropdown.jsx";
import { COLORS, LABEL_NAMES, DEFAULT_LABELS } from "../lib/bucketColors.js";

const LS_KEY = "cullandedit.activeJob";

export default function Culling() {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(() => {
    try { return JSON.parse(localStorage.getItem(LS_KEY) || "null"); } catch { return null; }
  });

  useEffect(() => {
    if (active) localStorage.setItem(LS_KEY, JSON.stringify(active));
    else localStorage.removeItem(LS_KEY);
  }, [active]);

  if (active) {
    return <CullingReview jobId={active.id} jobName={active.name} onBack={() => setActive(null)} />;
  }

  return (
    <div className={s.wrap}>
      <div className={k.pageHead}>
        <div className={k.pageHeadMain}>
          <div className={k.kicker}>Step One · Select</div>
          <h2 className={k.h2}>Culling</h2>
          <div className={k.rule} />
          <p className={k.lead}>
            Import a shoot and review it frame-by-frame — Selected, Extra, and Rejected.
          </p>
        </div>
        <div className={k.pageHeadActions}>
          <button className={`${k.btn} ${k.btnGold}`} onClick={() => setOpen(true)}>Import Photos</button>
        </div>
      </div>

      <div className={s.empty}>
        <div>
          <div className={s.emptyIcon}><IconImage width={30} height={30} /></div>
          <div className={s.emptyTitle}>No shoot imported yet</div>
          <div className={s.emptyText}>Import a folder of RAW/JPEG files to begin culling. Sidecars are written before Lightroom import.</div>
          <button className={`${k.btn} ${k.btnGold}`} onClick={() => setOpen(true)}>Import Photos</button>
        </div>
      </div>

      {open && <ImportModal onClose={() => setOpen(false)}
        onDone={(job) => { setActive(job); setOpen(false); }} />}
    </div>
  );
}

function ImportModal({ onClose, onDone }) {
  const [source, setSource] = useState("folder");
  const [name, setName] = useState("");
  // Asked HERE, at import, rather than after the wait: it's a property of the shoot
  // you're bringing in, and it decides whether whole genres survive the cull at all
  // (the wedding gate rejects a 98%-black night sky as "Exposure destroyed").
  //
  // Starts NULL — deliberately not seeded from last time. A silent default is the one
  // failure mode that costs a whole shoot: the app would quietly cull an astro set with
  // wedding rules and reject all of it, and nothing on screen would have said so. One
  // click is cheap; a wrong assumption is not. The import is gated on this below.
  const [genre, setGenre] = useState(null);
  const [genreErr, setGenreErr] = useState(false);
  const [folder, setFolder] = useState("");
  // Catalog folders can be culled TOGETHER: a shoot split across card folders
  // (100EOSR6, 101EOSR6, ...) is one session, and culling them one at a time ranks each
  // card against itself instead of the whole shoot. `folder` is the primary (names the
  // session); `extraFolders` ride along and are unioned at ingest.
  const [extraFolders, setExtraFolders] = useState([]);
  const [catTree, setCatTree] = useState(null);
  const [expanded, setExpanded] = useState(() => new Set());
  const [labels, setLabels] = useState(DEFAULT_LABELS);
  const [exact, setExact] = useState(false);
  const [cap, setCap] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  // Catalog source: the .lrcat + the folder inside it we actually cull.
  const [catalogPath, setCatalogPath] = useState("");
  const [catFolders, setCatFolders] = useState(null);
  const [catSearch, setCatSearch] = useState("");
  const [filters, setFilters] = useState(null);
  const [showFilters, setShowFilters] = useState(false);

  // A .lrcat is a FILE — photos live in the folders it references. So when the
  // source is a catalog we load its folder list and cull the folder the user picks
  // (passing the catalog too, which enables the Smart-Preview fallback + filters).
  async function loadCatalog(p) {
    setCatalogPath(p); setFolder(""); setExtraFolders([]); setCatFolders(null); setCatTree(null); setError(null);
    try {
      const res = await api.lrcatTree(p);
      const fs = (res.folders || []).filter((f) => f.count > 0);
      if (!fs.length) { setError("No photo folders found in this catalog."); return; }
      setCatFolders(fs);
      // Show the catalog the way Lightroom (and our Edit screen) does — the real nested
      // shoot folders ("Day 1", "Day 2"), not a flat list of card folders where three
      // different shoots all read "100EOSR6".
      const tr = buildTreeFromFolders(fs, res.catalog || "Catalog");
      setCatTree(tr);
      setExpanded(new Set([tr.path, ...(tr.children || []).map((c) => c.path)]));
      if (fs.length === 1) setFolder(fs[0].path);
    } catch (e) { setError("Could not read catalog: " + e.message); }
  }

  async function pick() {
    if (source === "catalog") {
      const p = await dialogs.selectFile([{ name: "Lightroom Catalog", extensions: ["lrcat"] }]);
      if (p) await loadCatalog(p);
      return;
    }
    const p = await dialogs.selectFolder();
    if (p) { setCatalogPath(""); setCatFolders(null); setFolder(p); setExtraFolders([]); }
  }

  function onDrop(e) {
    e.preventDefault(); setDragOver(false);
    const d = droppedPath(e);
    if (!d) { setError("Could not read the dropped path. Restart the app (npm start) so the file bridge loads."); return; }
    if (!d.isDirectory && /\.lrcat$/i.test(d.path)) { setSource("catalog"); loadCatalog(d.path); return; }
    setCatalogPath(""); setCatFolders(null);
    setFolder(d.isDirectory ? d.path : parentDir(d.path));
    setError(null);
  }

  // --- catalog folder multi-select (over the real folder TREE) ----------------------
  // Ingest runs on folders that actually hold photos, so selection is tracked as a set of
  // LEAF paths; ticking a parent ticks everything under it. `folder` stays the primary
  // (names the session, back-compat) and the rest ride along as extras.
  const allLeaves = useMemo(() => leafFolders(catTree), [catTree]);
  const pickedFolders = folder ? [folder, ...extraFolders] : [];
  const pickedSet = useMemo(() => new Set(pickedFolders), [folder, extraFolders]);
  const isPicked = (path) => pickedSet.has(path);
  const pickedCount = allLeaves
    .filter((f) => pickedSet.has(f.path))
    .reduce((n, f) => n + (f.direct || 0), 0);

  // A node is "on" when every photo-holding folder beneath it is picked.
  const nodeLeaves = (node) => leafFolders(node).map((l) => l.path);
  const nodeState = (node) => {
    const ls = nodeLeaves(node);
    if (!ls.length) return "off";
    const on = ls.filter((pth) => pickedSet.has(pth)).length;
    return on === 0 ? "off" : on === ls.length ? "on" : "some";
  };

  function setPicked(paths) {
    const list = [...new Set(paths)];
    setFilters(null);                       // a folder change invalidates the filter counts
    setFolder(list[0] || "");
    setExtraFolders(list.slice(1));
  }

  function toggleNode(node) {
    const ls = nodeLeaves(node);
    if (!ls.length) return;
    const state = nodeState(node);
    const next = new Set(pickedSet);
    ls.forEach((pth) => (state === "on" ? next.delete(pth) : next.add(pth)));
    setPicked([...next]);
  }

  function selectAllVisible(on) {
    setPicked(on ? allLeaves.map((l) => l.path) : []);
  }

  const toggleExpand = (path) => setExpanded((e) => {
    const n = new Set(e);
    n.has(path) ? n.delete(path) : n.add(path);
    return n;
  });

  // Search filters the tree to matching branches without flattening it.
  const matches = (node) => {
    const q = catSearch.trim().toLowerCase();
    if (!q) return true;
    if ((node.name || "").toLowerCase().includes(q)) return true;
    return (node.children || []).some(matches);
  };

  function renderNode(node, depth = 0) {
    if (!matches(node)) return null;
    const kids = node.children || [];
    const open = expanded.has(node.path);
    const state = nodeState(node);
    return (
      <div key={node.path}>
        <div className={`${s.catRow} ${state === "on" ? s.catRowOn : ""}`}
          style={{ paddingLeft: 10 + depth * 16 }}>
          {kids.length ? (
            <button className={s.treeChev} onClick={() => toggleExpand(node.path)}
              aria-label={open ? "Collapse" : "Expand"}>{open ? "\u25be" : "\u25b8"}</button>
          ) : <span className={s.treeChevSpacer} />}
          <button className={s.treePick} onClick={() => toggleNode(node)}>
            <span className={`${s.check} ${state === "on" ? s.checkOn : ""} ${state === "some" ? s.checkSome : ""}`}>
              {state === "on" ? "\u2713" : state === "some" ? "\u2013" : ""}
            </span>
            <span className={s.catName}>{node.name}</span>
            <span className={s.catCount}>{(node.count || 0).toLocaleString()}</span>
          </button>
        </div>
        {open && kids.map((c) => renderNode(c, depth + 1))}
      </div>
    );
  }

  async function submit() {
    if (!folder) {
      setError(catalogPath ? "Pick which folder in the catalog to cull."
                           : "Select a photo location first.");
      return;
    }
    // Culling does not start without a shoot type. The rules it picks are not a
    // preference — under the wrong one an entire astro or concert set is rejected as
    // "Exposure destroyed" before scoring runs.
    if (!genre) {
      setGenreErr(true);
      setError("Choose the shoot type — it decides which culling rules apply.");
      return;
    }
    setBusy(true); setError(null); setGenreErr(false);
    try {
      const deliveryCap = exact && cap ? parseInt(cap, 10) : null;
      // With several folders the session is the SHOOT, not one card folder — name it after
      // the deepest path segment they all share, falling back to a plain folder count.
      const autoName = (() => {
        if (!extraFolders.length) return folder.split("/").pop();
        const segs = pickedFolders.map((p) => p.split("/").filter(Boolean));
        let i = 0;
        while (segs.every((s) => s[i] && s[i] === segs[0][i])) i++;
        return segs[0][i - 1] || `${pickedFolders.length} folders`;
      })();
      const sessionName = name || autoName || "Untitled Session";
      // Persist BEFORE onDone: CullingReview seeds its cull options from
      // loadCullSettings() in a useState initializer, which runs when it mounts —
      // right after this. Saving here is what carries the genre into the run.
      saveCullSettings({ ...loadCullSettings(), genre });

      // Reuse an existing job on this EXACT folder instead of re-ingesting from
      // scratch. Every "Start Culling" click created a brand new job unconditionally —
      // reopening the app and picking the same folder again started a full re-ingest
      // (reading previews for every RAW again) while an earlier job on that same
      // folder might already be fully ingested, mid-cull, or even finished, silently
      // wasting minutes and doubling CPU/disk load against whichever job WAS still
      // running. Scoped to the single-folder case (no extra card folders) — the job
      // list's summary doesn't carry `extra_folders`, so a multi-folder session can't
      // be matched unambiguously and always gets a fresh job, same as before.
      let reused = null;
      if (!extraFolders.length) {
        try {
          const all = await api.listJobs();
          const candidates = all.filter((j) =>
            j.kind === "cull" && j.source_folder === folder && j.state !== "error");
          candidates.sort((a, b) => (b.updated_at || "").localeCompare(a.updated_at || ""));
          reused = candidates[0] || null;
        } catch { /* listing failed — fall through to a fresh job, same as before */ }
      }

      if (reused) {
        if (reused.frame_count === 0 || reused.interrupted) {
          try { await api.resumeJob(reused.id); } catch { /* CullingReview's own poll retries this */ }
        }
        onDone({ id: reused.id, name: reused.name || sessionName });
        return;
      }

      const job = await api.createJob(sessionName, folder, deliveryCap,
        catalogPath || null, filters, "cull", null, null, extraFolders, labels);
      await api.startIngest(job.id);          // ingest only; review screen shows progress
      onDone({ id: job.id, name: sessionName });
    } catch (e) { setError(String(e.message)); setBusy(false); }
  }

  const setLabel = (bucket, val) => setLabels((l) => ({ ...l, [bucket]: val }));

  const chosen = catFolders?.find((f) => f.path === folder);
  // Both are required: without a folder there's nothing to cull, and without a shoot
  // type the AI would cull by the wrong rules and silently bin whole genres.
  const ready = !!folder && !!genre;

  return (
    <div className={s.overlay} onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      {/* Two-pane import workspace: setup on the left rail, photo picking on the
          right (the part that actually needs room), one summary bar across the foot. */}
      <div className={s.modal}>
        <div className={s.modalHead}>
          <div>
            <div className={s.modalTitle}>Import Photos</div>
            <div className={s.modalSub}>Pick your photos, then review them frame by frame</div>
          </div>
          <button className={s.x} onClick={onClose}><IconClose /></button>
        </div>

        <div className={s.panes}>
          {/* ---------------- left rail: setup ---------------- */}
          <div className={s.rail}>
            <div className={s.railLabel}>Source</div>
            <div className={s.srcList}>
              <button className={`${s.src} ${source === "folder" ? s.srcOn : ""}`}
                onClick={() => setSource("folder")}>
                <span className={s.srcIcon}><IconFolder /></span>
                <span className={s.srcText}>
                  <span className={s.srcName}>Folder</span>
                  <span className={s.srcSub}>Any folder of RAWs</span>
                </span>
              </button>
              <button className={`${s.src} ${source === "catalog" ? s.srcOn : ""}`}
                onClick={() => setSource("catalog")}>
                <span className={s.srcIcon}><IconCatalog /></span>
                <span className={s.srcText}>
                  <span className={s.srcName}>Lightroom Catalog</span>
                  <span className={s.srcSub}>Pick a folder inside it</span>
                </span>
              </button>
            </div>

            <div className={s.railLabel}>Shoot Type <span className={s.req}>required</span></div>
            <div className={s.genreBox}>
              <Dropdown value={genre} options={GENRES} hint={GENRE_HINT}
                placeholder="Choose shoot type…" invalid={genreErr}
                onChange={(g) => { setGenre(g); setGenreErr(false); setError(null); }} />
              <div className={s.genreHint}>
                {genre ? GENRE_HINT[genre]
                       : "Decides which rules the AI culls by — a night shoot judged as a wedding is rejected outright."}
              </div>
            </div>

            <div className={s.railLabel}>Session Name</div>
            <input className={s.railInput} value={name} onChange={(e) => setName(e.target.value)}
              placeholder={chosen?.name || "e.g. Wedding — Sarah & John"} />

            <div className={s.railLabel}>Color Labels</div>
            <div className={s.labels}>
              {["Selected", "Extra", "Rejected"].map((b) => (
                <div key={b} className={s.labelRow}>
                  <span className={s.labelName}>{b}</span>
                  <div className={s.selectWrap}>
                    <span className={s.swatch} style={{ background: COLORS[labels[b]] }} />
                    <select className={s.select} value={labels[b]} onChange={(e) => setLabel(b, e.target.value)}>
                      {LABEL_NAMES.map((c) => <option key={c}>{c}</option>)}
                    </select>
                    <span className={s.chev}><IconChevron width={15} height={15} /></span>
                  </div>
                </div>
              ))}
            </div>

            <div className={s.railLabel}>Culling Goal</div>
            <div className={s.goal}>
              <div className={s.goalTop}>
                <span className={s.goalName}>Cull to exact number</span>
                <label className={k.switch}>
                  <input type="checkbox" checked={exact} onChange={(e) => setExact(e.target.checked)} />
                  <span className={k.slider} />
                </label>
              </div>
              <div className={s.goalSub}>Rank the set, then keep your count plus extras</div>
              {exact && (
                <input className={s.railInput} style={{ marginTop: 8 }} value={cap} inputMode="numeric"
                  onChange={(e) => setCap(e.target.value)} placeholder="e.g. 800" />
              )}
            </div>
          </div>

          {/* ---------------- right: choose the photos ---------------- */}
          <div className={s.main}>
            {source === "folder" ? (
              <button className={`${s.drop} ${folder ? s.dropSet : ""} ${dragOver ? s.dropOver : ""}`}
                onClick={pick}
                onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
                onDragLeave={() => setDragOver(false)} onDrop={onDrop}>
                <span className={s.dropIcon}><IconFolder width={30} height={30} /></span>
                <span className={s.dropMain}>{folder || "Drop a folder here"}</span>
                <span className={s.dropSub}>
                  {folder ? "Click to choose a different folder" : "or click to browse · RAW, JPEG, TIFF, PNG"}
                </span>
              </button>
            ) : !catFolders ? (
              <button className={`${s.drop} ${dragOver ? s.dropOver : ""}`} onClick={pick}
                onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
                onDragLeave={() => setDragOver(false)} onDrop={onDrop}>
                <span className={s.dropIcon}><IconCatalog width={30} height={30} /></span>
                <span className={s.dropMain}>Drop a Lightroom catalog here</span>
                <span className={s.dropSub}>or click to browse for a .lrcat</span>
              </button>
            ) : (
              <>
                <div className={s.catBar}>
                  <div className={s.catBarLeft}>
                    <span className={s.catIcon}><IconCatalog width={15} height={15} /></span>
                    <span className={s.catFile} title={catalogPath}>{catalogPath.split("/").pop()}</span>
                    <button className={s.change} onClick={pick}>Change</button>
                  </div>
                  <button className={`${s.filterBtn} ${filters ? s.filterBtnOn : ""}`}
                    disabled={!folder} onClick={() => setShowFilters(true)}
                    title={folder ? "Filter by star rating, label, flag or camera" : "Pick a folder first"}>
                    Filters{filters ? ` · ${Object.values(filters).reduce((n, a) => n + a.length, 0)}` : ""}
                  </button>
                </div>

                {catFolders.length > 7 && (
                  <input className={s.catSearch} placeholder="Search folders…"
                    value={catSearch} onChange={(e) => setCatSearch(e.target.value)} />
                )}

                {/* Select all / none across the CURRENTLY VISIBLE (searched) folders, so
                    a search + Select all picks exactly what's on screen. */}
                <div className={s.catAllRow}>
                  <button className={s.catAllBtn} onClick={() => selectAllVisible(true)}>
                    Select all{catSearch ? " shown" : ""}
                  </button>
                  <button className={s.catAllBtn} onClick={() => selectAllVisible(false)}>
                    Clear
                  </button>
                  <span className={s.catAllCount}>
                    {pickedFolders.length
                      ? `${pickedFolders.length} folder${pickedFolders.length > 1 ? "s" : ""} · ${pickedCount.toLocaleString()} photos`
                      : "none selected"}
                  </span>
                </div>

                <div className={s.catList}>
                  {catTree ? (catTree.children || []).map((c) => renderNode(c, 0))
                           : null}
                </div>

                {filters && (
                  <div className={s.chips}>
                    {Object.entries(filters).map(([kk, vv]) => (
                      <span key={kk} className={s.chip}>
                        {kk}: {vv.map((v) => (kk === "ratings" ? `${v}★` : v)).join(", ")}
                      </span>
                    ))}
                    <button className={s.chipClear} onClick={() => setFilters(null)}>Clear</button>
                  </div>
                )}
              </>
            )}

            {error && <div className={s.err}>{error}</div>}
          </div>
        </div>

        {showFilters && catalogPath && (
          <FiltersPanel catalogPath={catalogPath} folders={pickedFolders.length ? pickedFolders : null}
            value={filters} onApply={setFilters} onClose={() => setShowFilters(false)} />
        )}

        <div className={s.modalFoot}>
          <div className={s.summary}>
            {ready ? (
              <>
                <span className={s.sumDot} />
                Culling <b>{(extraFolders.length ? pickedCount : (chosen?.count ?? 0)).toLocaleString()}</b>
                {" photos from "}
                <b>{extraFolders.length
                  ? `${pickedFolders.length} folders`
                  : (chosen?.name || folder.split("/").pop())}</b>
                {extraFolders.length ? <span className={s.sumFiltered}>one session</span> : null}
                {filters ? <span className={s.sumFiltered}>filtered</span> : null}
              </>
            ) : (
              <span className={s.sumIdle}>
                {!folder
                  ? (source === "catalog" ? "Choose a catalog, then a folder inside it"
                                          : "Choose a folder of photos")
                  : "Choose the shoot type to start"}
              </span>
            )}
          </div>
          <div className={s.footBtns}>
            <button className={`${k.btn} ${k.btnGhost}`} onClick={onClose} disabled={busy}>Cancel</button>
            <button className={`${k.btn} ${k.btnGold}`} onClick={submit} disabled={busy || !ready}>
              {busy ? "Opening…" : "Import & Review"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
