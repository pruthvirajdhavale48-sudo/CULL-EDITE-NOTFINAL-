import React, { useState, useCallback } from "react";
import k from "../theme/kit.module.css";
import s from "./Edit.module.css";
import { api, dialogs, droppedPath, parentDir } from "../api.js";
import { IconArrowLeft, IconCatalog, IconImage, IconUpload, IconClose, IconChevron } from "../icons.jsx";
import CatalogEdit from "./CatalogEdit.jsx";
import { buildTreeFromFolders } from "../lib/folderTree.js";

export default function Edit({ go }) {
  const [drag, setDrag] = useState(false);
  const [status, setStatus] = useState(null);
  const [workspace, setWorkspace] = useState(null);  // { root, tree }
  const [loading, setLoading] = useState(false);

  const openFolder = useCallback(async (folder) => {
    setLoading(true); setStatus(null);
    try {
      const tree = await api.scanFolder(folder);
      setWorkspace({ root: folder, tree });
    } catch (e) { setStatus("Could not read folder: " + e.message); }
    finally { setLoading(false); }
  }, []);

  async function selectFolder() {
    const folder = await dialogs.selectFolder();
    if (folder) openFolder(folder);
  }
  const openCatalog = useCallback(async (cat) => {
    setLoading(true); setStatus(null);
    try {
      const res = await api.lrcatTree(cat);
      const folders = res.folders || [];
      if (!folders.length) {
        setStatus("No photo folders found in this catalog (unsupported schema or files offline).");
        return;
      }
      const tree = buildTreeFromFolders(folders, res.catalog || "Catalog");
      setWorkspace({ root: cat, tree });
    } catch (e) { setStatus("Could not read catalog: " + e.message); }
    finally { setLoading(false); }
  }, []);

  function onDrop(e) {
    e.preventDefault(); setDrag(false);
    const d = droppedPath(e);
    if (!d) { setStatus("Could not read the dropped path. Restart the app (npm start)."); return; }
    if (!d.isDirectory && /\.lrcat$/i.test(d.path)) { openCatalog(d.path); return; }
    openFolder(d.isDirectory ? d.path : parentDir(d.path));
  }
  async function browseCatalog() {
    const cat = await dialogs.selectFile([{ name: "Lightroom Catalog", extensions: ["lrcat"] }]);
    if (cat) openCatalog(cat);
  }

  if (workspace) {
    // Refresh must re-read the SAME source. The workspace root is a .lrcat when the
    // user opened a catalog — scanning it as a folder always failed, so Refresh
    // silently did nothing.
    const reload = () => (/\.lrcat$/i.test(workspace.root)
      ? openCatalog(workspace.root)
      : openFolder(workspace.root));
    return <CatalogEdit root={workspace.root} tree={workspace.tree}
      onBack={() => setWorkspace(null)} onReload={reload} />;
  }

  return (
    <div className={s.wrap}>
      <div className={`${k.pageHead} ${s.bar}`}>
        <div className={k.pageHeadMain}>
          <button className={`${k.crumbLink} ${s.backLink}`} onClick={() => go && go("Home")}>
            <IconArrowLeft width={15} height={15} /> Home
          </button>
          <div className={k.kicker}>Step Two · Develop</div>
          <h2 className={k.h2}>Edit</h2>
          <div className={k.rule} />
          <p className={k.lead}>
            Select a Lightroom catalog, or a folder of RAWs not yet imported.
          </p>
        </div>
      </div>

      <div className={s.body}>
        <div className={`${k.dropzone} ${drag ? k.drag : ""} ${s.zone}`}
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)} onDrop={onDrop}>
          <div className={s.zoneInner}>
            <div>
              <div className={s.dbIcon}><IconCatalog width={30} height={30} /></div>
              <div className={s.title}>Drag &amp; drop your Lightroom catalog (.lrcat)</div>
              <div className={s.sub}>Drop anywhere on screen, or browse to select</div>
              <div className={s.actions}>
                <button className={`${k.btn} ${k.btnGoldOutline}`} onClick={selectFolder} disabled={loading}>
                  <IconImage width={16} height={16} /> {loading ? "Reading folder…" : "Select photo folder"}
                </button>
                <button className={`${k.btn} ${k.btnGhost}`} onClick={browseCatalog}>
                  <IconUpload width={16} height={16} /> Browse catalog
                </button>
              </div>
              {status && <div className={s.status}>{status}</div>}
              <div className={s.help}>
                For automatic edits on import, select a folder of RAW files that are not yet in
                Lightroom. Catalog folders write sidecar .xmp beside each photo — import into a
                fresh folder or catalog.
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
