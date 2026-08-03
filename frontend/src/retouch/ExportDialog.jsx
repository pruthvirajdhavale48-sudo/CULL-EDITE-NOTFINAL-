import React, { useState } from "react";
import s from "./ExportDialog.module.css";
import Dropdown from "../Dropdown.jsx";
import { dialogs } from "../api.js";
import { IconClose, IconChevron } from "../icons.jsx";

const CONFLICTS = [
  { key: "suffix", label: "Add a suffix for the exported file" },
  { key: "overwrite", label: "Overwrite WITHOUT WARNING" },
  { key: "skip", label: "Skip exporting that file" },
];
const TYPES = [
  { key: "jpg", label: "JPEG" },
  { key: "tiff", label: "TIFF (8-bit)" },
  { key: "png", label: "PNG" },
];
const SPACES = [
  { key: "srgb", label: "sRGB IEC61966-2.1" },
  { key: "keep", label: "Keep original profile" },
];

export default function ExportDialog({ count = 1, defaultDir = null, onExport, onClose }) {
  const [dir, setDir] = useState(defaultDir);
  const [conflict, setConflict] = useState("suffix");
  const [type, setType] = useState("jpg");
  const [quality, setQuality] = useState(100);
  const [space, setSpace] = useState("srgb");
  const [openSettings, setOpenSettings] = useState(true);

  async function pickDir() { const f = await dialogs.selectFolder(); if (f) setDir(f); }

  function doExport() {
    onExport?.({
      out_dir: dir || null,
      conflict,
      fmt: type,
      quality: type === "jpg" ? quality : 100,
      color_space: space === "srgb" ? "sRGB" : "keep",
    });
  }

  const n = count;
  const noun = n ? `${n} Photo${n !== 1 ? "s" : ""}` : "Photos";

  return (
    <div className={s.overlay} onClick={onClose}>
      <div className={s.modal} onClick={(e) => e.stopPropagation()}>
        <div className={s.head}>
          <span className={s.title}>Export {noun}</span>
          <button className={s.x} onClick={onClose}><IconClose width={17} height={17} /></button>
        </div>

        {/* destination */}
        <button className={s.destBtn} onClick={pickDir} title={dir || ""}>
          <span className={s.destText}>{dir || "Choose destination folder…"}</span>
          <span className={s.folderIcn}>🗀</span>
        </button>

        {/* conflicts */}
        <div className={s.field}>
          <span className={s.label}>Conflicting Files</span>
          <Dropdown value={conflict} options={CONFLICTS} onChange={setConflict} />
        </div>

        {/* file settings (collapsible) */}
        <button className={s.section} onClick={() => setOpenSettings((v) => !v)}>
          <span className={`${s.caret} ${openSettings ? s.caretOpen : ""}`}>
            <IconChevron width={14} height={14} />
          </span>
          File Settings
        </button>

        {openSettings && (
          <div className={s.settings}>
            <div className={s.field}>
              <span className={s.label}>Image Type</span>
              <Dropdown value={type} options={TYPES} onChange={setType} />
            </div>

            {type === "jpg" && (
              <div className={s.field}>
                <span className={s.label}>Quality</span>
                <div className={s.qRow}>
                  <span className={s.qEnd}>LOW</span>
                  <input className={s.range} type="range" min={1} max={100} value={quality}
                    onChange={(e) => setQuality(+e.target.value)}
                    style={{ "--fill": `${quality}%` }} />
                  <span className={s.qEnd}>BEST</span>
                  <span className={s.qBox}>{quality} %</span>
                </div>
              </div>
            )}

            <div className={s.field}>
              <span className={s.label}>Color Space</span>
              <Dropdown value={space} options={SPACES} onChange={setSpace} />
            </div>
          </div>
        )}

        <div className={s.foot}>
          <button className={s.export} onClick={doExport} disabled={!dir}>
            Export {noun}
          </button>
        </div>
      </div>
    </div>
  );
}
