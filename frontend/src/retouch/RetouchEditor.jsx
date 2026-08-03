import React, { useMemo, useState } from "react";
import s from "./RetouchEditor.module.css";

// Subject filters (advisory — the pipeline confines edits to detected faces regardless).
const SUBJECTS = ["All Subjects", "Masculine", "Feminine", "Elderly", "Child", "Individual"];

// Grouped, granular controls — each key maps to a backend slider (0..100, 0 = no change).
export const GROUPS = [
  { name: "Face Spots", keys: [["acne", "Acne"], ["blemish", "Blemish"], ["freckles", "Freckles"]] },
  { name: "Face Wrinkles", keys: [["forehead", "Forehead"], ["smile_lines", "Smile Lines"]] },
  { name: "Teeth", keys: [["teeth_brighten", "Brighten"], ["teeth_whiten", "Whiten"]] },
  { name: "Face Enhance", keys: [["face_brighten", "Brighten"], ["smoothen", "Smoothen"], ["remove_shine", "Remove Shine"]] },
  { name: "Eyes", keys: [["glass_glare", "Glass Glare"], ["eye_brighten", "Eye Brighten"], ["eye_bags", "Eye Bags"]] },
  { name: "Hair", keys: [["flyaways", "Flyaways"]] },
  { name: "Body", keys: [["body_smoothen", "Smoothen"], ["body_blemish", "Blemish"], ["cloth_dewrinkle", "Cloth Dewrinkle"]] },
];

export const ALL_KEYS = GROUPS.flatMap((g) => g.keys.map(([k]) => k));
export const emptySliders = () => Object.fromEntries(ALL_KEYS.map((k) => [k, 0]));

// Built-in starting points; users can save their own on top of these.
const BUILTINS = {
  Natural: { smoothen: 35, acne: 40, blemish: 40, remove_shine: 35, flyaways: 45, teeth_whiten: 20 },
  Portrait: { smoothen: 55, acne: 55, blemish: 55, remove_shine: 50, eye_brighten: 35, eye_bags: 30, teeth_whiten: 40, teeth_brighten: 30, flyaways: 55, face_brighten: 15 },
  Editorial: { smoothen: 70, acne: 65, blemish: 65, remove_shine: 60, forehead: 40, smile_lines: 35, eye_brighten: 45, eye_bags: 45, teeth_whiten: 55, teeth_brighten: 45, flyaways: 65, face_brighten: 25 },
};

function loadCustom() {
  try { return JSON.parse(localStorage.getItem("retouchPresets") || "{}"); } catch { return {}; }
}

export default function RetouchEditor({
  sliders, onChange, onResetGroup, onApplyPreset,
  subject, onSubject, showFace, onShowFace, busy,
}) {
  const [open, setOpen] = useState(() => Object.fromEntries(GROUPS.map((g) => [g.name, true])));
  const [custom, setCustom] = useState(loadCustom);
  const [preset, setPreset] = useState("");

  const presets = useMemo(() => ({ ...BUILTINS, ...custom }), [custom]);

  function applyPreset(name) {
    setPreset(name);
    const base = emptySliders();
    onApplyPreset({ ...base, ...(presets[name] || {}) });
  }
  function savePreset() {
    const name = window.prompt("Save current settings as preset:");
    if (!name) return;
    const next = { ...custom, [name]: { ...sliders } };
    setCustom(next); setPreset(name);
    try { localStorage.setItem("retouchPresets", JSON.stringify(next)); } catch { /* ignore */ }
  }

  const toggle = (n) => setOpen((o) => ({ ...o, [n]: !o[n] }));
  const groupActive = (g) => g.keys.some(([k]) => (sliders[k] || 0) > 0);

  return (
    <div className={s.panel}>
      {/* subject filter */}
      <div className={s.subjects}>
        {SUBJECTS.map((sub) => (
          <button key={sub} className={`${s.subject} ${subject === sub ? s.subOn : ""}`}
            onClick={() => onSubject(sub)}>{sub}</button>
        ))}
      </div>

      <label className={s.faceFrame}>
        <input type="checkbox" checked={showFace} onChange={(e) => onShowFace(e.target.checked)} />
        <span>Show Face Frame</span>
      </label>

      {/* presets */}
      <div className={s.section}>
        <div className={s.secHead}><span className={s.secTitle}>Presets</span>
          <button className={s.icon} title="Save current as preset" onClick={savePreset}>＋</button>
        </div>
        <select className={s.select} value={preset} onChange={(e) => applyPreset(e.target.value)}>
          <option value="">Select a preset…</option>
          <optgroup label="Built-in">
            {Object.keys(BUILTINS).map((n) => <option key={n} value={n}>{n}</option>)}
          </optgroup>
          {Object.keys(custom).length > 0 && (
            <optgroup label="Yours">
              {Object.keys(custom).map((n) => <option key={n} value={n}>{n}</option>)}
            </optgroup>
          )}
        </select>
      </div>

      {/* grouped sliders */}
      {GROUPS.map((g) => (
        <div key={g.name} className={s.section}>
          <div className={s.secHead}>
            <button className={s.caret} onClick={() => toggle(g.name)}>{open[g.name] ? "▾" : "▸"}</button>
            <span className={`${s.secTitle} ${groupActive(g) ? s.secActive : ""}`}>{g.name}</span>
            <button className={s.icon} title="Reset section" onClick={() => onResetGroup(g)}>⟲</button>
          </div>
          {open[g.name] && (
            <div className={s.rows}>
              {g.keys.map(([key, label]) => (
                <div key={key} className={s.row}>
                  <span className={s.label}>{label}</span>
                  <input className={s.range} type="range" min={0} max={100}
                    value={sliders[key] || 0} disabled={busy}
                    onChange={(e) => onChange(key, +e.target.value)}
                    style={{ "--fill": `${sliders[key] || 0}%` }} />
                  <span className={s.val}>{sliders[key] || 0}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
