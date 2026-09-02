// frontend/src/components/ClassificationSettings.jsx
//
// The "AI Classification" settings section.
//
// Reads its labels, help text, ranges and defaults from GET /classification-settings —
// the backend serves them from the taxonomy, so this component holds NO second copy of
// the category configuration and cannot drift from it.
//
// Styling reuses CatalogEdit.module.css's sliderRow / sliderVal / sliderHint / toggleRow
// classes, which are the app's existing settings-panel vocabulary. No new component
// style is introduced.
import React, { useCallback, useEffect, useState } from "react";
import k from "../theme/kit.module.css";
import s from "../pages/CatalogEdit.module.css";
import { api } from "../api.js";

// Percentages are a DISPLAY concern only. The backend stores and validates 0..1
// throughout, so there is exactly one representation on the wire and in storage.
const pct = (v) => `${Math.round(v * 100)}%`;

// The app's existing switch, copied from CatalogEdit so the panel looks native rather
// than introducing a second toggle style.
function Toggle({ on, disabled, onChange }) {
  return (
    <label className={k.switch} style={disabled ? { opacity: 0.4 } : undefined}>
      <input type="checkbox" checked={on} disabled={disabled}
        onChange={(e) => onChange(e.target.checked)} />
      <span className={k.slider} />
    </label>
  );
}

export default function ClassificationSettings({ jobId = null }) {
  const [schema, setSchema] = useState(null);
  const [values, setValues] = useState(null);
  const [overrides, setOverrides] = useState({});
  const [note, setNote] = useState("");
  const [scope, setScope] = useState(jobId ? "global" : "global"); // global | project
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    try {
      const g = await api.classificationSettings();
      setSchema(g.schema);
      setNote(g.min_confidence_note || "");
      if (jobId) {
        const p = await api.projectClassificationSettings(jobId);
        setOverrides(p.overrides || {});
        setScope(Object.keys(p.overrides || {}).length ? "project" : "global");
        setValues(p.effective);
      } else {
        setValues(g.settings);
      }
      setError("");
    } catch (e) {
      setError("Could not load classification settings.");
    }
  }, [jobId]);

  useEffect(() => { load(); }, [load]);

  // Writes go to the project when the user has chosen a project override, and to the
  // global settings otherwise — so a project can differ without ever editing the global.
  const commit = useCallback(async (patch) => {
    setBusy(true);
    try {
      const useProject = jobId && scope === "project";
      const body = useProject
        ? await api.saveProjectClassificationSettings(jobId, patch)
        : await api.saveClassificationSettings(patch);
      setValues(useProject ? body.effective : body.settings);
      if (useProject) setOverrides({ ...overrides, ...patch });
      setError("");
    } catch (e) {
      // The backend validates independently of this component, so a rejection here is
      // reported rather than worked around.
      setError(String(e).includes("422") ? "That value was rejected." : "Could not save.");
    } finally {
      setBusy(false);
    }
  }, [jobId, scope, overrides]);

  const setLocal = (key, v) => setValues({ ...values, [key]: v });

  const changeScope = async (next) => {
    setScope(next);
    if (next === "global" && jobId) {
      // Dropping the override falls back to the global value; it never edits the global.
      setBusy(true);
      try {
        const body = await api.resetProjectClassificationSettings(jobId);
        setValues(body.effective);
        setOverrides({});
      } finally { setBusy(false); }
    }
  };

  const resetAll = async () => {
    setBusy(true);
    try {
      if (jobId && scope === "project") {
        const b = await api.resetProjectClassificationSettings(jobId);
        setValues(b.effective); setOverrides({});
      } else {
        const b = await api.resetClassificationSettings();
        setValues(b.settings);
      }
    } finally { setBusy(false); }
  };

  if (!schema || !values) {
    return <div className={s.sliderHint}>{error || "Loading classification settings…"}</div>;
  }

  const enabled = (values.enabled ?? 1) >= 0.5;
  // `enabled` is a toggle, not a slider, so it is rendered separately from the rest.
  const sliders = Object.keys(schema).filter((k) => k !== "enabled");

  return (
    <div className={s.subPanel}>
      <div className={s.toggleRow}>
        <span className={s.toggleLabel}>{schema.enabled.label}</span>
        <Toggle
          on={enabled}
          disabled={busy}
          onChange={(v) => { setLocal("enabled", v ? 1 : 0); commit({ enabled: v ? 1 : 0 }); }}
        />
      </div>
      <div className={s.sliderHint}>{schema.enabled.help}</div>

      {jobId && (
        <div className={s.toggleRow} style={{ marginTop: 12 }}>
          <span className={s.toggleLabel}>Project Override</span>
          <select
            value={scope}
            disabled={busy}
            onChange={(e) => changeScope(e.target.value)}
          >
            <option value="global">Use Global Settings</option>
            <option value="project">Override For This Project</option>
          </select>
        </div>
      )}

      {sliders.map((key) => {
        const meta = schema[key];
        const overridden = jobId && scope === "project" && key in overrides;
        return (
          <div className={s.sliderRow} key={key} style={{ marginTop: 10 }}>
            <label>
              {meta.label}
              {overridden ? " •" : ""}
              <span className={s.sliderVal}>{pct(values[key] ?? meta.default)}</span>
            </label>
            <input
              type="range"
              min={meta.min}
              max={meta.max}
              step="0.01"
              disabled={busy || !enabled}
              value={values[key] ?? meta.default}
              onChange={(e) => setLocal(key, Number(e.target.value))}
              onMouseUp={(e) => commit({ [key]: Number(e.target.value) })}
              onTouchEnd={(e) => commit({ [key]: Number(e.target.value) })}
            />
            <div className={s.sliderHint}>{meta.help}</div>
          </div>
        );
      })}

      {note && <div className={s.sliderHint} style={{ marginTop: 8 }}>{note}</div>}
      {error && <div className={s.sliderHint} style={{ color: "var(--red)" }}>{error}</div>}

      <button type="button" className={k.btn} disabled={busy} onClick={resetAll}
        style={{ marginTop: 10 }}>
        Reset to defaults
      </button>
    </div>
  );
}
