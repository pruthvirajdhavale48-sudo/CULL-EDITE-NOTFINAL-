import React, { useEffect, useMemo, useState } from "react";
import s from "./FiltersPanel.module.css";
import { api } from "./api.js";

// Star-rating rows read better as "3 ★" than a bare number.
const star = (n) => (n === 0 ? "0 ★" : `${n} ★`);

const LABEL_DOT = {
  Red: "#e5484d", Yellow: "#e6b84a", Green: "#48c774",
  Blue: "#4a8fe6", Purple: "#9a6ae6", None: "transparent",
};

function Section({ title, options, chosen, onChange, render }) {
  if (!options.length) return null;
  const values = options.map((o) => o.value);
  const all = values.every((v) => chosen.includes(v));
  const set = (next) => onChange(next);
  return (
    <div className={s.section}>
      <div className={s.secHead}>
        <span className={s.secTitle}>{title}</span>
        <span className={s.secActions}>
          <button className={s.selAll} disabled={all} onClick={() => set(values)}>Select All</button>
          <button className={s.deselAll} disabled={!chosen.length} onClick={() => set([])}>Deselect All</button>
        </span>
      </div>
      <div className={s.opts}>
        {options.map((o) => {
          const on = chosen.includes(o.value);
          return (
            <label key={String(o.value)} className={s.opt}
              onClick={() => set(on ? chosen.filter((v) => v !== o.value) : [...chosen, o.value])}>
              <span className={`${s.box} ${on ? s.boxOn : ""}`}>{on ? "✓" : ""}</span>
              <span className={s.optLabel}>{render ? render(o.value) : o.value}</span>
              <span className={s.optCount}>{o.count.toLocaleString()}</span>
            </label>
          );
        })}
      </div>
    </div>
  );
}

/**
 * Catalog filters for culling / editing: star rating, colour label, flag, camera,
 * file type. A section left EMPTY means "don't narrow on this" — so an untouched
 * section never silently excludes photos.
 */
export default function FiltersPanel({ catalogPath, folders, value, onApply, onClose }) {
  const [avail, setAvail] = useState(null);
  const [err, setErr] = useState(null);
  const [sel, setSel] = useState(() => ({
    ratings: [], labels: [], flags: [], cameras: [], formats: [],
    ...(value || {}),
  }));

  // Counts come from the SELECTED folders when there are any, so the panel shows
  // what's actually in the photographer's selection (not the whole catalog).
  const scope = folders && folders.length ? folders : null;
  const scopeKey = scope ? scope.join("|") : "";

  useEffect(() => {
    let dead = false;
    setAvail(null);
    api.catalogFilters(catalogPath, scope)
      .then((d) => { if (!dead) setAvail(d); })
      .catch((e) => { if (!dead) setErr(e.message); });
    return () => { dead = true; };
  }, [catalogPath, scopeKey]);

  const active = useMemo(
    () => Object.values(sel).reduce((n, a) => n + (a?.length || 0), 0), [sel]);

  // Live total for the current selection, so you know exactly what Apply will take.
  const [matched, setMatched] = useState(null);
  const selKey = JSON.stringify(sel);
  useEffect(() => {
    let dead = false;
    const chosen = {};
    for (const [key, arr] of Object.entries(sel)) if (arr?.length) chosen[key] = arr;
    setMatched(null);
    const t = setTimeout(() => {
      api.filterCount(catalogPath, scope, Object.keys(chosen).length ? chosen : null)
        .then((d) => { if (!dead) setMatched(d.count); })
        .catch(() => { if (!dead) setMatched(null); });
    }, 120);   // debounce so dragging through checkboxes doesn't hammer the catalog
    return () => { dead = true; clearTimeout(t); };
  }, [catalogPath, scopeKey, selKey]);

  const put = (key) => (next) => setSel((p) => ({ ...p, [key]: next }));
  const clearAll = () => setSel({ ratings: [], labels: [], flags: [], cameras: [], formats: [] });

  // Drop empty arrays so the backend treats them as "not narrowed".
  const apply = () => {
    const out = {};
    for (const [key, arr] of Object.entries(sel)) if (arr?.length) out[key] = arr;
    onApply(Object.keys(out).length ? out : null);
    onClose();
  };

  return (
    <div className={s.overlay} onClick={onClose}>
      <div className={s.panel} onClick={(e) => e.stopPropagation()}>
        <div className={s.head}>
          <div>
            <div className={s.title}>Select Filters</div>
            <div className={s.scope}>
              {scope
                ? `From ${scope.length} selected folder${scope.length > 1 ? "s" : ""}`
                : "From the whole catalog — select folders to narrow this"}
            </div>
          </div>
          <button className={s.x} onClick={onClose}>✕</button>
        </div>

        {err && <div className={s.err}>Could not read the catalog: {err}</div>}
        {!avail && !err && <div className={s.loading}>Reading catalog…</div>}

        {avail && (
          <div className={s.body}>
            <Section title="File Type" options={avail.formats} chosen={sel.formats} onChange={put("formats")} />
            <Section title="Star Rating" options={avail.ratings} chosen={sel.ratings}
              onChange={put("ratings")} render={star} />
            <Section title="Label" options={avail.labels} chosen={sel.labels} onChange={put("labels")}
              render={(v) => (
                <span className={s.labelRow}>
                  <span className={s.dot} style={{ background: LABEL_DOT[v] || "transparent",
                    borderColor: v === "None" ? "var(--border-strong)" : "transparent" }} />
                  {v === "None" ? "Unlabeled" : v}
                </span>
              )} />
            <Section title="Flags" options={avail.flags} chosen={sel.flags} onChange={put("flags")} />
            <Section title="Camera" options={avail.cameras} chosen={sel.cameras} onChange={put("cameras")} />
          </div>
        )}

        <div className={s.foot}>
          <button className={s.clear} onClick={clearAll} disabled={!active}>Clear all</button>
          <div className={s.footRight}>
            <span className={s.total}>
              {matched == null
                ? <span className={s.counting}>counting…</span>
                : <><b className={matched ? s.totalOn : s.totalZero}>{matched.toLocaleString()}</b>
                    {" "}photo{matched === 1 ? "" : "s"} selected</>}
              <span className={s.activeNote}>
                {active ? `${active} filter${active > 1 ? "s" : ""}` : "no filters"}
              </span>
            </span>
            <button className={s.apply} onClick={apply} disabled={matched === 0}>Apply</button>
          </div>
        </div>
      </div>
    </div>
  );
}
