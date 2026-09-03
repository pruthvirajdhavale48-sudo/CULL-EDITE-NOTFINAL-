// frontend/src/admin/CatalogQuality.jsx
//
// "What can these catalogs actually teach?" — shown BEFORE training, per slider.
//
// WHY THIS PANEL EXISTS. The admin page used to take a list of .lrcat paths on trust,
// and that is how the shipped model came to be trained on 145,333 photos whose `whites`
// held exactly ONE value (-38.0). The catalogs looked like data; they were a preset
// applied in bulk. The model learned zero weights for highlights, shadows, whites and
// saturation, and the app silently fell back to histogram auto-tone — with nothing in
// the UI to say so.
//
// Two signals, because either alone can be fooled: per-slider SPREAD (a slider never
// moved cannot teach that slider) and history COMPOSITION (bulk apply/sync means the
// values were applied rather than chosen). Spread is decisive; history is advisory,
// because a photographer who starts from a profile and hand-corrects is still teaching.
import React, { useCallback, useEffect, useState } from "react";
import s from "./StyleTrainingAdmin.module.css";
import { api } from "../api.js";

const VERDICT = {
  good:     { dot: "#3ddc84", text: "Good"    },
  partial:  { dot: "#f5c451", text: "Partial" },
  unusable: { dot: "#ff5c5c", text: "Unusable" },
};

export default function CatalogQuality({ catalogs, onTrainableChange }) {
  const [meta, setMeta] = useState(null);
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const [open, setOpen] = useState({});

  useEffect(() => { api.trainTargets().then(setMeta).catch(() => {}); }, []);

  const inspect = useCallback(async () => {
    if (!catalogs?.length) return;
    setBusy(true); setErr(null);
    try {
      const r = await api.inspectCatalogs(catalogs);
      setData(r);
      onTrainableChange?.(r.trainable);
    } catch (e) {
      setErr(String(e.message || e));
    } finally { setBusy(false); }
  }, [catalogs, onTrainableChange]);

  // Re-check whenever the catalog list changes, so the verdict can never describe a
  // different selection than the one about to be trained.
  useEffect(() => { setData(null); }, [catalogs]);

  if (!catalogs?.length) return null;
  const labels = meta?.labels || {};
  const targets = meta?.all || [];

  return (
    <div className={s.section}>
      <div className={s.sectionTitle}>Data quality — what these catalogs can teach</div>
      <div className={s.note}>
        A slider the photographer never moved cannot be learned, however many photos there
        are. Check before training: decoding takes about an hour.
      </div>

      <button className={s.valBtn} disabled={busy} onClick={inspect}>
        {busy ? "Checking…" : `Check ${catalogs.length} catalog${catalogs.length > 1 ? "s" : ""}`}
      </button>
      {err && <div className={s.err}>{err}</div>}

      {data && (
        <>
          <div className={s.valMetricsGrid} style={{ marginTop: 12 }}>
            <div className={s.valMetricCard}>
              <div className={s.pubLabel}>Usable catalogs</div>
              <div className={s.pubVal}>{data.usable_catalogs} / {data.catalogs.length}</div>
            </div>
            <div className={s.valMetricCard}>
              <div className={s.pubLabel}>Photos that can teach</div>
              <div className={s.pubVal}>{data.total_photos.toLocaleString()}</div>
            </div>
          </div>

          {/* Per-slider, across the whole SET. One wedding cannot teach a slider on its
              own — a model trained on a single shoot carries that shoot's centre into
              the next one — so this needs several catalogs per slider. */}
          <div className={s.valSubTitle} style={{ marginTop: 14 }}>Per slider, across the set</div>
          <table className={s.valMetricTable}>
            <thead>
              <tr><th>Slider</th><th>Catalogs</th><th>Photos</th><th>Trainable</th></tr>
            </thead>
            <tbody>
              {targets.map((t) => {
                const r = data.trainable[t];
                if (!r) return null;
                return (
                  <tr key={t}>
                    <td>{labels[t] || t}</td>
                    <td>{r.catalogs}</td>
                    <td>{r.photos.toLocaleString()}</td>
                    <td className={r.trainable ? s.impPos : s.impNeg}>
                      {r.trainable ? "yes" : r.why}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>

          <div className={s.valSubTitle} style={{ marginTop: 14 }}>Per catalog</div>
          {data.catalogs.map((c) => {
            const v = VERDICT[c.verdict] || VERDICT.unusable;
            const isOpen = !!open[c.path];
            return (
              <div key={c.path} className={s.zooGroup}>
                <div className={s.zooRow} style={{ cursor: "pointer" }}
                     onClick={() => setOpen({ ...open, [c.path]: !isOpen })}>
                  <span className={s.zooDot} style={{ background: v.dot }} />
                  <span className={s.zooName}>{c.name}</span>
                  <span className={s.zooPurpose}>
                    {c.edited.toLocaleString()} edited
                    {!c.has_smart_previews && " · no Smart Previews"}
                    {c.bulk_pct >= 50 && ` · ${Math.round(c.bulk_pct)}% bulk-applied`}
                  </span>
                  <span className={s.zooState}>
                    {v.text} · {c.usable_targets.length}/{targets.length}
                  </span>
                </div>
                {isOpen && (
                  <div className={s.valDetails}>
                    {c.notes?.map((n, i) => (
                      <div key={i} className={s.valNote}>{n}</div>
                    ))}
                    <table className={s.valMetricTable}>
                      <thead>
                        <tr><th>Slider</th><th>n</th><th>std</th><th>distinct</th><th>Verdict</th></tr>
                      </thead>
                      <tbody>
                        {targets.map((t) => {
                          const q = c.sliders?.[t];
                          if (!q) return null;
                          return (
                            <tr key={t}>
                              <td>{labels[t] || t}</td>
                              <td>{q.n.toLocaleString()}</td>
                              <td>{q.std.toFixed(2)}</td>
                              <td>{q.distinct}</td>
                              <td className={q.usable ? s.impPos : s.impNeg}>{q.reason}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            );
          })}
        </>
      )}
    </div>
  );
}
