import React, { useEffect, useRef, useState } from "react";
import s from "./header.module.css";
import AccountMenu from "./AccountMenu.jsx";
import { useLicense } from "../lib/licenseClient.js";

// Performance is a local Electron IPC (no secrets) — stays on window.licenseApi.
const perfApi = typeof window !== "undefined" ? window.licenseApi : undefined;

export default function HeaderControls({ hasClerk, onOpenAdmin }) {
  return (
    <div className={s.right}>
      <PerformanceChip />
      {hasClerk && <Notifications />}
      {hasClerk ? <AccountMenu onOpenAdmin={onOpenAdmin} /> : <div className={s.avatar}>C</div>}
    </div>
  );
}

function PerformanceChip() {
  const [open, setOpen] = useState(false);
  const [perf, setPerf] = useState(null);
  const [restarting, setRestarting] = useState(false);
  const ref = useRef(null);
  const load = () => perfApi?.getPerformanceSettings().then(setPerf).catch(() => {});
  useEffect(() => { load(); }, []);
  useEffect(() => {
    const onDoc = (e) => { if (ref.current && !ref.current.contains(e.target)) setOpen(false); };
    document.addEventListener("mousedown", onDoc);
    return () => document.removeEventListener("mousedown", onDoc);
  }, []);
  if (!perf) return <div className={s.chip}>…</div>;
  const active = perf.tiers.find((t) => t.id === perf.tier);
  // Guard the divisor: a single tier, or a malformed 0-worker tier, must not produce
  // NaN%/Infinity% and blank every meter.
  const maxWorkers = Math.max(1, ...perf.tiers.map((t) => t.workers || 0));
  async function pick(id) { const r = await perfApi.setPerformanceTier(id); setPerf(r); setOpen(false); }
  async function restart() {
    if (restarting) return;
    setRestarting(true);
    try { await perfApi.restartBackend(); load(); }
    finally { setRestarting(false); }
  }
  return (
    <div className={s.acctWrap} ref={ref}>
      <button className={s.chip} onClick={() => setOpen((v) => !v)}
        aria-expanded={open} aria-label={`Performance: ${active ? active.label : "unknown"}, ${perf.workers} workers`}>
        {/* The same meter as the popover, shrunk — the chip reads as a live gauge of
            what the app is currently drawing, not a settings gear. */}
        <span className={s.chipMeter} aria-hidden="true">
          <span className={s.meterTrack} />
          <span className={s.meterFill}
            style={{ "--fill": `${Math.round((perf.workers / maxWorkers) * 100)}%` }} />
        </span>
        {active ? active.label : "—"} · {perf.workers} workers
      </button>
      {open && (
        <div className={s.dropdown} style={{ width: 330 }}>
          <div className={s.perfHead}>
            <span className={s.ddKicker}>PERFORMANCE</span>
            <span className={s.perfCpu}>{perf.cpuCount}-core CPU</span>
          </div>
          {perf.tiers.map((t) => (
            <button key={t.id} onClick={() => pick(t.id)}
              className={`${s.perfTier} ${t.id === perf.tier ? s.perfOn : ""}`}
              aria-pressed={t.id === perf.tier}>
              <span className={s.perfTop}>
                <span className={s.perfName}>{t.label}</span>
                <span className={s.perfNums}>{t.workers}w · {t.sharpThreads}t</span>
              </span>
              {/* How much of the machine this tier claims, as a share of the heaviest
                  tier — so the meters are comparable to each other, not to an
                  arbitrary ceiling. */}
              <span className={s.meter} aria-hidden="true">
                <span className={s.meterTrack} />
                <span className={s.meterFill}
                  style={{ "--fill": `${Math.round((t.workers / maxWorkers) * 100)}%` }} />
              </span>
              <span className={s.perfDesc}>{t.desc}</span>
            </button>
          ))}
          <div className={s.perfFoot}>
            Now: {perf.workers} workers · {perf.sharpThreads} sharp threads
          </div>
          {/* Restart the Python engine — reloads updated code and clears a wedged/stale
              backend without quitting the whole app. */}
          <button className={s.restartBtn} onClick={restart} disabled={restarting}>
            {restarting ? "Restarting engine…" : "↻ Restart engine"}
          </button>
          <div className={s.restartHint}>
            Reloads the AI backend — use after an update or if culling looks stuck.
          </div>
        </div>
      )}
    </div>
  );
}

const DISMISSED_KEY = "ce_dismissed_notifications";
function loadDismissed() {
  try { return new Set(JSON.parse(localStorage.getItem(DISMISSED_KEY) || "[]")); }
  catch { return new Set(); }
}

function Notifications() {
  const lic = useLicense();
  const [open, setOpen] = useState(false);
  const [items, setItems] = useState([]);
  // Persisted across restarts so a dismissed notification stays dismissed.
  const [dismissed, setDismissed] = useState(loadDismissed);
  const ref = useRef(null);
  const load = () => lic.notifications().then((r) => setItems(r?.notifications || [])).catch(() => {});
  useEffect(() => {
    load();
    // Poll so broadcasts pushed while the app is open still show up.
    const iv = setInterval(load, 45000);
    return () => clearInterval(iv);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  useEffect(() => {
    const onDoc = (e) => { if (ref.current && !ref.current.contains(e.target)) setOpen(false); };
    document.addEventListener("mousedown", onDoc);
    return () => document.removeEventListener("mousedown", onDoc);
  }, []);
  const visible = items.filter((n) => !dismissed.has(n.id));
  const dismiss = (id) => setDismissed((d) => {
    const next = new Set(d).add(id);
    try { localStorage.setItem(DISMISSED_KEY, JSON.stringify([...next])); } catch { /* ignore */ }
    return next;
  });
  const toggle = () => { const n = !open; setOpen(n); if (n) load(); };
  return (
    <div className={s.acctWrap} ref={ref}>
      <button className={s.iconBtn} onClick={toggle}>
        🔔{visible.length > 0 && <span className={s.notifDot}>{visible.length}</span>}
      </button>
      {open && (
        <div className={s.dropdown} style={{ width: 360 }}>
          <div className={s.ddKicker}>NOTIFICATIONS</div>
          <div className={s.notifSub}>Updates and announcements from CullAndEdit</div>
          {visible.length === 0 ? <div className={s.notifEmpty}>You're all caught up.</div>
            : visible.map((n) => (
              <div key={n.id} className={s.notifCard}>
                <div className={s.notifTop}>
                  <span className={s.notifIcon}>📣</span>
                  <span className={s.notifTitle}>{n.title}</span>
                  <span className={s.notifDate}>{n.publishedAt ? new Date(n.publishedAt).toLocaleDateString() : ""}</span>
                  <button className={s.notifX} onClick={() => dismiss(n.id)}>✕</button>
                </div>
                <div className={s.notifMsg}>{n.message}</div>
                <button className={s.notifDismiss} onClick={() => dismiss(n.id)}>Dismiss</button>
              </div>
            ))}
        </div>
      )}
    </div>
  );
}
