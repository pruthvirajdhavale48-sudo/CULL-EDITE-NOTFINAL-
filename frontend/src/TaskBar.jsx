import React, { useEffect, useRef, useState } from "react";
import { api } from "./api.js";

// Global, always-mounted task widget. It polls background tasks (currently AI
// training) independently of which tab is open, so switching tabs never loses
// the task or its progress. Can be minimized to a small pill.
function fmtEta(sec) {
  if (sec == null) return null;
  sec = Math.max(0, Math.round(sec));
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60);
  return m < 60 ? `${m}m ${sec % 60}s` : `${Math.floor(m / 60)}h ${m % 60}m`;
}

export default function TaskBar({ onOpen }) {
  const [st, setSt] = useState(null);
  const [min, setMin] = useState(false);
  const [dismissed, setDismissed] = useState(0); // version marker of last dismissed run
  const alive = useRef(true);

  useEffect(() => {
    alive.current = true;
    const poll = () => api.trainProgress().then((s) => { if (alive.current) setSt(s); }).catch(() => {});
    poll();
    const iv = setInterval(poll, 1500);
    return () => { alive.current = false; clearInterval(iv); };
  }, []);

  const finished = st && !st.running && (st.phase === "done" || st.phase === "error" || st.phase === "cancelled");
  const show = st && (st.running || (finished && (st.result?.version || st.started_at) !== dismissed));

  // Reserve space at the bottom of the page so the floating widget never covers
  // page buttons (Edit / Train / Publish, etc.).
  useEffect(() => {
    const h = !show ? "0px" : (min ? "72px" : "200px");
    document.documentElement.style.setProperty("--taskbar-space", h);
    return () => document.documentElement.style.setProperty("--taskbar-space", "0px");
  }, [show, min]);

  if (!show) return null;

  const pct = st.phase === "training" ? 100 : Math.round(st.pct || 0);
  const err = st.phase === "error";
  const done = st.phase === "done";
  const cancelled = st.phase === "cancelled";
  const eta = fmtEta(st.eta);
  const title = err ? "Training failed" : cancelled ? "Training cancelled" : done ? "AI training complete" : "Training AI model";
  const sub = err ? (st.error || "See Train AI") :
    cancelled ? "You stopped this training run." :
    done ? "Model updated — publish to share with users." :
    st.phase === "scanning" ? "Scanning catalogs…" :
    st.phase === "training" ? "Training model…" :
    `Reading photos… ${st.done}/${st.total}`;

  // The section's wavelength, not a fixed gold — this bar floats over whichever screen
  // you're on, so a hardcoded hex left it the one thing that never re-themed.
  const gold = "var(--accent)";
  const wrap = {
    position: "fixed", right: 20, bottom: 20, zIndex: 9999,
    background: "var(--bg-panel)", border: "1px solid var(--border)", borderRadius: 12,
    boxShadow: "0 10px 30px rgba(0,0,0,.5)", color: "var(--text)", fontSize: 13,
  };

  if (min) {
    return (
      <div style={{ ...wrap, padding: "8px 12px", display: "flex", alignItems: "center", gap: 10, cursor: "pointer" }}
        onClick={() => setMin(false)} title="Expand task">
        <span>🧠</span>
        <span style={{ color: gold, fontWeight: 600 }}>{st.running ? `${pct}%` : (err ? "Failed" : "Done")}</span>
        {st.running && <span style={{ width: 60, height: 5, background: "#ffffff18", borderRadius: 4, overflow: "hidden" }}>
          <span style={{ display: "block", height: "100%", width: `${pct}%`, background: gold }} /></span>}
      </div>
    );
  }

  return (
    <div style={{ ...wrap, width: 320, padding: 14 }}>
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
        <span style={{ fontSize: 16 }}>{err ? "⚠️" : done ? "✅" : "🧠"}</span>
        <span style={{ fontWeight: 600, flex: 1 }}>{title}</span>
        {st.running && (
          <button onClick={() => setMin(true)} title="Minimize"
            style={{ background: "none", border: "none", color: "#aaa", cursor: "pointer", fontSize: 18, lineHeight: 1 }}>–</button>
        )}
        {finished && (
          <button onClick={() => setDismissed(st.result?.version || st.started_at)} title="Dismiss"
            style={{ background: "none", border: "none", color: "#aaa", cursor: "pointer", fontSize: 15, lineHeight: 1 }}>✕</button>
        )}
      </div>
      <div style={{ display: "flex", justifyContent: "space-between", color: "#bbb", marginBottom: 8, gap: 8 }}>
        <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{sub}</span>
        {st.running && <span style={{ color: gold, whiteSpace: "nowrap" }}>
          {pct}%{eta && st.phase === "reading" ? ` · ~${eta}` : ""}</span>}
      </div>
      {st.running && (
        <div style={{ height: 6, borderRadius: 5, background: "#ffffff14", overflow: "hidden" }}>
          {/* Both stops from the accent — the old second stop was a hardcoded gold, which
              would now smear the section hue into amber. */}
          <div style={{ height: "100%", width: `${pct}%`, transition: "width .3s",
            background: "linear-gradient(90deg, var(--accent), var(--accent-lift))" }} />
        </div>
      )}
      <div style={{ display: "flex", gap: 8, marginTop: 10 }}>
        {onOpen && (
          <button onClick={onOpen}
            style={{ flex: 1, background: "#ffffff10", border: "1px solid #333",
              color: gold, borderRadius: 8, padding: "7px 0", cursor: "pointer", fontSize: 13 }}>
            Open Train AI
          </button>
        )}
        {st.running && (
          <button onClick={() => { api.trainCancel().catch(() => {}); }}
            style={{ flex: onOpen ? "0 0 auto" : 1, background: "#ffffff08", border: "1px solid #5a2b2b",
              color: "#e78", borderRadius: 8, padding: "7px 14px", cursor: "pointer", fontSize: 13 }}>
            Cancel
          </button>
        )}
      </div>
    </div>
  );
}
