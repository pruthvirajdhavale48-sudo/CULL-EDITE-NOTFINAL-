import React, { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import s from "./RetouchPanel.module.css";

const SLIDERS = [
  { key: "skin_strength", label: "Skin Strength", hint: "Acne / blemish / spot removal" },
  { key: "hair_cleanup", label: "Hair Cleanup", hint: "Flyaway & stray hairs" },
  { key: "texture_preserve", label: "Texture Preserve", hint: "Keep pores — never plastic" },
  { key: "natural_look", label: "Natural Look", hint: "Pull back toward the original" },
  { key: "shine_reduction", label: "Shine Reduction", hint: "Tame hotspots on skin" },
];
const DEFAULTS = { skin_strength: 55, hair_cleanup: 50, texture_preserve: 75, natural_look: 80, shine_reduction: 45 };

// Friendly labels + the order models appear in the status list.
const MODELS = [
  ["mirrorppr", "MirrorPPR · skin"], ["firered", "FireRed · hair"], ["sam2", "SAM2 · masks"],
  ["bisenet", "BiSeNet · parsing"], ["lama", "LaMa · inpaint"],
  ["codeformer", "CodeFormer · restore"], ["realesrgan", "RealESRGAN · upscale"],
];

export default function RetouchPanel({ onSlidersChange }) {
  const [status, setStatus] = useState(null);
  const [sliders, setSliders] = useState(DEFAULTS);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState(null);
  const poll = useRef(null);

  const load = useCallback(() => { api.retouchStatus().then(setStatus).catch(() => {}); }, []);
  useEffect(() => { load(); }, [load]);
  // Report slider values up so a host page can run retouch with them.
  useEffect(() => { onSlidersChange?.(sliders); }, [sliders, onSlidersChange]);

  // While a download runs, poll status so availability flips live.
  useEffect(() => {
    const running = status?.download?.running;
    if (running && !poll.current) {
      poll.current = setInterval(load, 2000);
    } else if (!running && poll.current) {
      clearInterval(poll.current); poll.current = null;
    }
    return () => { if (poll.current && !running) { clearInterval(poll.current); poll.current = null; } };
  }, [status?.download?.running, load]);

  const set = (k, v) => setSliders((s0) => ({ ...s0, [k]: v }));

  async function download() {
    setBusy(true); setMsg(null);
    try { await api.retouchDownload(); setMsg("Downloading models…"); load(); }
    catch (e) { setMsg("Download failed: " + (e?.message || e)); }
    finally { setBusy(false); }
  }

  const models = status?.models || {};
  const skinMsg = status?.skin?.message || "—";
  const anyMissing = MODELS.some(([k]) => k !== "mirrorppr" && models[k] && !models[k].present);

  return (
    <div className={s.panel}>
      <div className={s.head}>
        <div>
          <div className={s.title}>AI Retouch</div>
          <div className={s.sub}>Natural skin · pores preserved · identity locked</div>
        </div>
        <span className={s.backend} title="Selected compute backend">
          {status?.backend || "…"}
        </span>
      </div>

      {/* model status — honest: distinguishes "runs here" from "downloaded but can't run here" */}
      <div className={s.models}>
        {MODELS.map(([key, label]) => {
          const m = models[key];
          const runs = key === "mirrorppr" ? status?.skin?.available : m?.runs_here;
          const present = key === "mirrorppr" ? status?.skin?.available : m?.present;
          const unverified = m && m.verified_source === false && !present;
          const state = runs ? "ready"
            : present ? (m?.note || "downloaded")     // on disk but not runnable here
            : unverified ? "unverified src" : "not installed";
          return (
            <div key={key} className={`${s.model} ${runs ? s.on : present ? s.warn : ""}`}>
              <span className={s.dot} />
              <span className={s.mLabel}>{label}</span>
              <span className={s.mState}>{state}</span>
            </div>
          );
        })}
      </div>
      <div className={s.skinNote}>{skinMsg}</div>

      {anyMissing && (
        <button className={s.dl} onClick={download}
          disabled={busy || status?.download?.running}>
          {status?.download?.running ? "Downloading models…" : "↓ Download models"}
        </button>
      )}

      {/* the five sliders */}
      <div className={s.sliders}>
        {SLIDERS.map(({ key, label, hint }) => (
          <div key={key} className={s.row}>
            <div className={s.rowTop}>
              <span className={s.sLabel}>{label}</span>
              <span className={s.val}>{sliders[key]}</span>
            </div>
            <input className={s.range} type="range" min={0} max={100} value={sliders[key]}
              onChange={(e) => set(key, +e.target.value)}
              style={{ "--fill": `${sliders[key]}%` }} />
            <div className={s.sHint}>{hint}</div>
          </div>
        ))}
      </div>

      {msg && <div className={s.msg}>{msg}</div>}
      <div className={s.foot}>
        Skin &amp; hair cleanup run on every machine via a built-in, texture-preserving engine —
        confined to detected faces, never the background. Dropping MirrorPPR / a GPU-class machine
        upgrades those two steps automatically; nothing else changes.
      </div>
    </div>
  );
}
