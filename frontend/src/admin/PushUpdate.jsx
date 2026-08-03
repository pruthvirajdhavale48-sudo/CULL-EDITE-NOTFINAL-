import React, { useEffect, useRef, useState } from "react";
import s from "./PushUpdate.module.css";
import { useLicense } from "../lib/licenseClient.js";
import { api } from "../api.js";
import { usePublishModel } from "../lib/modelClient.js";

const cull = typeof window !== "undefined" ? window.cullApi : undefined;

export default function PushUpdate({ adminEmail, onBack, initialTab }) {
  const [tab, setTab] = useState(initialTab || "notify");
  return (
    <div className={s.wrap}>
      <button className={s.back} onClick={onBack}>← Home</button>
      <h1 className={s.title}>🚀 Push app update</h1>
      <p className={s.sub}>Send announcements, ship an update to every user, train the AI, or build a new installer.</p>

      <div className={s.tabs}>
        <button className={tab === "notify" ? s.tabOn : s.tab} onClick={() => setTab("notify")}>📣 Notification</button>
        <button className={tab === "train" ? s.tabOn : s.tab} onClick={() => setTab("train")}>🧠 Train AI</button>
        <button className={tab === "update" ? s.tabOn : s.tab} onClick={() => setTab("update")}>⬆ Push update</button>
        <button className={tab === "build" ? s.tabOn : s.tab} onClick={() => setTab("build")}>📦 Build DMG</button>
      </div>

      {tab === "notify" && <NotifyPanel adminEmail={adminEmail} />}
      {tab === "train" && <TrainPanel />}
      {tab === "update" && <UpdatePanel adminEmail={adminEmail} />}
      {tab === "build" && <BuildPanel adminEmail={adminEmail} />}
    </div>
  );
}

function fmtEta(sec) {
  if (sec == null) return "…";
  sec = Math.max(0, Math.round(sec));
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60);
  if (m < 60) return `${m}m ${sec % 60}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
}

// The model zoo, grouped by the job each model does, with an HONEST state per model:
//   active   — weight present AND a live pipeline path reads it
//   idle     — weight present but nothing consumes it yet (declared scaffolding)
//   fallback — weight absent; a classical algorithm stands in
// The distinction matters: a model can be installed and still change no edit, and the
// admin must be able to see that rather than assume "green = it's doing something".
const ROLE_ORDER = [
  ["encoder", "Vision encoders"],
  ["culling", "Culling"],
  ["wb", "White balance & straightening"],
  ["straighten", "Straightening"],
  ["training", "Style / editing"],
  ["retouch", "Masking & retouch"],
];

function modelState(m) {
  if (!m.available) return "fallback";
  return m.consumed ? "active" : "idle";
}
const STATE_TEXT = {
  active: "active",
  idle: "installed · idle",
  fallback: "classical fallback",
};

function ModelsInUse({ zoo }) {
  if (!zoo) return null;
  const entries = Object.entries(zoo);
  const byRole = ROLE_ORDER
    .map(([key, title]) => [title, entries.filter(([, m]) => m.module === key)])
    .filter(([, list]) => list.length);
  const nActive = entries.filter(([, m]) => modelState(m) === "active").length;

  return (
    <details className={s.zoo}>
      <summary className={s.zooHead}>
        <span style={{ color: "var(--accent)", fontWeight: 600 }}>Models in use</span>
        <span className={s.zooCount}>{nActive} active · {entries.length} known</span>
      </summary>
      <div className={s.zooBody}>
        {byRole.map(([title, list]) => (
          <div key={title} className={s.zooGroup}>
            <div className={s.zooGroupTitle}>{title}</div>
            {list.map(([name, m]) => {
              const st = modelState(m);
              return (
                <div key={name} className={s.zooRow} title={m.purpose}>
                  <span className={`${s.zooDot} ${s["dot_" + st]}`} />
                  <span className={s.zooName}>{m.label || name}</span>
                  <span className={s.zooPurpose}>{m.purpose}</span>
                  <span className={`${s.zooState} ${s["st_" + st]}`}>{STATE_TEXT[st]}</span>
                </div>
              );
            })}
          </div>
        ))}
        <div className={s.zooFoot}>
          <b>active</b> = installed and read by the pipeline · <b>idle</b> = installed but
          nothing consumes it yet · <b>fallback</b> = not installed, a classical algorithm
          stands in. An idle model does not change an edit until a pipeline path is wired to
          read it.
        </div>
      </div>
    </details>
  );
}

function TrainPanel() {
  const publishModel = usePublishModel();
  const [catalogs, setCatalogs] = useState([]);
  // WHICH parts of the model this catalog should teach. All on = the old behaviour.
  // A catalog is rarely uniformly good — its WB may be exactly right while the tone was
  // rushed — so each aspect can be taught from the catalog that's actually good at it.
  // Every aspect on by default. Straightening and Cropping cost nothing on a
  // catalog without crop data — it simply reports that there was none and leaves the
  // engines on their defaults.
  const [aspects, setAspects] = useState(["wb", "exposure", "straighten", "crop", "profile"]);
  const [aspectDefs, setAspectDefs] = useState([]);
  // Rebuild = throw away the current model and fit only on the selected catalogs.
  // Merging is approximate and re-adding an included catalog is a no-op, so a model that
  // has drifted cannot otherwise be corrected.
  const [rebuild, setRebuild] = useState(false);
  const [busy, setBusy] = useState(false);
  const [prog, setProg] = useState(null);        // live progress snapshot
  const [result, setResult] = useState(null);    // { version, n_samples }
  const [msg, setMsg] = useState(null);
  const [pubBusy, setPubBusy] = useState(false);
  const [info, setInfo] = useState(null);        // current installed model manifest
  const [zoo, setZoo] = useState(null);          // /models — every declared model + status
  const poll = useRef(null);

  const loadInfo = () => api.modelInfo().then(setInfo).catch(() => {});

  const startPolling = () => {
    clearInterval(poll.current);
    poll.current = setInterval(async () => {
      try {
        const st = await api.trainProgress();
        setProg(st);
        if (!st.running && st.phase === "done" && st.result) {
          clearInterval(poll.current); setBusy(false);
          setResult(st.result); loadInfo();
          setMsg({ ok: true, text: `Trained on ${st.result.n_samples} photos. Model v${st.result.version} is live for AI edits on this machine.` });
        } else if (!st.running && st.phase === "error") {
          clearInterval(poll.current); setBusy(false);
          setMsg({ ok: false, text: st.error || "Training failed." });
        } else if (!st.running && st.phase === "cancelled") {
          clearInterval(poll.current); setBusy(false);
          setMsg({ ok: false, text: "Training cancelled." });
        }
      } catch { /* keep polling */ }
    }, 700);
  };

  // If a training is already running (started here or elsewhere), attach to it
  // so opening this tab shows the live progress instead of the idle form.
  useEffect(() => {
    loadInfo();
    api.models().then(setZoo).catch(() => setZoo(null));
    api.trainProgress().then((st) => {
      if (st?.running) { setBusy(true); setProg(st); startPolling(); }
    }).catch(() => {});
    return () => clearInterval(poll.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    // The list comes from the backend so it can never drift from what the model
    // actually has targets for.
    api.trainAspects().then((r) => setAspectDefs(r.aspects || [])).catch(() => {});
  }, []);

  function toggleAspect(k) {
    setAspects((a) => (a.includes(k) ? a.filter((x) => x !== k) : [...a, k]));
  }

  async function addCatalog() {
    const p = await cull.selectFile([{ name: "Lightroom Catalog", extensions: ["lrcat"] }]);
    if (p && !catalogs.includes(p)) setCatalogs([...catalogs, p]);
  }

  async function train() {
    setBusy(true); setMsg(null); setResult(null); setProg({ phase: "scanning", pct: 0 });
    try {
      await api.trainCatalog(catalogs, aspects, rebuild);  // starts background training
      startPolling();
    } catch (e) {
      setBusy(false); setMsg({ ok: false, text: String(e.message || e) });
    }
  }

  async function cancelTrain() {
    try { await api.trainCancel(); } catch { /* ignore */ }
  }

  // Publish the model that's actually installed. A fresh in-UI training run fills `result`;
  // but a model trained another way (e.g. a headless rebuild) is equally publishable — the
  // installed-model `info` carries the same version + sample count, and publishModel uploads
  // the file on disk regardless. So publish from `result` when present, else from `info`.
  const publishable = result || (info?.installed
    ? { version: info.version, n_samples: info.n_samples } : null);

  async function publish() {
    if (!publishable) { setMsg({ ok: false, text: "No installed model to publish." }); return; }
    setPubBusy(true); setMsg(null);
    try {
      await publishModel({ version: publishable.version, nSamples: publishable.n_samples });
      setMsg({ ok: true, text: `Published model ${publishable.version} — every user's app installs it automatically on next launch.` });
    } catch (e) {
      setMsg({ ok: false, text: String(e.message || e) });
    } finally { setPubBusy(false); }
  }

  const phaseLabel = prog && ({
    scanning: "Scanning catalogs…",
    reading: prog.total ? `Reading photos… ${prog.done}/${prog.total}` : "Reading photos…",
    training: "Training model…",
    done: "Done", error: "Error",
  }[prog.phase] || prog.message || "Working…");

  return (
    <div className={s.panel}>
      <p className={s.hint}>Train the AI on your own edited Lightroom catalogs (needs Smart Previews). It learns your WB, tone and exposure style, then improves AI edits for everyone. Roughly <b>~0.3s per photo</b> (a 300-photo catalog ≈ 1½ min).</p>

      {info?.version > 0 && (
        <div style={{ margin: "0 0 16px", padding: "12px 14px", borderRadius: 10,
          background: "#ffffff08", border: "1px solid #2c2c2c", fontSize: 13 }}>
          <div style={{ color: "var(--accent)", fontWeight: 600, marginBottom: 6 }}>Current AI model</div>
          <div style={{ display: "grid", gridTemplateColumns: "auto 1fr", gap: "3px 12px", color: "#cfcfcf" }}>
            <span style={{ opacity: 0.65 }}>Photos trained</span><span><b>{(info.n_samples || 0).toLocaleString()}</b></span>
            <span style={{ opacity: 0.65 }}>Catalogs</span><span>{(info.catalogs || []).join(", ") || "—"}</span>
            <span style={{ opacity: 0.65 }}>Trained</span><span>{info.trained_at || "—"}</span>
            <span style={{ opacity: 0.65 }}>Version</span><span>{info.version}{info.installed ? " · installed" : ""}</span>
          </div>
        </div>
      )}

      <ModelsInUse zoo={zoo} />

      {/* WHAT to teach, before WHAT FROM. Unticked aspects keep their existing weights
          exactly — training WB from a catalog does not drag its tone along. */}
      <label className={s.label}>What to train</label>
      <div className={s.aspects}>
        {aspectDefs.map((a) => (
          <button key={a.key} type="button"
            className={`${s.aspect} ${aspects.includes(a.key) ? s.aspectOn : ""}`}
            onClick={() => toggleAspect(a.key)} aria-pressed={aspects.includes(a.key)}>
            <span className={s.aspectTop}>
              <span className={s.aspectBox}>{aspects.includes(a.key) ? "✓" : ""}</span>
              <span className={s.aspectName}>{a.label}</span>
              {/* Crop & Straightening trains no SLIDERS — it learns how far you rotate
                  and how tight you crop, and feeds the geometric engines. A "0" badge
                  would read as "trains nothing", which is the opposite of true. */}
              <span className={s.aspectN}>{a.n_targets > 0 ? a.n_targets : "—"}</span>
            </span>
            <span className={s.aspectHint}>{a.hint}</span>
          </button>
        ))}
      </div>
      {aspects.length > 0 && aspects.length < aspectDefs.length && (
        <div className={s.aspectNote}>
          Only the ticked parts are updated — everything else keeps the model it has now.
        </div>
      )}

      <label className={s.label}>Training catalogs (.lrcat)</label>
      <div className={s.fileRow}>
        <button className={s.ghost} onClick={addCatalog}>＋ Add catalog…</button>
        <span className={s.fileName}>{catalogs.length ? `${catalogs.length} selected` : "None selected"}</span>
      </div>
      {catalogs.map((c) => (
        <div key={c} className={s.fileName} style={{ fontSize: 12, opacity: 0.75 }}>• {c.split("/").pop()}</div>
      ))}
      <label className={`${s.rebuildRow} ${rebuild ? s.rebuildOn : ""}`}>
        <input type="checkbox" checked={rebuild} onChange={(e) => setRebuild(e.target.checked)} />
        <span>
          <b>Rebuild from scratch</b> — discard the current model and train only on the
          catalogs above. Normally a catalog is <i>added</i> to the model, and re-adding one
          already listed does nothing; tick this to start clean.
        </span>
      </label>

      {!busy && (
        <button className={s.gold} disabled={!catalogs.length || !aspects.length} onClick={train}>
          {rebuild ? "Rebuild model" : (aspects.length === 3 ? "Train model" : `Train ${aspects.length} of 3`)}
        </button>
      )}

      {busy && prog && (
        <div style={{ marginTop: 14 }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13, marginBottom: 6 }}>
            <span>{phaseLabel}</span>
            <span style={{ opacity: 0.7 }}>
              {Math.round(prog.pct || 0)}%{prog.eta ? ` · ~${fmtEta(prog.eta)} left` : (prog.phase === "training" ? " · finishing" : "")}
            </span>
          </div>
          <div style={{ height: 8, borderRadius: 6, background: "#ffffff18", overflow: "hidden" }}>
            <div style={{ height: "100%", width: `${prog.phase === "training" ? 100 : (prog.pct || 0)}%`,
              background: "linear-gradient(90deg, var(--accent), var(--accent-lift))", transition: "width .3s" }} />
          </div>
          <button className={s.ghost} onClick={cancelTrain} style={{ marginTop: 12 }}>
            {prog.message === "Cancelling…" ? "Cancelling…" : "Cancel training"}
          </button>
        </div>
      )}

      {publishable && !busy && (
        <>
          <button className={s.gold} disabled={pubBusy} onClick={publish} style={{ marginTop: 12 }}>
            {pubBusy ? "Publishing…" : "🚀 Publish to all users"}
          </button>
          {!result && (
            <div className={s.hint} style={{ marginTop: 6 }}>
              Publishes the installed model (v{publishable.version} ·{" "}
              {(publishable.n_samples || 0).toLocaleString()} photos) to every user.
            </div>
          )}
        </>
      )}
      {msg && <div className={msg.ok ? s.ok : s.err} style={{ marginTop: 10 }}>{msg.text}</div>}
    </div>
  );
}

function NotifyPanel({ adminEmail }) {
  const lic = useLicense();
  const [title, setTitle] = useState(""); const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false); const [msg, setMsg] = useState(null);
  async function publish() {
    setBusy(true); setMsg(null);
    try {
      const r = await lic.publishBroadcast({ title, message, kind: "broadcast" });
      setMsg(r?.ok ? { ok: true, text: "Published to every user's notification bell." } : { ok: false, text: r?.error || "Failed." });
      if (r?.ok) { setTitle(""); setMessage(""); }
    } finally { setBusy(false); }
  }
  return (
    <div className={s.panel}>
      <p className={s.hint}>Appears instantly in every user's 🔔 notifications.</p>
      <label className={s.label}>Title</label>
      <input className={s.input} placeholder="e.g. New presets available" value={title} onChange={(e) => setTitle(e.target.value)} />
      <label className={s.label}>Message</label>
      <textarea className={s.input} rows={4} placeholder="What's new…" value={message} onChange={(e) => setMessage(e.target.value)} />
      <button className={s.gold} disabled={busy || !title.trim() || !message.trim()} onClick={publish}>{busy ? "Publishing…" : "Publish notification"}</button>
      {msg && <div className={msg.ok ? s.ok : s.err}>{msg.text}</div>}
    </div>
  );
}

function UpdatePanel({ adminEmail }) {
  const lic = useLicense();
  const [version, setVersion] = useState(""); const [changelog, setChangelog] = useState("");
  const [file, setFile] = useState(null); const [busy, setBusy] = useState(false);
  const [pct, setPct] = useState(0); const [msg, setMsg] = useState(null);

  // Auto-fill version + changelog from the app / repo.
  useEffect(() => {
    cull?.releaseInfo?.().then((r) => {
      if (r?.version && !version) setVersion(r.version);
      if (r?.changelog && !changelog) setChangelog(r.changelog);
    }).catch(() => {});
  }, []);

  async function selectDmg() {
    const p = await cull.selectFile([{ name: "Installers", extensions: ["dmg", "zip"] }]);
    if (!p) return;
    setFile(p);
    // Auto-detect the version from the installer filename (e.g. CullAndEdit-0.2.0-arm64.dmg).
    const m = p.split("/").pop().match(/(\d+\.\d+\.\d+)/);
    if (m) setVersion(m[1]);
  }
  async function ship() {
    setBusy(true); setMsg(null); setPct(0);
    try {
      const fileName = file.split("/").pop();
      // 1) Ask the Edge Function for a short-lived signed upload URL (admin-verified server-side).
      const up = await lic.uploadUrl({ version, fileName });
      if (!up?.ok) { setMsg({ ok: false, text: up?.error || "Could not get upload URL." }); return; }
      // 2) Stream the local installer straight to storage from the main process (no secrets).
      setPct(10);
      const put = await cull.uploadFile({ filePath: file, uploadUrl: up.uploadUrl });
      if (!put?.ok) { setMsg({ ok: false, text: put?.error || "Upload failed." }); return; }
      setPct(90);
      // 3) Publish the release row so every app sees the new version.
      const rel = await lic.publishRelease({ version, changelog, downloadUrl: up.publicUrl, platform: "darwin-arm64" });
      setPct(100);
      setMsg(rel?.ok ? { ok: true, text: `Update ${version} shipped — users will be prompted to download.` } : { ok: false, text: rel?.error || "Publish failed." });
    } finally { setBusy(false); }
  }
  return (
    <div className={s.panel}>
      <p className={s.hint}>Version &amp; changelog are filled in automatically — just pick the installer and ship. Edit them if you want.</p>
      <label className={s.label}>Version <span style={{ color: "var(--accent)" }}>· auto</span></label>
      <input className={s.input} placeholder="e.g. 0.2.0" value={version} onChange={(e) => setVersion(e.target.value)} />
      <label className={s.label}>Changelog <span style={{ color: "var(--accent)" }}>· auto</span></label>
      <textarea className={s.input} rows={4} placeholder="Auto-generated from recent changes…" value={changelog} onChange={(e) => setChangelog(e.target.value)} />
      <label className={s.label}>Installer (.dmg / .zip)</label>
      <div className={s.fileRow}>
        <button className={s.ghost} onClick={selectDmg}>Choose file…</button>
        <span className={s.fileName}>{file ? file.split("/").pop() : "No file selected"}</span>
      </div>
      {pct > 0 && pct < 100 && <div className={s.bar}><div className={s.barFill} style={{ width: pct + "%" }} /></div>}
      <button className={s.gold} disabled={busy || !version.trim() || !file} onClick={ship}>{busy ? "Shipping…" : "Ship update to all users"}</button>
      {msg && <div className={msg.ok ? s.ok : s.err}>{msg.text}</div>}
    </div>
  );
}

function BuildPanel({ adminEmail }) {
  const [busy, setBusy] = useState(false); const [log, setLog] = useState([]); const [done, setDone] = useState(null);
  useEffect(() => {
    if (!cull?.onDmgBuildLog) return;
    return cull.onDmgBuildLog((line) => setLog((l) => [...l.slice(-200), line]));
  }, []);
  async function build() {
    setBusy(true); setLog([]); setDone(null);
    try {
      const r = await cull.buildDmg({ adminEmail });
      setDone(r?.ok ? { ok: true, path: r.output } : { ok: false, text: r?.error || "Build failed." });
    } finally { setBusy(false); }
  }
  return (
    <div className={s.panel}>
      <p className={s.hint}>Package the current app into a macOS <b>.dmg</b> installer with electron-builder. The output can then be shipped from the “Push update” tab.</p>
      <button className={s.gold} disabled={busy} onClick={build}>{busy ? "Building… (this can take a few minutes)" : "Build DMG"}</button>
      {log.length > 0 && <pre className={s.log}>{log.join("\n")}</pre>}
      {done && (done.ok
        ? <div className={s.ok}>Built: {done.path}{done.path && <button className={s.ghost} style={{ marginLeft: 10 }} onClick={() => cull.revealFolder(done.path)}>Reveal</button>}</div>
        : <div className={s.err}>{done.text}</div>)}
    </div>
  );
}
