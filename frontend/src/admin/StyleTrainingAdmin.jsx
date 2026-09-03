/**
 * Dedicated Admin Page for Style Model Training
 * Separated from PushUpdate for better visibility and future expansion.
 */
import React, { useEffect, useRef, useState } from "react";
import s from "./StyleTrainingAdmin.module.css";
import CatalogQuality from "./CatalogQuality.jsx";
import { api, dialogs } from "../api.js";
import { usePublishModel } from "../lib/modelClient.js";

export default function StyleTrainingAdmin({ adminEmail, onBack }) {
  const publishModel = usePublishModel();
  const [tab, setTab] = useState("train");
  const [catalogs, setCatalogs] = useState([]);
  const [aspects, setAspects] = useState(["wb", "exposure", "straighten", "crop", "profile"]);
  const [aspectDefs, setAspectDefs] = useState([]);
  const [rebuild, setRebuild] = useState(false);
  const [modelType, setModelType] = useState("full"); // "full" | "fast"
  const [busy, setBusy] = useState(false);
  const [prog, setProg] = useState(null);
  const [result, setResult] = useState(null);
  const [msg, setMsg] = useState(null);
  const [pubBusy, setPubBusy] = useState(false);
  const [info, setInfo] = useState(null);
  const [zoo, setZoo] = useState(null);
  const poll = useRef(null);

  // Validation state
  const [valBusy, setValBusy] = useState(false);
  const [valResult, setValResult] = useState(null);
  const [valReport, setValReport] = useState(null);
  const [valTestCatalogs, setValTestCatalogs] = useState([]);
  const [valPresetId, setValPresetId] = useState("");
  const [availablePresets, setAvailablePresets] = useState([]);
  const [valJobId, setValJobId] = useState(null);
  const [valProg, setValProg] = useState(null);

  const MODEL_CONFIGS = {
    full: {
      id: "full",
      label: "Full Model (DINOv2-Large + SigLIP2-Large + V4)",
      features: 2131,
      dinov2: "dinov2-large",
      siglip2: "siglip2-large",
      v4: true,
      estSpeed: "~1.8s/img",
      desc: "Highest accuracy, uses both large vision encoders",
    },
    fast: {
      id: "fast",
      label: "Fast Model (DINOv2-Base + V4)",
      features: 979,
      dinov2: "dinov2-base",
      siglip2: null,
      v4: true,
      estSpeed: "~0.34s/img (5.3× faster)",
      desc: "5.3× faster, 54% fewer features, minimal accuracy loss",
    },
  };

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

  useEffect(() => {
    loadInfo();
    api.models().then(setZoo).catch(() => setZoo(null));
    api.trainProgress().then((st) => {
      if (st?.running) { setBusy(true); setProg(st); startPolling(); }
    }).catch(() => {});
    
    // Load available presets for validation
    api.listPresets().then((presets) => {
      setAvailablePresets(presets.filter(p => p.active || p.kind === "user"));
    }).catch(() => {});
    
    return () => clearInterval(poll.current);
  }, []);

  useEffect(() => {
    api.trainAspects().then((r) => setAspectDefs(r.aspects || [])).catch(() => {});
  }, []);

  function toggleAspect(k) {
    setAspects((a) => (a.includes(k) ? a.filter((x) => x !== k) : [...a, k]));
  }

  async function addCatalog() {
    const p = await dialogs.selectFile([{ name: "Lightroom Catalog", extensions: ["lrcat"] }]);
    if (p && !catalogs.includes(p)) setCatalogs([...catalogs, p]);
  }

  async function train() {
    setBusy(true); setMsg(null); setResult(null); setProg({ phase: "scanning", pct: 0 });
    try {
      const cfg = MODEL_CONFIGS[modelType];
      // Pass modelType as an additional parameter to the backend
      // The backend will need to support this via a new parameter or schema version
      await api.trainCatalog(catalogs, aspects, rebuild, modelType);
      setMsg({ ok: true, text: `Training started (${cfg.label}).` });
      startPolling();
    } catch (e) {
      setBusy(false); setMsg({ ok: false, text: String(e.message || e) });
    }
  }

  async function cancelTrain() {
    try { await api.trainCancel(); } catch { /* ignore */ }
  }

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

  // Validation functions
  async function runValidation() {
    if (!valTestCatalogs.length) { setMsg({ ok: false, text: "Select test catalogs first." }); return; }
    if (!valPresetId) { setMsg({ ok: false, text: "Select a preset for validation." }); return; }
    if (!info?.installed) { setMsg({ ok: false, text: "No installed model to validate against." }); return; }
    if (!catalogs.length) { setMsg({ ok: false, text: "No training catalogs selected. Go to the Train tab and add catalogs first (required for leakage check)." }); return; }
    
    console.log("[VALIDATION] Starting validation with:", { valTestCatalogs, valPresetId, installedModelVersion: info?.version });
    setValBusy(true); setValResult(null); setValReport(null); setValJobId(null); setMsg({ ok: true, text: "Starting validation gate..." });
    try {
      // Start validation (returns immediately with job_id)
      const startRes = await api.runValidation({
        test_catalogs: valTestCatalogs,
        train_catalogs: catalogs,
        preset_id: valPresetId,
        current_model: String(info.version),
      });
      console.log("[VALIDATION] Start response:", startRes);
      if (!startRes.ok) throw new Error(startRes.error);
      
      const jobId = startRes.job_id;
      console.log("[VALIDATION] Got job_id:", jobId);
      setValJobId(jobId);
      setMsg({ ok: true, text: "Validation started, waiting for progress..." });
      
      // Poll progress with job_id
      const pollProgress = async () => {
        while (true) {
          const prog = await api.validationProgress(jobId);
          console.log("[VALIDATION] Progress:", prog);
          setValProg(prog);
          if (prog.status !== "running" && prog.status !== "queued") {
            if (prog.status === "completed" && prog.result) {
              setValResult(prog.result);
              if (prog.result.overall_pass) {
                setMsg({ ok: true, text: "Validation PASSED — model ready for larger-scale training." });
              } else {
                setMsg({ ok: false, text: `Validation FAILED: ${prog.result.fail_reasons.join("; ")}` });
              }
            } else if (prog.status === "failed") {
              throw new Error(prog.error || "Validation failed");
            } else if (prog.status === "cancelled") {
              setMsg({ ok: false, text: "Validation cancelled." });
            }
            break;
          }
          // Update message with current stage and progress
          const pct = Math.round(prog.progress * 100);
          setMsg({ ok: true, text: `${prog.message || `Validation: ${prog.stage}...`} (${pct}%)` });
          await new Promise(r => setTimeout(r, 1000));
        }
        setValBusy(false);
        setValJobId(null);
        setValProg(null);
      };
      pollProgress();
    } catch (e) {
      console.error("[VALIDATION] Error:", e);
      setMsg({ ok: false, text: String(e.message || e) });
      setValBusy(false);
    }
  }

  async function cancelValidation() {
    if (!valJobId) return;
    try {
      await api.cancelValidation(valJobId);
      setMsg({ ok: true, text: "Validation cancelled." });
    } catch (e) {
      setMsg({ ok: false, text: String(e.message || e) });
    }
    setValBusy(false);
    setValJobId(null);
    setValProg(null);
  }

  async function exportReport() {
    if (!valResult) { setMsg({ ok: false, text: "No validation result to export." }); return; }
    try {
      const blob = await api.exportValidationReport(valResult.test_set_id);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `validation_report_${valResult.test_set_id}.txt`;
      a.click();
      URL.revokeObjectURL(url);
      setMsg({ ok: true, text: "Report downloaded." });
    } catch (e) {
      setMsg({ ok: false, text: String(e.message || e) });
    }
  }

  async function addValCatalog() {
    const p = await dialogs.selectFile([{ name: "Lightroom Catalog", extensions: ["lrcat"] }]);
    if (p && !valTestCatalogs.includes(p)) setValTestCatalogs([...valTestCatalogs, p]);
  }

  const phaseLabel = prog && ({
    scanning: "Scanning catalogs…",
    reading: prog.total ? `Reading photos… ${prog.done}/${prog.total}` : "Reading photos…",
    training: "Training model…",
    done: "Done", error: "Error",
  }[prog.phase] || prog.message || "Working…");

  const cfg = MODEL_CONFIGS[modelType];

  // Validation Section Component
  function ValidationSection({
    valBusy, valResult, valReport, valTestCatalogs, setValTestCatalogs,
    valPresetId, setValPresetId, availablePresets, trainCatalogs,
    installedModelVersion, onRunValidation, onExportReport, onAddValCatalog,
    msg, setMsg
  }) {
    return (
      <div className={s.valWrap}>
        <div className={s.valHeader}>
          <h3 className={s.sectionTitle}>✅ Validation Gate: PRESET_AWARE_RESIDUAL_V2</h3>
          <p className={s.valSub}>
            Compares PRESET_ONLY · CURRENT_PRODUCTION_MODEL · PRESET_AWARE_RESIDUAL_V2 
            on a fixed unseen test set. No leakage. Real PASS/FAIL.
          </p>
        </div>

        <div className={s.valSection}>
          <h4 className={s.valSubTitle}>Test Dataset</h4>
          <div className={s.valRow}>
            <button className={s.addBtn} onClick={onAddValCatalog}>＋ Add test catalog…</button>
            <span className={s.fileName}>{valTestCatalogs.length ? `${valTestCatalogs.length} selected` : "None selected"}</span>
          </div>
          {valTestCatalogs.map((c) => (
            <div key={c} className={s.fileItem}>• {c.split("/").pop()}</div>
          ))}
          <p className={s.valNote}>
            Test catalogs MUST be completely disjoint from training catalogs (above). 
            The system will verify no image/burst/event overlap.
          </p>
        </div>

        <div className={s.valSection}>
          <h4 className={s.valSubTitle}>Preset</h4>
          <select 
            className={s.valSelect} 
            value={valPresetId} 
            onChange={(e) => setValPresetId(e.target.value)}
            disabled={valBusy}
          >
            <option value="">— Select preset —</option>
            {availablePresets.map(p => (
              <option key={p.id} value={p.id}>{p.name} ({p.adjustments} adjustments)</option>
            ))}
          </select>
          <p className={s.valNote}>
            The preset to evaluate. Validation compares AI corrections against this preset baseline.
          </p>
        </div>

        <div className={s.valSection}>
          <h4 className={s.valSubTitle}>Current Production Model</h4>
          <div className={s.valInfo}>
            {installedModelVersion ? (
              <span>Version: v{installedModelVersion} (installed)</span>
            ) : (
              <span className={s.err}>No installed model found. Train a model first.</span>
            )}
          </div>
        </div>

        {!valBusy && !valJobId && (
          <button 
            className={`${s.valBtn} ${valTestCatalogs.length && valPresetId && installedModelVersion ? "" : s.valBtnDisabled}`}
            disabled={!valTestCatalogs.length || !valPresetId || !installedModelVersion}
            onClick={onRunValidation}
          >
            🧪 Run Validation Test
          </button>
        )}

        {valBusy && valJobId && (
          <div className={s.valProgress}>
            <div className={s.valProgressBar}>
              <div className={s.valProgressFill} style={{ width: `${Math.round(valProg?.progress * 100 || 0)}%` }} />
            </div>
            <div className={s.valProgressInfo}>
              <p className={s.valProgressText}>{valProg?.message || `Validation: ${valProg?.stage || "initializing"}...`}</p>
              <p className={s.valProgressDetail}>
                {valProg?.completed_items && valProg?.total_items 
                  ? `${valProg.completed_items} / ${valProg.total_items} ${valProg.current_item ? `(${valProg.current_item})` : ""}`
                  : ""
                }
              </p>
            </div>
            <button className={s.cancelBtn} onClick={cancelValidation}>
              Cancel Validation
            </button>
          </div>
        )}

        {(valJobId && !valBusy) && (
          <div className={s.valProgress}>
            <p className={s.valProgressText}>Validation completed.</p>
            <button className={s.cancelBtn} onClick={onRunValidation}>
              Run New Validation
            </button>
          </div>
        )}

        {valResult && (
          <div className={`${s.valResult} ${valResult.overall_pass ? s.valPass : s.valFail}`}>
            <div className={s.valResultHeader}>
              <span className={s.valResultIcon}>
                {valResult.overall_pass ? "✅" : "❌"}
              </span>
              <h4>{valResult.overall_pass ? "RESULT: PASS" : "RESULT: FAIL"}</h4>
            </div>
            {valResult.overall_pass && (
              <p className={s.valStatus}>MODEL STATUS: READY FOR LARGER-SCALE TRAINING</p>
            )}
            {!valResult.overall_pass && valResult.fail_reasons.length > 0 && (
              <ul className={s.valFailList}>
                {valResult.fail_reasons.map((r, i) => (
                  <li key={i}>{r}</li>
                ))}
              </ul>
            )}

            <div className={s.valMetricsGrid}>
              <div className={s.valMetricCard}>
                <h5>White Balance</h5>
                <table className={s.valMetricTable}>
                  <thead>
                    <tr><th>Metric</th><th>V2</th><th>Current</th><th>Preset</th><th>Δ vs Current</th></tr>
                  </thead>
                  <tbody>
                    {Object.entries(valResult.v2_wb_metrics || {}).map(([k, v]) => {
                      const cur = valResult.current_wb_metrics?.[k] ?? 0;
                      const pre = valResult.preset_wb_metrics?.[k] ?? 0;
                      const imp = cur > 0 ? ((cur - v) / cur * 100).toFixed(1) : "—";
                      return (
                        <tr key={k}>
                          <td>{k}</td>
                          <td>{typeof v === 'number' ? v.toFixed(1) : v}</td>
                          <td>{typeof cur === 'number' ? cur.toFixed(1) : cur}</td>
                          <td>{typeof pre === 'number' ? pre.toFixed(1) : pre}</td>
                          <td className={imp !== "—" && !imp.startsWith("-") ? s.impPos : s.impNeg}>{imp}%</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className={s.valMetricCard}>
                <h5>Basic Settings</h5>
                <table className={s.valMetricTable}>
                  <thead>
                    <tr><th>Metric</th><th>V2</th><th>Current</th><th>Preset</th><th>Δ vs Current</th></tr>
                  </thead>
                  <tbody>
                    {Object.entries(valResult.v2_basic_metrics || {}).map(([k, v]) => {
                      const cur = valResult.current_basic_metrics?.[k] ?? 0;
                      const pre = valResult.preset_basic_metrics?.[k] ?? 0;
                      const imp = cur > 0 ? ((cur - v) / cur * 100).toFixed(1) : "—";
                      return (
                        <tr key={k}>
                          <td>{k}</td>
                          <td>{typeof v === 'number' ? v.toFixed(3) : v}</td>
                          <td>{typeof cur === 'number' ? cur.toFixed(3) : cur}</td>
                          <td>{typeof pre === 'number' ? pre.toFixed(3) : pre}</td>
                          <td className={imp !== "—" && !imp.startsWith("-") ? s.impPos : s.impNeg}>{imp}%</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <div className={s.valActions}>
              <button className={s.valExportBtn} onClick={onExportReport}>
                📄 Export Validation Report
              </button>
            </div>

            <details className={s.valDetails}>
              <summary>Per-Camera Breakdown</summary>
              <table className={s.valMetricTable}>
                <thead>
                  <tr><th>Camera</th><th>V2 Temp MAE</th><th>Current Temp MAE</th><th>Samples</th></tr>
                </thead>
                <tbody>
                  {Object.entries(valResult.per_camera_v2 || {}).map(([cam, m]) => (
                    <tr key={cam}>
                      <td>{cam}</td>
                      <td>{m.temp_mae?.toFixed(1) ?? "—"}</td>
                      <td>{valResult.per_camera_current?.[cam]?.temp_mae?.toFixed(1) ?? "—"}</td>
                      <td>{m.n_samples}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>

            <details className={s.valDetails}>
              <summary>Per-Lighting Condition Breakdown</summary>
              <table className={s.valMetricTable}>
                <thead>
                  <tr><th>Condition</th><th>V2 Temp MAE</th><th>Current Temp MAE</th><th>Samples</th></tr>
                </thead>
                <tbody>
                  {Object.entries(valResult.per_lighting_v2 || {}).map(([cond, m]) => (
                    <tr key={cond}>
                      <td>{cond}</td>
                      <td>{m.temp_mae?.toFixed(1) ?? "—"}</td>
                      <td>{valResult.per_lighting_current?.[cond]?.temp_mae?.toFixed(1) ?? "—"}</td>
                      <td>{m.n_samples}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>

            <details className={s.valDetails}>
              <summary>Integrity Checks</summary>
              <ul className={s.valCheckList}>
                <li className={valResult.dataset_integrity_pass ? s.checkPass : s.checkFail}>
                  Dataset Integrity: {valResult.dataset_integrity_pass ? "PASS" : "FAIL"}
                </li>
                <li className={valResult.no_leakage_pass ? s.checkPass : s.checkFail}>
                  No Leakage: {valResult.no_leakage_pass ? "PASS" : "FAIL"}
                </li>
                <li className={valResult.camera_exif_availability ? s.checkPass : s.checkFail}>
                  Camera EXIF Available: {valResult.camera_exif_availability ? "PASS" : "FAIL"}
                </li>
                <li className={valResult.preset_vector_availability ? s.checkPass : s.checkFail}>
                  Preset Vector Available: {valResult.preset_vector_availability ? "PASS" : "FAIL"}
                </li>
                <li className={valResult.ground_truth_availability ? s.checkPass : s.checkFail}>
                  Ground Truth Available: {valResult.ground_truth_availability ? "PASS" : "FAIL"}
                </li>
                <li className={valResult.wb_overall_improves_vs_current ? s.checkPass : s.checkFail}>
                  WB Improves vs Current: {valResult.wb_overall_improves_vs_current ? "PASS" : "FAIL"}
                </li>
                <li className={valResult.basic_overall_improves_vs_current ? s.checkPass : s.checkFail}>
                  Basic Improves vs Current: {valResult.basic_overall_improves_vs_current ? "PASS" : "FAIL"}
                </li>
                <li className={valResult.wb_better_than_preset && valResult.basic_better_than_preset ? s.checkPass : s.checkFail}>
                  Better than Preset-Only: {valResult.wb_better_than_preset && valResult.basic_better_than_preset ? "PASS" : "FAIL"}
                </li>
                <li className={valResult.no_severe_camera_regression ? s.checkPass : s.checkFail}>
                  No Severe Camera Regression: {valResult.no_severe_camera_regression ? "PASS" : "FAIL"}
                </li>
                <li className={valResult.no_severe_lighting_regression ? s.checkPass : s.checkFail}>
                  No Severe Lighting Regression: {valResult.no_severe_lighting_regression ? "PASS" : "FAIL"}
                </li>
                <li className={valResult.manual_review_possible ? s.checkPass : s.checkFail}>
                  Manual Review Possible: {valResult.manual_review_possible ? "PASS" : "FAIL"}
                </li>
              </ul>
            </details>
          </div>
        )}
      </div>
    );
  }

  return (
    <div className={s.wrap}>
      <button className={s.back} onClick={onBack}>← Home</button>
      <div className={s.header}>
        <span className={s.emoji}>🧠</span>
        <h1 className={s.title}>Style Model Training</h1>
      </div>
      <p className={s.sub}>Train the AI on your Lightroom catalogs. Choose model architecture, aspects, and catalogs.</p>

      {/* Tab Navigation */}
      <div className={s.tabNav}>
        <button className={`${s.tabBtn} ${tab === "train" ? s.tabActive : ""}`} onClick={() => setTab("train")}>
          🏋️ Train
        </button>
        <button className={`${s.tabBtn} ${tab === "validate" ? s.tabActive : ""}`} onClick={() => setTab("validate")}>
          ✅ Validate
        </button>
      </div>

      {tab === "train" && (
        <>
          {info?.version > 0 && (
            <div className={s.currentModel}>
              <div className={s.currentLabel}>Current AI Model</div>
              <div className={s.currentGrid}>
                <div><span className={s.key}>Photos</span><span className={s.val}>{(info.n_samples || 0).toLocaleString()}</span></div>
                <div><span className={s.key}>Catalogs</span><span className={s.val}>{(info.catalogs || []).join(", ") || "—"}</span></div>
                <div><span className={s.key}>Trained</span><span className={s.val}>{info.trained_at || "—"}</span></div>
                <div><span className={s.key}>Version</span><span className={s.val}>{info.version}{info.installed ? " · installed" : ""}</span></div>
              </div>
            </div>
          )}

          <div className={s.section}>
            <h3 className={s.sectionTitle}>🏗 Model Configuration</h3>
            <div className={s.modelSelector}>
              {Object.entries(MODEL_CONFIGS).map(([key, cfg]) => (
                <label key={key} className={`${s.modelCard} ${modelType === key ? s.selected : ""}`}>
                  <input type="radio" name="modelType" value={key} checked={modelType === key}
                    onChange={(e) => setModelType(e.target.value)} />
                  <div className={s.modelInfo}>
                    <div className={s.modelLabel}>{cfg.label}</div>
                    <div className={s.modelSpecs}>
                      <span>🧠 {cfg.features} features</span>
                      <span>⚡ {cfg.estSpeed}</span>
                    </div>
                    <div className={s.modelDesc}>{cfg.desc}</div>
                  </div>
                </label>
              ))}
            </div>
          </div>

          <div className={s.section}>
            <h3 className={s.sectionTitle}>🧩 What to Train</h3>
            <div className={s.aspects}>
              {aspectDefs.map((a) => (
                <button key={a.key} type="button"
                  className={`${s.aspect} ${aspects.includes(a.key) ? s.aspectOn : ""}`}
                  onClick={() => toggleAspect(a.key)}
                  aria-pressed={aspects.includes(a.key)}>
                  <div className={s.aspectTop}>
                    <span className={s.aspectBox}>{aspects.includes(a.key) ? "✓" : ""}</span>
                    <span className={s.aspectName}>{a.label}</span>
                    <span className={s.aspectN}>{a.n_targets > 0 ? a.n_targets : "—"}</span>
                  </div>
                  <span className={s.aspectHint}>{a.hint}</span>
                </button>
              ))}
            </div>
            {aspects.length > 0 && aspects.length < aspectDefs.length && (
              <p className={s.note}>Only ticked parts are updated — others keep their existing weights.</p>
            )}
          </div>

          <div className={s.section}>
            <h3 className={s.sectionTitle}>📂 Training Catalogs</h3>
            <div className={s.fileRow}>
              <button className={s.addBtn} onClick={addCatalog}>＋ Add catalog…</button>
              <span className={s.fileName}>{catalogs.length ? `${catalogs.length} selected` : "None selected"}</span>
            </div>
            {catalogs.map((c) => (
              <div key={c} className={s.fileItem}>• {c.split("/").pop()}</div>
            ))}
            <label className={`${s.rebuildRow} ${rebuild ? s.rebuildOn : ""}`}>
              <input type="checkbox" checked={rebuild} onChange={(e) => setRebuild(e.target.checked)} />
              <span>
                <b>Rebuild from scratch</b> — discard current model and train only on selected catalogs.
                Re-adding a catalog already in the model does nothing; tick to start clean.
              </span>
            </label>
          </div>

          {/* What these catalogs can actually teach, checked BEFORE an hour of decoding.
              Sits outside the !busy branch on purpose: the verdict stays on screen while
              training runs, so the numbers that justified the run remain visible. */}
          <CatalogQuality catalogs={catalogs} />

          {!busy && (
            <button className={s.trainBtn} disabled={!catalogs.length || !aspects.length} onClick={train}>
              {rebuild ? "Rebuild model" : `Train ${aspects.length} aspect${aspects.length === 1 ? "" : "s"}`}
            </button>
          )}

          {busy && prog && (
            <div className={s.progress}>
              <div className={s.progressHeader}>
                <span>{phaseLabel}</span>
                <span style={{ opacity: 0.7 }}>
                  {Math.round(prog.pct || 0)}%{prog.eta ? ` · ~${fmtEta(prog.eta)} left` : ""}
                </span>
              </div>
              <div className={s.bar}>
                <div className={s.barFill} style={{ width: `${prog.phase === "training" ? 100 : (prog.pct || 0)}%` }} />
              </div>
              <button className={s.cancelBtn} onClick={cancelTrain}>
                {prog.message === "Cancelling…" ? "Cancelling…" : "Cancel training"}
              </button>
            </div>
          )}

          {msg && <div className={msg.ok ? s.ok : s.err}>{msg.text}</div>}

          <div className={s.divider} />

          <h3 className={s.sectionTitle}>🚀 Publish Model</h3>
          {publishable && !busy && (
            <>
              <div className={s.publishInfo}>
                <span className={s.pubLabel}>Ready to publish:</span>
                <span className={s.pubVal}>v{publishable.version}</span>
                <span className={s.pubVal}>{(publishable.n_samples || 0).toLocaleString()} photos</span>
                <button className={s.publishBtn} disabled={pubBusy} onClick={publish}>
                  {pubBusy ? "Publishing…" : "🚀 Publish to all users"}
                </button>
              </div>
              {!result && (
                <p className={s.note}>Publishes the installed model to every user. They install it automatically on next launch.</p>
              )}
            </>
          )}

          <div className={s.divider} />

          <h3 className={s.sectionTitle}>📦 Model Zoo Status</h3>
          <ModelsInUse zoo={zoo} />
        </>
      )}

      {tab === "validate" && (
        <ValidationSection
          valBusy={valBusy}
          valResult={valResult}
          valReport={valReport}
          valTestCatalogs={valTestCatalogs}
          setValTestCatalogs={setValTestCatalogs}
          valPresetId={valPresetId}
          setValPresetId={setValPresetId}
          availablePresets={availablePresets}
          trainCatalogs={catalogs}
          installedModelVersion={info?.version}
          onRunValidation={runValidation}
          onExportReport={exportReport}
          onAddValCatalog={addValCatalog}
          msg={msg}
          setMsg={setMsg}
        />
      )}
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

// Reuse the ModelsInUse component from PushUpdate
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
const STATE_TEXT = { active: "active", idle: "installed · idle", fallback: "classical fallback" };

function ModelsInUse({ zoo }) {
  if (!zoo) return null;
  const entries = Object.entries(zoo);
  const byRole = ROLE_ORDER
    .map(([key, title]) => [title, entries.filter(([, m]) => m.module === key)])
    .filter(([, list]) => list.length);
  const nActive = entries.filter(([, m]) => m.available && m.consumed).length;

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
          <b>active</b> = installed and read by pipeline · <b>idle</b> = installed but unused ·
          <b>fallback</b> = not installed, classical algorithm stands in.
        </div>
      </div>
    </details>
  );
}
