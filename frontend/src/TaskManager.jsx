import { readJobWithRetry, startWbAndConfirm } from "./lib/jobPolling.js";
import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import s from "./TaskManager.module.css";
import { api } from "./api.js";

/**
 * Global task manager.
 *
 * The edit run used to live inside CatalogEdit, so leaving that screen unmounted the
 * component and the progress vanished. Running it HERE — above the router — means an
 * edit keeps going while you browse, start a cull, or edit another shoot. The dock in
 * the corner shows everything in flight, and each task can be minimized to it.
 */
const Ctx = createContext(null);
export const useTasks = () => useContext(Ctx);

let seq = 0;

/** "2m 14s" / "1h 05m" — omit noise, keep it readable at a glance. */
export function fmtDur(ms) {
  if (ms == null || !isFinite(ms) || ms < 0) return null;
  const s = Math.round(ms / 1000);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${String(s % 60).padStart(2, "0")}s`;
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
}

/**
 * Remaining time for a task, in ms — or null while it's still too early to say.
 *
 * Rate is measured from the START of real work (t0), not from when the card
 * appeared, and we hold off until enough is done that the estimate isn't wild.
 */
export function etaOf(t) {
  if (!t || t.finished || !t.total || !t.t0) return null;
  const elapsed = Date.now() - t.t0;
  if (elapsed < 4000 || t.done < Math.max(8, t.total * 0.01)) return null;
  const rate = t.done / elapsed;                 // photos per ms
  if (rate <= 0) return null;
  return (t.total - t.done) / rate;
}

export function TasksProvider({ children }) {
  const [tasks, setTasks] = useState([]);          // local edit runs
  const [jobs, setJobs] = useState([]);            // backend jobs (culls) still running
  // Jobs whose progress a full-screen view is ALREADY showing (the culling modal). The
  // corner dock hides these so the same run isn't reported twice at once.
  const [foreground, setForegroundSet] = useState(() => new Set());
  const alive = useRef(true);

  const setForeground = useCallback((id, on) => {
    setForegroundSet((prev) => {
      const has = prev.has(id);
      if (on === has) return prev;                 // no change -> stable reference
      const next = new Set(prev);
      if (on) next.add(id); else next.delete(id);
      return next;
    });
  }, []);

  useEffect(() => () => { alive.current = false; }, []);

  const patch = useCallback((id, up) => {
    setTasks((ts) => ts.map((t) => (t.id === id ? { ...t, ...up } : t)));
  }, []);

  const close = useCallback((id) => setTasks((ts) => ts.filter((t) => t.id !== id)), []);
  const minimize = useCallback((id, v = true) => patch(id, { minimized: v }), [patch]);

  // Culls run entirely on the backend, so surface those here. EDIT jobs are
  // deliberately excluded: an edit run creates one backend job PER FOLDER, and those
  // are already represented by its single task card — showing them too made one edit
  // appear as several separate cards, all mislabelled "Cull".
  useEffect(() => {
    let stop = false;
    const tick = async () => {
      try {
        const all = await api.listJobs({ running: true, light: true });
        if (!stop) setJobs(all.filter((j) => j.running && j.kind !== "edit"));
      } catch { /* offline — dock just shows local tasks */ }
      if (!stop) setTimeout(tick, 2500);
    };
    tick();
    return () => { stop = true; };
  }, []);

  /**
   * Start an edit across `leaves` and return its task id IMMEDIATELY.
   *
   * The loop runs detached on purpose. When this was a plain `async` function the
   * caller's `await startEdit(...)` sat there for the whole run, so the screen never
   * learned the task's id, never showed the overlay, and the Edit button just looked
   * dead. Registering the task and returning straight away is what makes it a
   * background task at all.
   */
  const startEdit = useCallback((cfg) => {
    const { leaves, weights, groups, opts, filters, root, isCatalog, label } = cfg;
    const id = `edit-${++seq}`;
    const total = weights.reduce((a, b) => a + b, 0);
    setTasks((ts) => [...ts, {
      id, kind: "edit", name: label, done: 0, total, t0: Date.now(),
      msg: "Starting…", minimized: false, finished: false, errors: [],
    }]);

    // Every folder of THIS click shares one run id, so History shows the run — one row
    // named after the catalog — instead of one row per subfolder.
    const runId = `run-${Date.now().toString(36)}-${id}`;

    const run = async () => {
    let doneFrames = 0, delivered = 0, catalogWritten = 0;
    const errors = [];
    // Non-fatal, unlike `errors` — resolver.py sets this when AI White Balance declined
    // to touch frames whose RAW originals are offline (no camera-neutral reading), and
    // truthfully kept their existing "As Shot" WB. Surfaced so the photographer doesn't
    // mistake "edit completed" for "WB was corrected" (see resolver.py's own comment on
    // `wb_warning`: this is the exact confusion behind a prior support incident).
    const warnings = [];
    const READ_W = 0.45, WB_W = 0.30, APPLY_W = 0.25;
    const show = (done, msg) => patch(id, { done, msg });

    try {
      for (let li = 0; li < leaves.length; li++) {
        const leaf = leaves[li];
        const n = weights[li];
        if (n === 0) continue;                       // nothing matches the filters here

        // No pre-flight check here. There used to be one — scan the folder, and if the
        // originals were offline ask whether Smart Previews existed — and it vetoed
        // whole shoots that were perfectly editable: the backend found 592 Smart
        // Previews for the very folder this refused with "no Smart Previews in the
        // catalog". Two places deciding the same thing, and the one that couldn't
        // actually do the work got the final say.
        //
        // Picking the pixel source is the backend's job and it already does it properly
        // (RAW originals -> Smart Previews -> Lightroom's own previews). We just start
        // the job and report what it says.
        show(doneFrames, `Reading ${leaf.name}…`);
        const job = await api.createJob(leaf.name, leaf.path, null,
          isCatalog ? root : null, filters, "edit", runId, label);
        await api.startIngest(job.id);

        let ok = true, tries = 0;
        for (;;) {
          await new Promise((r) => setTimeout(r, 500));
          const info = await readJobWithRetry(() => api.getJob(job.id),
              () => patch(id, { msg: "Reconnecting to editing service… Your job may still be running." }));
          const st = info.progress?.stage;
          if (info.errors?.length) { errors.push(`${leaf.name}: ${info.errors[0]}`); ok = false; break; }
          if (["ingest", "ingesting"].includes(st) && info.progress.total) {
            show(doneFrames + n * READ_W * ((info.progress.processed ?? info.progress.done ?? 0) / info.progress.total),
                 `Reading ${leaf.name}…`);
          }
          if (st === "done" && !info.running) break;
          if (!info.running) throw new Error("Import was interrupted. Start the edit again.");
          if (++tries > 2000) { errors.push(`${leaf.name}: timed out`); ok = false; break; }
        }

        if (ok) {
          show(doneFrames + n * READ_W, `Applying edits to ${leaf.name}…`);
          await startWbAndConfirm(() => api.startEdit(job.id, { groups, ...opts }),
            () => api.getJob(job.id), () => patch(id, { msg: "Checking whether editing started…" }));
          for (;;) {
            await new Promise((r) => setTimeout(r, 350));
            const info = await readJobWithRetry(() => api.getJob(job.id),
              () => patch(id, { msg: "Reconnecting to editing service… Your job may still be running." }));
            const st = info.progress?.stage;
            if (info.errors?.length) {
              delivered += info.clusters?.delivered || 0;
              if (info.clusters?.catalog?.ok) catalogWritten += info.clusters.catalog.updated || 0;
              errors.push(`${leaf.name}: ${info.errors.join("; ")}`);
              break;
            }
            if (info.progress?.current_label) patch(id, { msg: info.progress.current_label });
            if (["wb", "wb_features"].includes(st)) {
              const pr = info.progress;
              show(doneFrames + n * (READ_W + WB_W * (pr.total ? (st === "wb" ? .5 + .5 * (pr.processed ?? 0) / pr.total : .5 * (pr.processed ?? 0) / pr.total) : 0)),
                   pr.current_label || `Adjusting ${leaf.name}…`);
            }
            if (["deliver", "delivering"].includes(st) && info.progress.total) {
              show(doneFrames + n * (READ_W + WB_W + APPLY_W * ((info.progress.processed ?? info.progress.done ?? 0) / info.progress.total)),
                   `Applying edits to ${leaf.name}…`);
            }
            if (st !== "delivered" && !info.running) throw new Error("Editing was interrupted. Start the edit again.");
            if (st === "delivered") {
              delivered += info.progress.delivered || info.clusters?.delivered || 0;
              const cat = info.progress.catalog || info.clusters?.catalog;
              if (cat) {
                if (cat.ok) catalogWritten += cat.updated || 0;
                else errors.push(`Catalog: ${cat.error || "write failed"}`);
              }
              if (info.clusters?.wb_warning) warnings.push(`${leaf.name}: ${info.clusters.wb_warning}`);
              break;
            }
          }
        }
        doneFrames += n;
        show(doneFrames, `Finished ${leaf.name}`);
      }
      // Do NOT touch `minimized` here. It used to force `minimized: false` on finish,
      // which popped the full-screen overlay back open the moment the edit completed —
      // even though the photographer had deliberately minimized it to keep working. If
      // they minimized it, it stays a dock card (which updates to "done"); if they
      // didn't, the overlay is already showing and now shows the completion summary.
      patch(id, { done: total, finished: true, delivered, catalogWritten, errors, warnings,
                  msg: "Done" });
    } catch (e) {
      patch(id, { finished: true, fatal: true, delivered, catalogWritten, errors: [...errors, String(e.message)], warnings });
    }
    };

    run();          // detached — the caller gets the id right now
    return id;
  }, [patch]);

  const running = tasks.filter((t) => !t.finished).length + jobs.length;

  // Tick once a second so the ETA counts down even between progress updates
  // (a slow folder can go many seconds without moving `done`).
  const [, setNow] = useState(0);
  useEffect(() => {
    if (!running) return;
    const h = setInterval(() => setNow((n) => n + 1), 1000);
    return () => clearInterval(h);
  }, [running]);

  return (
    <Ctx.Provider value={{ tasks, jobs, startEdit, minimize, close, running, setForeground }}>
      {children}
      <TaskDock tasks={tasks} jobs={jobs.filter((j) => !foreground.has(j.id))}
        onRestore={(id) => minimize(id, false)} onClose={close} />
    </Ctx.Provider>
  );
}

/** Corner dock: everything in flight, across every tab. */
function TaskDock({ tasks, jobs, onRestore, onClose }) {
  const shown = tasks.filter((t) => t.minimized || t.finished);
  if (!shown.length && !jobs.length) return null;
  return (
    <div className={s.dock}>
      {jobs.map((j) => (
        <div key={j.id} className={s.card}>
          <div className={s.cardHead}>
            <span className={`${s.tag} ${j.kind === "edit" ? s.tagEdit : s.tagCull}`}>
              {j.kind === "edit" ? "Edit" : "Cull"}
            </span>
            <span className={s.cardName}>{j.name}</span>
            <span className={s.spin} />
          </div>
          <div className={s.bar}>
            <div className={s.fill} style={{
              width: `${j.progress?.total ? (j.progress.done / j.progress.total) * 100 : 0}%` }} />
          </div>
          <div className={s.cardMsg}>
            {j.progress?.message || j.progress?.stage || "working"}
            {j.progress?.total ? ` · ${j.progress.done}/${j.progress.total}` : ""}
          </div>
        </div>
      ))}

      {shown.map((t) => {
        const pct = t.total ? Math.round((t.done / t.total) * 100) : 0;
        return (
          <div key={t.id} className={`${s.card} ${t.finished ? s.cardDone : ""}`}>
            <div className={s.cardHead}>
              <span className={`${s.tag} ${s.tagEdit}`}>Edit</span>
              <span className={s.cardName}>{t.name}</span>
              {t.finished
                ? <button className={s.x} onClick={() => onClose(t.id)}>✕</button>
                : <span className={s.spin} />}
            </div>
            <div className={s.bar}>
              <div className={`${s.fill} ${t.finished ? s.fillDone : ""}`} style={{ width: `${pct}%` }} />
            </div>
            <div className={s.cardMsg}>
              {t.finished
                ? <>Edited <b>{(t.catalogWritten || t.delivered || 0).toLocaleString()}</b> photos
                    {t.errors?.length ? ` · ${t.errors.length} issue(s)` : ""}
                    {!t.errors?.length && t.warnings?.length ? ` · ⚠ ${t.warnings.length} notice(s)` : ""}</>
                : <>{Math.round(t.done).toLocaleString()}/{t.total.toLocaleString()}
                    {etaOf(t) != null && <span className={s.eta}> · {fmtDur(etaOf(t))} left</span>}
                  </>}
            </div>
            {/* Reopen the full overlay — for a running OR a finished edit. Minimizing
                no longer means "lose it until it's done"; you can pull it back up the
                same way you sent it down. */}
            <button className={s.restore} onClick={() => onRestore(t.id)}>
              {t.finished ? "Open" : "Show details"}
            </button>
          </div>
        );
      })}
    </div>
  );
}
