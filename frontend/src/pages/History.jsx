import React, { useCallback, useEffect, useMemo, useState } from "react";
import k from "../theme/kit.module.css";
import s from "./History.module.css";
import { api } from "../api.js";
import CullingReview from "./CullingReview.jsx";

// Culling and editing are different jobs with different questions ("which photos?" vs
// "how do they look?"), so they get their own lists rather than being interleaved.
const TABS = [
  { key: "cull", label: "Culling" },
  { key: "edit", label: "Editing" },
];
const FILTERS = ["All", "Running", "Unfinished", "Done"];

function ago(iso) {
  if (!iso) return "";
  const ms = Date.now() - new Date(iso).getTime();
  const m = Math.round(ms / 60000);
  if (m < 1) return "just now";
  if (m < 60) return `${m}m ago`;
  const h = Math.round(m / 60);
  if (h < 24) return `${h}h ago`;
  return `${Math.round(h / 24)}d ago`;
}

/** What state is this run really in, and what can the photographer do about it?
 *
 *  The labels are KIND-AWARE. They weren't, and an edit run came back reading "Culled" and
 *  "Ready to cull" — nonsense for a run that was editing a wedding, and it made a half-
 *  finished edit look like a finished cull.
 */
function statusOf(j) {
  const editing = j.kind === "edit";
  if (j.running) return { key: "running", label: "Running", tone: "run" };
  if (j.interrupted) return { key: "interrupted", label: "Interrupted", tone: "warn" };
  if (j.state === "error") return { key: "error", label: "Failed", tone: "err" };
  if (j.state === "delivered") {
    return { key: "done", label: editing ? "Edited" : "Delivered", tone: "ok" };
  }
  if (j.state === "culled") {
    // A run only reaches "culled" when every folder has; for an EDIT run that means the
    // photos are analysed but the edits were never written.
    return editing
      ? { key: "pending", label: "Not edited yet", tone: "pend" }
      : { key: "done", label: "Culled", tone: "ok" };
  }
  if (j.state === "ingested") {
    return { key: "pending", label: editing ? "Ready to edit" : "Ready to cull", tone: "pend" };
  }
  if (j.state === "created") return { key: "pending", label: "Not started", tone: "pend" };
  return { key: "done", label: j.state, tone: "ok" };
}

export default function History() {
  const [jobs, setJobs] = useState(null);
  const [tab, setTab] = useState("cull");        // Culling | Editing — kept apart
  const [filter, setFilter] = useState("All");
  const [open, setOpen] = useState(null);      // { id, name } -> review screen
  const [busy, setBusy] = useState(null);
  const [err, setErr] = useState(null);

  const load = useCallback(async () => {
    try { setJobs(await api.listRuns()); setErr(null); }
    catch (e) { setErr(e.message); }
  }, []);

  // Poll so a running task's progress ticks live in the list.
  useEffect(() => {
    load();
    const t = setInterval(load, 2500);
    return () => clearInterval(t);
  }, [load]);

  // Culls and edits never mix: the tab decides which list you're looking at, and the
  // status filters below it apply only within that list.
  const mine = useMemo(
    () => (jobs || []).filter((j) => (j.kind === "edit" ? "edit" : "cull") === tab),
    [jobs, tab]);

  const view = useMemo(() => {
    if (filter === "Running") return mine.filter((j) => j.running);
    if (filter === "Unfinished") return mine.filter((j) => {
      const st = statusOf(j).key;
      return st === "interrupted" || st === "pending" || st === "error";
    });
    if (filter === "Done") return mine.filter((j) => statusOf(j).key === "done");
    return mine;
  }, [mine, filter]);

  // How many runs sit under each tab, so the photographer can see at a glance that a
  // wedding is culled but not yet edited.
  const tabCounts = useMemo(() => {
    const c = { cull: 0, edit: 0 };
    for (const j of jobs || []) c[j.kind === "edit" ? "edit" : "cull"]++;
    return c;
  }, [jobs]);

  const counts = useMemo(() => {
    const c = { All: mine.length, Running: 0, Unfinished: 0, Done: 0 };
    for (const j of mine) {
      if (j.running) c.Running++;
      const st = statusOf(j).key;
      if (st === "interrupted" || st === "pending" || st === "error") c.Unfinished++;
      if (st === "done") c.Done++;
    }
    return c;
  }, [mine]);

  // Clear only the tab in view. Wiping the culls while the photographer is looking at a
  // list of edits is the kind of thing you only get to do to someone once.
  async function clearAll() {
    const label = tab === "edit" ? "edits" : "culls";
    const n = mine.length;
    if (!n) return;
    if (!window.confirm(
      `Clear all ${n} ${label} from History?\n\n` +
      `This removes the list entries only — your photos, catalogs and any edits already ` +
      `written to them are not touched. Anything still running is kept.`)) return;
    setBusy("clear");
    try {
      const r = await api.clearJobs(tab);
      if (r.skipped_running) {
        setErr(`Cleared ${r.deleted}. Kept ${r.skipped_running} still running.`);
      } else { setErr(null); }
      await load();
    } catch (e) { setErr(e.message); }
    finally { setBusy(null); }
  }

  // A run spans every folder of one click, so resuming picks up the first folder that
  // hasn't finished, and removing it clears them all.
  async function resume(r) {
    setBusy(r.run_id);
    try { await api.resumeJob(r.resume_job_id || r.jobs[0]); await load(); }
    catch (e) { setErr(e.message); }
    finally { setBusy(null); }
  }
  async function remove(r) {
    const n = r.folder_count > 1 ? ` (${r.folder_count} folders)` : "";
    if (!window.confirm(`Delete "${r.name}"${n} from history? The photos are not touched.`)) return;
    setBusy(r.run_id);
    try {
      for (const id of r.jobs) await api.deleteJob(id).catch(() => {});
      await load();
    } catch (e) { setErr(e.message); }
    finally { setBusy(null); }
  }

  if (open) {
    return <CullingReview jobId={open.id} jobName={open.name} onBack={() => { setOpen(null); load(); }} />;
  }

  return (
    <div className={s.wrap}>
      <div className={k.pageHead}>
        <div className={k.pageHeadMain}>
          <div className={k.kicker}>Every Run</div>
          <h1 className={k.h2}>History</h1>
          <div className={k.rule} />
          <p className={k.lead}>
            Every cull and edit. If the app closed mid-run, pick up where it stopped.
          </p>
        </div>
        <div className={k.pageHeadActions}>
          <button className={`${k.btn} ${k.btnGhost}`} onClick={load}>↻ Refresh</button>
          <button className={`${k.btn} ${k.btnGhost} ${s.clear}`}
            disabled={!mine.length || busy === "clear"}
            onClick={clearAll}>
            {busy === "clear" ? "Clearing…" : `Clear all ${tab === "edit" ? "edits" : "culls"}`}
          </button>
        </div>
      </div>

      <div className={s.tabs}>
        {TABS.map((t) => (
          <button key={t.key}
            className={`${s.tab} ${tab === t.key ? s.tabOn : ""}`}
            onClick={() => { setTab(t.key); setFilter("All"); }}>
            {t.label} <span className={s.tCount}>{tabCounts[t.key]}</span>
          </button>
        ))}
      </div>

      <div className={s.filters}>
        {FILTERS.map((f) => (
          <button key={f} className={`${s.filter} ${filter === f ? s.filterOn : ""}`}
            onClick={() => setFilter(f)}>
            {f} <span className={s.fCount}>{counts[f]}</span>
          </button>
        ))}
      </div>

      {err && <div className={s.err}>{err}</div>}

      {!jobs ? (
        <div className={s.empty}>Loading…</div>
      ) : !view.length ? (
        <div className={s.empty}>No {tab === "edit" ? "edits" : "culls"} yet.</div>
      ) : (
        <div className={s.list}>
          {view.map((j) => {
            const st = statusOf(j);
            const c = j.cull_counts || {};
            const pr = j.progress || {};
            const pct = pr.total ? Math.round((pr.done / pr.total) * 100) : 0;
            const canOpen = j.kind === "cull" && j.frame_count > 0;
            const canResume = st.key === "interrupted" || st.key === "pending" || st.key === "error";
            return (
              <div key={j.run_id} className={`${s.row} ${st.key === "interrupted" ? s.rowWarn : ""}`}>
                <span className={`${s.kind} ${j.kind === "edit" ? s.kindEdit : s.kindCull}`}>
                  {j.kind === "edit" ? "Edit" : "Cull"}
                </span>

                <div className={s.main}>
                  <div className={s.nameRow}>
                    <span className={s.name}>{j.name}</span>
                    <span className={`${s.badge} ${s[st.tone]}`}>{st.label}</span>
                  </div>
                  <div className={s.meta}>
                    {j.frame_count > 0 && <span>{j.frame_count.toLocaleString()} photos</span>}
                    {j.folder_count > 1 && <span className={s.dim}>{j.folder_count} folders</span>}
                    {c.Selected != null && (
                      <span>
                        <b className={s.sel}>{c.Selected}</b> kept ·{" "}
                        <b className={s.ext}>{c.Extra}</b> extra ·{" "}
                        <b className={s.rej}>{c.Rejected}</b> rejected
                      </span>
                    )}
                    {j.delivered != null && <span><b>{j.delivered}</b> edited</span>}
                    <span className={s.dim}>{ago(j.updated_at)}</span>
                  </div>
                  {/* Where this run came from. A cull is always ONE folder, and which
                      folder it was matters as much as which catalog — showing only the
                      catalog left the photographer unable to tell two culls of the same
                      wedding apart. */}
                  {j.catalog_path && (
                    <div className={s.path} title={j.catalog_path}>
                      <span className={s.pathLabel}>Catalog</span> {j.catalog_path}
                    </div>
                  )}
                  {j.folders?.length > 0 && (
                    <div className={s.path} title={j.folders.join("\n")}>
                      <span className={s.pathLabel}>
                        {j.folders.length > 1 ? "Folders" : "Folder"}
                      </span>{" "}
                      {j.folders.length > 1
                        ? `${j.folders.length} selected`
                        : j.folders[0]}
                    </div>
                  )}

                  {j.running && (
                    <div className={s.progWrap}>
                      <div className={s.progBar}><div className={s.progFill} style={{ width: `${pct}%` }} /></div>
                      <span className={s.progTxt}>
                        {pr.message || pr.stage || "working"} {pr.total ? `· ${pr.done}/${pr.total}` : ""}
                      </span>
                    </div>
                  )}
                  {st.key === "interrupted" && (
                    <div className={s.warnMsg}>
                      Stopped mid-{pr.stage || "run"} — the app closed before it finished. Resume to continue.
                    </div>
                  )}
                  {st.key === "error" && j.errors?.[0] && (
                    <div className={s.errMsg}>{j.errors[0]}</div>
                  )}
                </div>

                <div className={s.actions}>
                  {canResume && (
                    <button className={`${k.btn} ${k.btnGold} ${s.act}`} disabled={busy === j.run_id}
                      onClick={() => resume(j)}>
                      {busy === j.run_id ? "…" : st.key === "interrupted" ? "Resume" : "Continue"}
                    </button>
                  )}
                  {canOpen && (
                    <button className={`${k.btn} ${k.btnGhost} ${s.act}`}
                      onClick={() => setOpen({ id: j.jobs[0], name: j.name })}>Open</button>
                  )}
                  <button className={s.del} disabled={j.running || busy === j.run_id}
                    onClick={() => remove(j)} title="Remove from history">✕</button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
