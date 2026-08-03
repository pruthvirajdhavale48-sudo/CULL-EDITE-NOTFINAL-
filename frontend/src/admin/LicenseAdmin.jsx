import React, { useCallback, useEffect, useMemo, useState } from "react";
import s from "./LicenseAdmin.module.css";
import { useLicense } from "../lib/licenseClient.js";

const DURATIONS = [
  { id: "1_day", label: "1 day" },
  { id: "1_week", label: "1 week" },
  { id: "1_month", label: "1 month" },
  { id: "6_months", label: "6 months" },
  { id: "1_year", label: "1 year" },
  { id: "lifetime", label: "Lifetime" },
];
const durLabel = (id) => DURATIONS.find((d) => d.id === id)?.label || id;
const groupLabel = (id) => durLabel(id).toUpperCase();

function fmtExpires(row) {
  if (row.duration === "lifetime" || !row.expires_at) return "Lifetime";
  return new Date(row.expires_at).toLocaleString();
}

export default function LicenseAdmin({ adminEmail, onBack }) {
  const lic = useLicense();
  const [licenses, setLicenses] = useState([]);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState(null);
  const [search, setSearch] = useState("");

  // issue form
  const [email, setEmail] = useState("");
  const [duration, setDuration] = useState("1_month");
  const [issuing, setIssuing] = useState(false);
  const [issueMsg, setIssueMsg] = useState(null);

  // per-row renew duration + busy
  const [renewDur, setRenewDur] = useState({});
  const [busyId, setBusyId] = useState(null);

  const refresh = useCallback(async () => {
    setLoading(true); setErr(null);
    try {
      const r = await lic.adminList();
      if (r?.ok) setLicenses(r.licenses || []);
      else setErr(r?.error || "Could not load licenses.");
    } catch (e) { setErr(String(e.message || e)); }
    finally { setLoading(false); }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [adminEmail]);

  useEffect(() => { refresh(); }, [refresh]);

  async function issue() {
    if (!email.includes("@")) { setIssueMsg({ ok: false, text: "Enter a valid email." }); return; }
    setIssuing(true); setIssueMsg(null);
    try {
      const r = await lic.adminCreate({ userEmail: email.trim().toLowerCase(), duration, sendEmail: true });
      if (r?.ok) {
        setIssueMsg({ ok: true, text: r.emailSent ? `Key created & emailed to ${email}.` : `Key created (email: ${r.emailError || "not sent"}).` });
        setEmail(""); refresh();
      } else setIssueMsg({ ok: false, text: r?.error || "Could not create key." });
    } finally { setIssuing(false); }
  }

  async function renew(row) {
    setBusyId(row.id);
    try {
      const r = await lic.adminRenew({ licenseId: row.id, duration: renewDur[row.id] || row.duration, sendEmail: true });
      if (!r?.ok) alert(r?.error || "Renew failed"); refresh();
    } finally { setBusyId(null); }
  }
  async function setStatus(row, status) {
    setBusyId(row.id);
    try {
      const r = await lic.adminUpdateStatus({ licenseId: row.id, status });
      if (!r?.ok) alert(r?.error || "Update failed"); refresh();
    } finally { setBusyId(null); }
  }
  async function del(row) {
    if (!confirm(`Delete license for ${row.email}? This cannot be undone.`)) return;
    setBusyId(row.id);
    try {
      const r = await lic.adminDelete({ licenseId: row.id });
      if (!r?.ok) alert(r?.error || "Delete failed"); refresh();
    } finally { setBusyId(null); }
  }

  const grouped = useMemo(() => {
    const q = search.trim().toLowerCase();
    const filtered = q ? licenses.filter((l) => l.email.toLowerCase().includes(q)) : licenses;
    const g = {};
    for (const l of filtered) (g[l.duration] ||= []).push(l);
    const order = ["1_day", "1_week", "1_month", "6_months", "1_year", "lifetime"];
    return order.filter((d) => g[d]?.length).map((d) => [d, g[d]]);
  }, [licenses, search]);

  return (
    <div className={s.wrap}>
      <div className={s.topbar}>
        <button className={s.back} onClick={onBack}>← Home</button>
        <div className={s.titleRow}>
          <span className={s.shield}>🛡</span>
          <h1 className={s.title}>License Admin</h1>
        </div>
        <button className={s.refresh} onClick={refresh}>↻ Refresh</button>
      </div>
      <p className={s.sub}>Create, renew, email, accept, revoke, and delete user license keys.</p>

      {/* Issue */}
      <div className={s.issueCard}>
        <div className={s.issueHead}>🔑 Issue license</div>
        <div className={s.issueRow}>
          <div className={s.field}>
            <label>User email</label>
            <input className={s.input} placeholder="user@example.com" value={email}
              onChange={(e) => setEmail(e.target.value)} spellCheck={false} />
          </div>
          <div className={s.field}>
            <label>Access duration</label>
            <select className={s.select} value={duration} onChange={(e) => setDuration(e.target.value)}>
              {DURATIONS.map((d) => <option key={d.id} value={d.id}>{d.label}</option>)}
            </select>
          </div>
          <button className={s.createBtn} disabled={issuing} onClick={issue}>
            ✉ {issuing ? "Creating…" : "Create & email key"}
          </button>
        </div>
        {issueMsg && <div className={issueMsg.ok ? s.msgOk : s.msgErr}>{issueMsg.text}</div>}
      </div>

      {/* List */}
      <div className={s.listHead}>
        <h2>All licenses</h2>
        <input className={s.searchInput} placeholder="Search by email…" value={search}
          onChange={(e) => setSearch(e.target.value)} />
      </div>

      {loading ? <div className={s.empty}>Loading…</div>
        : err ? <div className={s.msgErr}>{err}</div>
        : grouped.length === 0 ? <div className={s.empty}>No licenses yet.</div>
        : grouped.map(([dur, rows]) => (
          <div key={dur} className={s.group}>
            <div className={s.groupHead}><span>{groupLabel(dur)}</span><span className={s.count}>{rows.length} user{rows.length !== 1 ? "s" : ""}</span></div>
            {rows.map((row) => (
              <div key={row.id} className={s.row}>
                <div className={s.rowMain}>
                  <div className={s.rowEmail}>{row.email}</div>
                  <div className={s.rowMeta}>
                    Key hint <span className={s.hint}>{row.key_hint}…</span> ·{" "}
                    <span className={row.status === "active" ? s.stActive : row.status === "revoked" ? s.stRevoked : s.stPending}>{row.status}</span> ·{" "}
                    {durLabel(row.duration)} · Expires {fmtExpires(row)}
                  </div>
                </div>
                <select className={s.rowSelect} value={renewDur[row.id] || row.duration}
                  onChange={(e) => setRenewDur({ ...renewDur, [row.id]: e.target.value })}>
                  {DURATIONS.map((d) => <option key={d.id} value={d.id}>{d.label}</option>)}
                </select>
                <button className={s.renewBtn} disabled={busyId === row.id} onClick={() => renew(row)}>↻ Renew & email</button>
                <button className={s.revokeBtn} disabled={busyId === row.id || row.status === "revoked"}
                  onClick={() => setStatus(row, "revoked")}>⊘ Revoke</button>
                <button className={s.deleteBtn} disabled={busyId === row.id} onClick={() => del(row)}>🗑 Delete</button>
              </div>
            ))}
          </div>
        ))}
    </div>
  );
}
