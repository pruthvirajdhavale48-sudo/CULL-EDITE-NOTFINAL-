import React, { useEffect, useRef, useState } from "react";
import s from "./header.module.css";
import { fullLogout } from "../auth/logout.js";
import { useAuthEmail, useSignOut } from "../auth/session.js";
import { useLicense, isAdminEmail } from "../lib/licenseClient.js";

export default function AccountMenu({ onOpenAdmin }) {
  const email = useAuthEmail();
  const signOut = useSignOut();
  const lic = useLicense();
  const initial = (email[0] || "C").toUpperCase();

  const [open, setOpen] = useState(false);
  const [isAdmin, setIsAdmin] = useState(false);
  const [plan, setPlan] = useState(null);
  const ref = useRef(null);

  useEffect(() => {
    if (!email) return;
    // Trust the local admin list for the menu; server still verifies each action.
    setIsAdmin(isAdminEmail(email));
    lic.userPlan().then((r) => setPlan(r?.plan || null)).catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [email]);

  useEffect(() => {
    const onDoc = (e) => { if (ref.current && !ref.current.contains(e.target)) setOpen(false); };
    document.addEventListener("mousedown", onDoc);
    return () => document.removeEventListener("mousedown", onDoc);
  }, []);

  const planStatus = isAdmin ? "Admin" : (plan?.statusLabel || "—");
  const billing = isAdmin ? "Full access" : (plan?.billingCycle || "—");
  const start = isAdmin ? "—" : (plan?.startDateLabel || "—");
  const end = isAdmin ? "Never" : (plan?.endDateLabel || "—");
  const renews = isAdmin ? "Never" : (plan?.renewsLabel || "—");

  return (
    <div className={s.acctWrap} ref={ref}>
      <button className={s.avatar} onClick={() => setOpen((v) => !v)}>{initial}</button>
      {open && (
        <div className={s.dropdown} style={{ width: 300 }}>
          <div className={s.ddKicker}>ACCOUNT</div>
          <div className={s.ddEmail}>{email}</div>

          <div className={s.planBox}>
            <div className={s.ddKicker}>YOUR PLAN</div>
            <Row label="Plan status" value={<span className={s.gold}>{isAdmin ? "🛡 Admin" : planStatus}</span>} />
            <Row label="Billing cycle" value={billing} />
            <Row label="Start date" value={start} />
            <Row label="End date" value={end} />
            <Row label="Renews" value={renews} />
          </div>

          {isAdmin && (
            <>
              <div className={s.ddKicker} style={{ marginTop: 14 }}>ADMIN</div>
              <button className={s.ddItem} onClick={() => { setOpen(false); onOpenAdmin(email,"licenses"); }}>🛡 Licenses</button>
              <button className={s.ddItem} onClick={() => { setOpen(false); onOpenAdmin(email,"update"); }}>🚀 Push app update</button>
            </>
          )}

          <button className={s.logout} onClick={() => fullLogout(signOut)}>⇥ Log out</button>
        </div>
      )}
    </div>
  );
}

function Row({ label, value }) {
  return <div className={s.planRow}><span>{label}</span><span className={s.planVal}>{value}</span></div>;
}
