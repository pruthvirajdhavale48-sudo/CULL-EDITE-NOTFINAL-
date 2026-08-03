import React, { useCallback, useEffect, useState } from "react";
import s from "./auth.module.css";
import { fullLogout } from "./logout.js";
import { useAuthEmail, useSignOut } from "./session.js";
import { useLicense, isAdminEmail } from "../lib/licenseClient.js";

// After sign-in, require a valid license before rendering the app.
export default function LicenseGate({ children }) {
  const email = useAuthEmail();
  const signOut = useSignOut();
  const lic = useLicense();

  const [state, setState] = useState({ status: "checking" }); // checking|ok|need|error
  const [keyInput, setKeyInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState(null);

  const check = useCallback(async () => {
    // Admins never need a license — let them in immediately, even offline.
    if (isAdminEmail(email)) { setState({ status: "ok" }); return; }
    setState({ status: "checking" });
    try {
      const res = await lic.check();
      if (res?.ok) setState({ status: "ok" });
      else setState({ status: "need", expired: !!res?.expired, error: res?.error });
    } catch (e) {
      setState({ status: "need", error: String(e.message || e) });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [email]);

  useEffect(() => { check(); }, [check]);

  async function activate() {
    setBusy(true); setMsg(null);
    try {
      const r = await lic.activate(keyInput.trim());
      if (r?.ok) { setMsg({ ok: true, text: "Activated! Loading…" }); check(); }
      else setMsg({ ok: false, text: r?.error || "Could not activate that key." });
    } finally { setBusy(false); }
  }

  async function requestKey() {
    setBusy(true); setMsg(null);
    try {
      // Provision a signup license (per LICENSE_SIGNUP_DURATION) and email the key.
      const r = await lic.provisionSignup();
      if (r?.ok) setMsg({ ok: true, text: `A license key was emailed to ${email}.` });
      else setMsg({ ok: false, text: r?.error || "Could not send a key." });
    } finally { setBusy(false); }
  }

  if (state.status === "checking") {
    return <div className={s.authWrap}><div className={s.spinner} /></div>;
  }
  if (state.status === "ok") return children;

  // Needs a license — activation screen.
  return (
    <div className={s.authWrap}>
      <div className={s.authCard}>
        <div className={s.brandRow}><span className={s.dot} /><span className={s.brandName}>CullAndEdit</span></div>
        <h2 className={s.licTitle}>{state.expired ? "Your license expired" : "Activate your license"}</h2>
        <p className={s.licSub}>Signed in as <b>{email}</b></p>

        <label className={s.label}>License key</label>
        <input className={s.input} placeholder="XXXXXXXX-XXXXXXXX-XXXXXXXX"
          value={keyInput} onChange={(e) => setKeyInput(e.target.value)} spellCheck={false} />
        <button className={s.btnGold} disabled={busy || keyInput.trim().length < 10} onClick={activate}>
          {busy ? "Activating…" : "Activate"}
        </button>

        <div className={s.divider}><span>or</span></div>
        <button className={s.btnGhost} disabled={busy} onClick={requestKey}>Email me a license key</button>

        {msg && <div className={msg.ok ? s.msgOk : s.msgErr}>{msg.text}</div>}

        <button className={s.signout} onClick={() => fullLogout(signOut)}>Sign out</button>
      </div>
    </div>
  );
}
