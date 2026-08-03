import React, { useState } from "react";
import LicenseGate from "./LicenseGate.jsx";
import { authClient, sendSignInOtp, verifySignInOtp } from "./betterAuthClient";
import s from "./auth.module.css";

// Better Auth sign-in gate (email-OTP). Mirrors the Clerk AuthGate's structure: signed-out ->
// sign-in card; signed-in -> LicenseGate(children). Email code only — the same first factor
// that works inside the Electron shell where Google OAuth is blocked.
export default function BetterAuthGate({ children }) {
  const { data, isPending } = authClient.useSession();
  if (isPending) {
    return (
      <div className={s.authWrap}><div className={s.authCard}>
        <div className={s.brandRow}><span className={s.dot} /><span className={s.brandName}>CullAndEdit</span></div>
        <p className={s.tagline}>Loading…</p>
      </div></div>
    );
  }
  if (data?.user) return <LicenseGate>{children}</LicenseGate>;
  return <SignInCard />;
}

function SignInCard() {
  const [email, setEmail] = useState("");
  const [otp, setOtp] = useState("");
  const [stage, setStage] = useState("email");   // "email" | "otp"
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [note, setNote] = useState("");

  const send = async (e) => {
    e?.preventDefault();
    setErr(""); setNote(""); setBusy(true);
    const r = await sendSignInOtp(email);
    setBusy(false);
    if (r?.error) { setErr(r.error.message || "Could not send the code."); return; }
    setStage("otp"); setNote(`We emailed a 6-digit code to ${email.trim()}.`);
  };

  const verify = async (e) => {
    e?.preventDefault();
    setErr(""); setBusy(true);
    const r = await verifySignInOtp(email, otp);
    setBusy(false);
    // On success, authClient.useSession() flips and the gate re-renders to the app.
    if (r?.error) setErr(r.error.message || "Invalid or expired code.");
  };

  const input = {
    width: "100%", padding: "11px 12px", marginTop: 8, borderRadius: 10,
    background: "#202020", color: "#f2f2f2", border: "1px solid #333", fontSize: 15,
  };
  const button = {
    width: "100%", padding: "11px 12px", marginTop: 12, borderRadius: 10, border: "none",
    background: "#e6b84a", color: "#181818", fontWeight: 700, fontSize: 15,
    cursor: busy ? "default" : "pointer", opacity: busy ? 0.7 : 1,
  };

  return (
    <div className={s.authWrap}>
      <div className={s.authCard}>
        <div className={s.brandRow}><span className={s.dot} /><span className={s.brandName}>CullAndEdit</span></div>
        <p className={s.tagline}>PHOTO · CULL · EDIT</p>

        {stage === "email" ? (
          <form onSubmit={send}>
            <label style={{ fontSize: 13, color: "#aaa" }}>Sign in with your email</label>
            <input style={input} type="email" autoFocus placeholder="you@example.com"
              value={email} onChange={(e) => setEmail(e.target.value)} disabled={busy} />
            <button style={button} type="submit" disabled={busy || !email}>
              {busy ? "Sending…" : "Email me a code"}
            </button>
          </form>
        ) : (
          <form onSubmit={verify}>
            <label style={{ fontSize: 13, color: "#aaa" }}>Enter the 6-digit code</label>
            <input style={{ ...input, letterSpacing: 6, fontFamily: "monospace", fontSize: 20 }}
              inputMode="numeric" autoFocus maxLength={6} placeholder="••••••"
              value={otp} onChange={(e) => setOtp(e.target.value.replace(/\D/g, ""))} disabled={busy} />
            <button style={button} type="submit" disabled={busy || otp.length < 6}>
              {busy ? "Verifying…" : "Verify & continue"}
            </button>
            <button type="button" onClick={() => { setStage("email"); setOtp(""); setErr(""); }}
              style={{ ...button, background: "transparent", color: "#aaa", border: "1px solid #333", fontWeight: 500 }}>
              ← Use a different email
            </button>
          </form>
        )}

        {note && <p style={{ color: "#8bc98b", fontSize: 13, marginTop: 12 }}>{note}</p>}
        {err && <p style={{ color: "#e08a8a", fontSize: 13, marginTop: 12 }}>{err}</p>}
      </div>
    </div>
  );
}
