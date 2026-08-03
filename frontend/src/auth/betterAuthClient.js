// Better Auth browser client (email-OTP + Bearer). The desktop app can't use cookie sessions
// reliably across the Electron shell, so we use the Bearer plugin: the server returns the
// session token in a `set-auth-token` header, we stash it, and send it as `Authorization:
// Bearer …` on every request — the same shape the license function already expects.
import { createAuthClient } from "better-auth/react";
import { emailOTPClient } from "better-auth/client/plugins";

const BASE = import.meta.env.VITE_AUTH_FN_URL; // https://<ref>.supabase.co/functions/v1/auth
const TOKEN_KEY = "cullandedit.ba_token";

export function getBearerToken() {
  try { return localStorage.getItem(TOKEN_KEY) || ""; } catch { return ""; }
}
function setBearerToken(t) {
  try { t ? localStorage.setItem(TOKEN_KEY, t) : localStorage.removeItem(TOKEN_KEY); } catch { /* ignore */ }
}

export const authClient = createAuthClient({
  baseURL: BASE,
  plugins: [emailOTPClient()],
  fetchOptions: {
    // attach the stored bearer token on every call
    auth: { type: "Bearer", token: () => getBearerToken() },
    // capture a freshly-minted token whenever the server returns one
    onSuccess: (ctx) => {
      const t = ctx.response.headers.get("set-auth-token");
      if (t) setBearerToken(t);
    },
  },
});

const norm = (e) => (e || "").trim().toLowerCase();

export async function sendSignInOtp(email) {
  return authClient.emailOtp.sendVerificationOtp({ email: norm(email), type: "sign-in" });
}

export async function verifySignInOtp(email, otp) {
  return authClient.signIn.emailOtp({ email: norm(email), otp: String(otp).trim() });
}

export async function signOutBetterAuth() {
  try { await authClient.signOut(); } catch { /* ignore */ }
  setBearerToken("");
}
