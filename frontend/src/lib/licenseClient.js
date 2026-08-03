// Calls the `license` Supabase Edge Function with the signed-in user's Clerk
// token. All secrets (service key, Clerk secret, Resend) live in the function —
// the app ships only these PUBLIC values.
import { useAuthToken } from "../auth/session.js";

const FN_URL = import.meta.env.VITE_LICENSE_FN_URL;         // https://<ref>.supabase.co/functions/v1/license
const ANON = import.meta.env.VITE_SUPABASE_ANON_KEY || "";  // safe to ship

// Public list of admin emails (baked at build). The server independently verifies
// admin on every privileged action, so this only controls the local UI/gate —
// it lets the admin in even if the license backend is unreachable.
export const ADMIN_EMAILS = (import.meta.env.VITE_ADMIN_EMAILS || "cullandedit@gmail.com")
  .split(",").map((e) => e.trim().toLowerCase()).filter(Boolean);
export const isAdminEmail = (e) => ADMIN_EMAILS.includes((e || "").trim().toLowerCase());

export async function callLicense(action, params, token) {
  if (!FN_URL) return { ok: false, error: "License function URL not configured" };
  try {
    const res = await fetch(FN_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(ANON ? { apikey: ANON } : {}),
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify({ action, ...(params || {}) }),
    });
    return await res.json();
  } catch (e) {
    return { ok: false, error: String(e.message || e) };
  }
}

// React hook: bound methods that always send a fresh session token (Clerk or Better Auth,
// whichever provider is active — see auth/session.js).
export function useLicense() {
  const getToken = useAuthToken();
  const call = async (action, params) => callLicense(action, params, await getToken());
  return {
    check: () => call("check"),
    activate: (licenseKey) => call("activate", { licenseKey }),
    userPlan: () => call("userPlan"),
    resend: () => call("resend"),
    provisionSignup: () => call("provisionSignup"),
    adminList: () => call("adminList"),
    adminCreate: (d) => call("adminCreate", d),
    adminRenew: (d) => call("adminRenew", d),
    adminUpdateStatus: (d) => call("adminUpdateStatus", d),
    adminDelete: (d) => call("adminDelete", d),
    notifications: () => call("notifications"),
    publishBroadcast: (d) => call("publishBroadcast", d),
    latestRelease: (platform) => call("latestRelease", { platform }),
    publishRelease: (d) => call("publishRelease", d),
    uploadUrl: (d) => call("uploadUrl", d),
    async isAdmin() { const r = await this.check(); return r?.admin === true; },
  };
}
