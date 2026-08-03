// Supabase Edge Function: `license`
// The ONLY place the Supabase service role key + Clerk secret + Resend key live.
// The desktop app calls this with the signed-in user's Clerk session token; we
// verify it server-side, derive the TRUSTED email, and do all privileged work.
// Deploy:  supabase functions deploy license --no-verify-jwt
// Secrets: supabase secrets set LICENSE_SUPABASE_URL=... LICENSE_SUPABASE_SERVICE_KEY=... \
//                               CLERK_SECRET_KEY=... LICENSE_RESEND_API_KEY=... LICENSE_RESEND_FROM=... \
//                               LICENSE_SIGNUP_DURATION=1_month
import { createClient } from "npm:@supabase/supabase-js@2";
import { createClerkClient, verifyToken } from "npm:@clerk/backend@1";

const SUPABASE_URL = Deno.env.get("LICENSE_SUPABASE_URL")!;
const SERVICE_KEY = Deno.env.get("LICENSE_SUPABASE_SERVICE_KEY")!;
const CLERK_SECRET = Deno.env.get("CLERK_SECRET_KEY")!;
const RESEND_KEY = Deno.env.get("LICENSE_RESEND_API_KEY") || "";
const RESEND_FROM = Deno.env.get("LICENSE_RESEND_FROM") || "CullAndEdit <onboarding@resend.dev>";
const SIGNUP_DURATION = Deno.env.get("LICENSE_SIGNUP_DURATION") || "1_month";
const ADMIN_EMAILS = new Set((Deno.env.get("LICENSE_ADMIN_EMAILS") || "cullandedit@gmail.com")
  .split(",").map((e) => e.trim().toLowerCase()).filter(Boolean));

const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, content-type, apikey",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};
const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { ...cors, "Content-Type": "application/json" } });

const sb = createClient(SUPABASE_URL, SERVICE_KEY, { auth: { persistSession: false } });
const clerk = createClerkClient({ secretKey: CLERK_SECRET });
const norm = (e: string | null | undefined) => (e ?? "").trim().toLowerCase();
const isAdmin = (e: string) => ADMIN_EMAILS.has(norm(e));

// ---- license key helpers (mirror the app) --------------------------------
const UPPER = "ABCDEFGHJKLMNPQRSTUVWXYZ", LOWER = "abcdefghjkmnpqrstuvwxyz",
  DIGITS = "23456789", SPECIAL = "#@!$%&*+-=";
const rint = (n: number) => Math.floor((crypto.getRandomValues(new Uint32Array(1))[0] / 2 ** 32) * n);
const pick = (s: string) => s[rint(s.length)];
function segment() {
  const all = UPPER + LOWER + DIGITS + SPECIAL;
  const arr = [pick(UPPER), pick(LOWER), pick(DIGITS), pick(SPECIAL), pick(all), pick(all), pick(all), pick(all)];
  for (let i = arr.length - 1; i > 0; i--) { const j = rint(i + 1); [arr[i], arr[j]] = [arr[j], arr[i]]; }
  return arr.join("");
}
const genKey = () => `${segment()}-${segment()}-${segment()}`;
async function hashKey(key: string) {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(key.trim()));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}
const keyHint = (key: string) => key.trim().slice(0, 8);
const durLabel: Record<string, string> = { "1_day": "1 day", "1_week": "1 week", "1_month": "1 month", "6_months": "6 months", "1_year": "1 year", lifetime: "Lifetime" };
const DUR_DAYS: Record<string, number> = { "1_day": 1, "1_week": 7, "1_month": 30, "6_months": 183, "1_year": 365 };
function computeExpiresAt(duration: string): string | null {
  if (duration === "lifetime" || !(duration in DUR_DAYS)) return null;
  const d = new Date();
  d.setDate(d.getDate() + DUR_DAYS[duration]);
  return d.toISOString();
}

async function sendKeyEmail(to: string, key: string, duration: string, renewal = false) {
  if (!RESEND_KEY) return { ok: false, error: "email not configured" };
  const subject = renewal ? "Your CullAndEdit license was renewed" : "Your CullAndEdit license key";
  const html = `<div style="font-family:system-ui;color:#222"><h2>CullAndEdit</h2>
    <p>Your ${durLabel[duration] || duration} license key:</p>
    <p style="font-size:20px;font-family:monospace;background:#f4f4f4;padding:12px;border-radius:8px">${key}</p>
    <p>Open CullAndEdit, sign in as <b>${to}</b>, and paste this key to activate.</p></div>`;
  const r = await fetch("https://api.resend.com/emails", {
    method: "POST", headers: { Authorization: `Bearer ${RESEND_KEY}`, "Content-Type": "application/json" },
    body: JSON.stringify({ from: RESEND_FROM, to, subject, html }),
  });
  return r.ok ? { ok: true } : { ok: false, error: `email ${r.status}` };
}

// ---- auth: verify the session token → trusted email -----------------------
// Provider-agnostic. Tries Better Auth first (the new provider) by asking the `auth` Edge
// Function to resolve the session server-side; falls back to Clerk so BOTH work during the
// migration. Set AUTH_FN_URL to enable the Better Auth path; unset = pure Clerk (zero overhead).
const AUTH_FN_URL = Deno.env.get("AUTH_FN_URL") || ""; // https://<ref>.supabase.co/functions/v1/auth

async function betterAuthEmail(token: string): Promise<string | null> {
  if (!AUTH_FN_URL) return null;
  try {
    const r = await fetch(`${AUTH_FN_URL}/get-session`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (!r.ok) return null;
    const d = await r.json();
    return norm(d?.user?.email) || null;
  } catch {
    return null;
  }
}

async function clerkEmail(token: string): Promise<string | null> {
  if (!CLERK_SECRET) return null;
  try {
    const payload = await verifyToken(token, { secretKey: CLERK_SECRET });
    const user = await clerk.users.getUser(payload.sub as string);
    const primary = user.emailAddresses.find((e) => e.id === user.primaryEmailAddressId);
    return norm(primary?.emailAddress || user.emailAddresses[0]?.emailAddress);
  } catch {
    return null;
  }
}

async function authedEmail(req: Request): Promise<string | null> {
  const auth = req.headers.get("authorization") || "";
  const token = auth.startsWith("Bearer ") ? auth.slice(7) : "";
  if (!token) return null;
  return (await betterAuthEmail(token)) || (await clerkEmail(token));
}

Deno.serve(async (req) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: cors });
  if (req.method !== "POST") return json({ ok: false, error: "POST only" }, 405);

  const email = await authedEmail(req);
  if (!email) return json({ ok: false, error: "Not authenticated" }, 401);

  let body: any = {};
  try { body = await req.json(); } catch { /* empty */ }
  const action = body.action as string;
  const admin = isAdmin(email);
  const needAdmin = () => { if (!admin) throw new Error("Admin access required"); };

  try {
    switch (action) {
      // ---- user (operates on the TRUSTED email only) --------------------
      case "check": {
        if (admin) return json({ ok: true, admin: true });
        const { data } = await sb.from("licenses").select("*").eq("email", email)
          .eq("status", "active").order("activated_at", { ascending: false }).limit(5);
        const now = Date.now();
        const valid = (data || []).find((r: any) => !r.expires_at || new Date(r.expires_at).getTime() > now);
        if (valid) return json({ ok: true });
        const expired = (data || []).some((r: any) => r.expires_at && new Date(r.expires_at).getTime() <= now);
        return json({ ok: false, expired, error: expired ? "Your license has expired." : "License key required" });
      }
      case "activate": {
        const { data, error } = await sb.rpc("activate_license", { p_email: email, p_key_hash: await hashKey(body.licenseKey || "") });
        if (error) return json({ ok: false, error: error.message });
        return json(data?.ok ? { ok: true } : { ok: false, error: data?.error || "Could not activate" });
      }
      case "userPlan": {
        if (admin) return json({ ok: true, plan: { statusLabel: "Admin", billingCycle: "Full access", startDateLabel: "—", endDateLabel: "Never", renewsLabel: "Never", isLifetime: true, isExpired: false } });
        const { data } = await sb.from("licenses").select("*").eq("email", email)
          .in("status", ["pending", "active"]).order("created_at", { ascending: false }).limit(1).maybeSingle();
        if (!data) return json({ ok: true, plan: null });
        const exp = data.expires_at ? new Date(data.expires_at) : null;
        return json({ ok: true, plan: {
          statusLabel: data.status === "active" ? "Active" : "Trialing",
          billingCycle: durLabel[data.duration] || data.duration,
          startDateLabel: new Date(data.activated_at || data.created_at).toLocaleDateString(),
          endDateLabel: exp ? exp.toLocaleDateString() : "Never",
          renewsLabel: exp ? exp.toLocaleDateString() : "Never",
          isLifetime: data.duration === "lifetime", isExpired: !!(exp && exp.getTime() < Date.now()),
        } });
      }
      case "provisionSignup":
      case "resend": {
        // Provision a signup license (or re-issue a key onto the latest one) for the
        // TRUSTED email, then email it. Mirrors the original direct-table flow.
        if (admin) return json({ ok: true }); // admins don't need a key
        const key = genKey();
        const kh = await hashKey(key);
        const hint = keyHint(key);
        // latest non-revoked license for this email
        const { data: latest } = await sb.from("licenses").select("*").eq("email", email)
          .neq("status", "revoked").order("created_at", { ascending: false }).limit(1).maybeSingle();
        if (latest) {
          const isExpired = latest.expires_at && new Date(latest.expires_at).getTime() < Date.now();
          const { error } = await sb.from("licenses").update({
            key_hash: kh, key_hint: hint,
            ...(isExpired ? { status: "pending", expires_at: null, activated_at: null } : {}),
          }).eq("id", latest.id);
          if (error) return json({ ok: false, error: error.message });
        } else {
          const { error } = await sb.from("licenses").insert({
            email, key_hash: kh, key_hint: hint, status: "pending",
            duration: SIGNUP_DURATION, expires_at: null,
          });
          if (error) return json({ ok: false, error: error.message });
        }
        const mail = await sendKeyEmail(email, key, SIGNUP_DURATION);
        return json({ ok: mail.ok, error: mail.error });
      }

      // ---- admin (verified email must be admin) -------------------------
      case "adminList": {
        needAdmin();
        const { data, error } = await sb.rpc("admin_list_licenses", { p_admin_email: email });
        return error ? json({ ok: false, error: error.message }) : json({ ok: true, licenses: data || [] });
      }
      case "adminCreate": {
        needAdmin();
        const key = genKey();
        const { error } = await sb.rpc("admin_create_license", {
          p_admin_email: email, p_user_email: norm(body.userEmail), p_duration: body.duration,
          p_key_hash: await hashKey(key), p_key_hint: keyHint(key), p_expires_at: null,
        });
        if (error) return json({ ok: false, error: error.message });
        const mail = body.sendEmail !== false ? await sendKeyEmail(norm(body.userEmail), key, body.duration) : { ok: false };
        return json({ ok: true, licenseKey: key, emailSent: mail.ok, emailError: mail.error });
      }
      case "adminRenew": {
        needAdmin();
        // Extend an existing license in place (same key) — direct table update.
        const { data: row, error: fErr } = await sb.from("licenses").select("*").eq("id", body.licenseId).maybeSingle();
        if (fErr) return json({ ok: false, error: fErr.message });
        if (!row) return json({ ok: false, error: "License not found" });
        const duration = body.duration || row.duration;
        const expiresAt = computeExpiresAt(duration);
        const { error } = await sb.from("licenses").update({
          status: "active", duration, expires_at: expiresAt,
          activated_at: row.activated_at ?? new Date().toISOString(),
        }).eq("id", body.licenseId);
        if (error) return json({ ok: false, error: error.message });
        if (body.sendEmail !== false && RESEND_KEY) {
          const when = expiresAt ? new Date(expiresAt).toLocaleDateString() : "never (lifetime)";
          await fetch("https://api.resend.com/emails", {
            method: "POST", headers: { Authorization: `Bearer ${RESEND_KEY}`, "Content-Type": "application/json" },
            body: JSON.stringify({ from: RESEND_FROM, to: row.email, subject: "Your CullAndEdit license was renewed",
              html: `<div style="font-family:system-ui"><h2>CullAndEdit</h2><p>Your license has been renewed (${durLabel[duration] || duration}). It now expires: <b>${when}</b>. Your existing key still works.</p></div>` }),
          }).catch(() => {});
        }
        return json({ ok: true });
      }
      case "adminUpdateStatus": {
        needAdmin();
        const { error } = await sb.rpc("admin_update_license_status", { p_admin_email: email, p_license_id: body.licenseId, p_status: body.status });
        return error ? json({ ok: false, error: error.message }) : json({ ok: true });
      }
      case "adminDelete": {
        needAdmin();
        const { error } = await sb.rpc("admin_delete_license", { p_admin_email: email, p_license_id: body.licenseId });
        return error ? json({ ok: false, error: error.message }) : json({ ok: true });
      }

      // ---- notifications + releases -------------------------------------
      case "notifications": {
        const now = Date.now();
        const { data } = await sb.from("app_broadcasts")
          .select("id,title,message,kind,action_url,published_at,expires_at,is_active")
          .eq("is_active", true).order("published_at", { ascending: false }).limit(20);
        const notifications = (data || [])
          .filter((n: any) => !n.expires_at || new Date(n.expires_at).getTime() > now)
          .map((n: any) => ({ id: n.id, title: n.title, message: n.message, kind: n.kind, action_url: n.action_url, publishedAt: n.published_at }));
        return json({ ok: true, notifications });
      }
      case "publishBroadcast": {
        needAdmin();
        const { error } = await sb.rpc("admin_publish_app_broadcast", {
          p_admin_email: email, p_title: (body.title || "").trim(), p_message: (body.message || "").trim(),
          p_kind: body.kind || "broadcast", p_action_url: body.actionUrl || null, p_expires_at: body.expiresAt || null,
        });
        return error ? json({ ok: false, error: error.message }) : json({ ok: true });
      }
      case "latestRelease": {
        const { data, error } = await sb.rpc("get_latest_app_release", { p_platform: body.platform || "darwin-arm64" });
        if (error) return json({ ok: false, error: error.message });
        const rel = (data as any)?.release || null;
        if (!rel) return json({ ok: true });
        return json({ ok: true, version: rel.version, changelog: rel.changelog, download_url: rel.download_url, platform: rel.platform });
      }
      case "publishRelease": {
        needAdmin();
        const { data, error } = await sb.rpc("admin_publish_app_release", {
          p_admin_email: email, p_version: (body.version || "").trim(), p_platform: body.platform || "darwin-arm64",
          p_changelog: (body.changelog || "").trim(), p_download_url: (body.downloadUrl || "").trim(),
        });
        if (error) return json({ ok: false, error: error.message });
        return (data as any)?.ok ? json({ ok: true, version: (data as any).version }) : json({ ok: false, error: (data as any)?.error || "Publish failed" });
      }
      case "uploadUrl": {
        needAdmin();
        // Match the app's storage layout: bucket "releases", path "<platform>/<file>".
        const platform = body.platform || "darwin-arm64";
        const path = `${platform}/${body.fileName}`;
        const { data, error } = await sb.storage.from("releases").createSignedUploadUrl(path, { upsert: true });
        if (error) return json({ ok: false, error: error.message });
        // Make the PUT URL absolute so the desktop app can stream the file to it directly.
        const uploadUrl = data.signedUrl.startsWith("http") ? data.signedUrl : `${SUPABASE_URL}${data.signedUrl}`;
        const pub = sb.storage.from("releases").getPublicUrl(path);
        return json({ ok: true, uploadUrl, token: data.token, path, publicUrl: pub.data.publicUrl });
      }

      default:
        return json({ ok: false, error: `Unknown action: ${action}` }, 400);
    }
  } catch (e) {
    return json({ ok: false, error: e instanceof Error ? e.message : String(e) }, 400);
  }
});
