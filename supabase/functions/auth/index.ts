// Supabase Edge Function: `auth`
// Better Auth server (replaces Clerk). Email-OTP sign-in (Electron-safe — Google OAuth is a
// dead end inside the Electron shell) + Bearer tokens so the desktop app can send the session
// as `Authorization: Bearer <token>` exactly like it did with Clerk. Sessions live in Supabase
// Postgres; the `license` function resolves a session -> email via /get-session.
//
// Deploy:  supabase functions deploy auth --no-verify-jwt
// Secrets: supabase secrets set \
//   BETTER_AUTH_SECRET=$(openssl rand -hex 32) \
//   BETTER_AUTH_URL=https://<ref>.supabase.co/functions/v1/auth \
//   AUTH_DATABASE_URL='postgresql://postgres.<ref>:<pwd>@aws-0-<region>.pooler.supabase.com:6543/postgres' \
//   BETTER_AUTH_TRUSTED_ORIGINS='app://.,http://localhost:5173,https://<ref>.supabase.co' \
//   LICENSE_RESEND_API_KEY=... LICENSE_RESEND_FROM='CullAndEdit <onboarding@resend.dev>'
import { betterAuth } from "npm:better-auth@1.6.25";
import { bearer, emailOTP } from "npm:better-auth@1.6.25/plugins";
import { Pool } from "npm:pg@8";

const DB_URL = Deno.env.get("AUTH_DATABASE_URL")!;
const RESEND_KEY = Deno.env.get("LICENSE_RESEND_API_KEY") || "";
const RESEND_FROM = Deno.env.get("LICENSE_RESEND_FROM") || "CullAndEdit <onboarding@resend.dev>";
const TRUSTED = (Deno.env.get("BETTER_AUTH_TRUSTED_ORIGINS") || "")
  .split(",").map((s) => s.trim()).filter(Boolean);

// Supabase's pooler terminates TLS with a cert node-postgres won't chain-verify; the
// connection is still encrypted. Same posture Supabase's own examples use for edge → pooler.
const pool = new Pool({ connectionString: DB_URL, ssl: { rejectUnauthorized: false }, max: 3 });

async function sendOtpEmail(to: string, otp: string): Promise<void> {
  if (!RESEND_KEY) {
    console.warn("LICENSE_RESEND_API_KEY not set — OTP not emailed:", otp);
    return;
  }
  const html = `<div style="font-family:system-ui;color:#222"><h2>CullAndEdit</h2>
    <p>Your sign-in code:</p>
    <p style="font-size:28px;font-family:monospace;letter-spacing:4px;background:#f4f4f4;padding:12px 16px;border-radius:8px;display:inline-block">${otp}</p>
    <p style="color:#666">This code expires in 10 minutes. If you didn't request it, ignore this email.</p></div>`;
  const r = await fetch("https://api.resend.com/emails", {
    method: "POST",
    headers: { Authorization: `Bearer ${RESEND_KEY}`, "Content-Type": "application/json" },
    body: JSON.stringify({ from: RESEND_FROM, to, subject: "Your CullAndEdit sign-in code", html }),
  });
  if (!r.ok) console.error("OTP email failed", r.status, await r.text());
}

const auth = betterAuth({
  database: pool,
  secret: Deno.env.get("BETTER_AUTH_SECRET")!,
  baseURL: Deno.env.get("BETTER_AUTH_URL")!,       // full public URL incl. /functions/v1/auth
  basePath: "/functions/v1/auth",
  trustedOrigins: TRUSTED,
  emailAndPassword: { enabled: false },            // email-code only (matches the working flow)
  plugins: [
    emailOTP({
      otpLength: 6,
      expiresIn: 600,                              // 10 minutes
      sendVerificationOnSignUp: true,
      // First sign-in with a given email creates the user; the license system keys off the
      // email, so a Clerk user's email keeps its existing license after switching.
      async sendVerificationOTP({ email, otp }) {
        await sendOtpEmail(email, otp);
      },
    }),
    bearer(),                                      // accept + issue Authorization: Bearer tokens
  ],
});

// --- CORS (the desktop renderer + browser build call this cross-origin) -----------------
const cors: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, content-type, apikey, x-requested-with",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  // let the client READ the freshly-minted bearer token off the response
  "Access-Control-Expose-Headers": "set-auth-token",
};

Deno.serve(async (req) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: cors });
  const res = await auth.handler(req);
  const headers = new Headers(res.headers);
  for (const [k, v] of Object.entries(cors)) headers.set(k, v);
  return new Response(res.body, { status: res.status, headers });
});
