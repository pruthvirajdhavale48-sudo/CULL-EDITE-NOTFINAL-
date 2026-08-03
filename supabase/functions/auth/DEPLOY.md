# `auth` Edge Function — Better Auth (replaces Clerk)

Email-OTP sign-in + Bearer sessions, stored in Supabase Postgres. The desktop app calls this
for sign-in; the `license` function verifies the resulting session via `/get-session`. Clerk
stays wired and default until you flip `VITE_AUTH_PROVIDER=better-auth` — so this is a
non-destructive switch you can test first and roll back instantly.

## 1. Apply the database schema
```bash
supabase db push          # applies supabase/migrations/0002_better_auth.sql
# sanity-check against the installed better-auth version:
cd frontend && npx @better-auth/cli@latest generate   # diff vs 0002 if anything changed
```

## 2. Set secrets
```bash
# a strong secret signs sessions
supabase secrets set BETTER_AUTH_SECRET=$(openssl rand -hex 32)

# public URL of THIS function
supabase secrets set BETTER_AUTH_URL=https://<ref>.supabase.co/functions/v1/auth

# Postgres connection — use the POOLER (port 6543), Settings → Database → Connection pooling
supabase secrets set AUTH_DATABASE_URL='postgresql://postgres.<ref>:<DB_PWD>@aws-0-<region>.pooler.supabase.com:6543/postgres'

# origins allowed to call auth (the Electron renderer + dev + the function origin)
supabase secrets set BETTER_AUTH_TRUSTED_ORIGINS='app://.,http://localhost:5173,https://<ref>.supabase.co'

# OTP email delivery (reuses the same Resend key as the license function)
supabase secrets set LICENSE_RESEND_API_KEY=<re_...> LICENSE_RESEND_FROM='CullAndEdit <onboarding@resend.dev>'

# let the license function verify Better Auth sessions
supabase secrets set AUTH_FN_URL=https://<ref>.supabase.co/functions/v1/auth
```
`<ref>` is `kmjtgieawfqbpfswzpfh` for this project.

## 3. Deploy
```bash
supabase functions deploy auth --no-verify-jwt      # Better Auth does its own auth
supabase functions deploy license --no-verify-jwt   # redeploy: now dual-verifies BA + Clerk
```

## 4. Smoke-test (before flipping the app)
```bash
BASE=https://<ref>.supabase.co/functions/v1/auth
# request a code
curl -s -X POST "$BASE/email-otp/send-verification-otp" \
  -H 'content-type: application/json' -d '{"email":"you@example.com","type":"sign-in"}'
# verify it (grab OTP from the email) — response carries a `set-auth-token` header
curl -si -X POST "$BASE/sign-in/email-otp" \
  -H 'content-type: application/json' -d '{"email":"you@example.com","otp":"123456"}' | grep -i set-auth-token
# then confirm the license function accepts that token
curl -s -X POST https://<ref>.supabase.co/functions/v1/license \
  -H "authorization: Bearer <token>" -H 'content-type: application/json' -d '{"action":"check"}'
```

## 5. Flip the app
Set `frontend/.env.local` → `VITE_AUTH_PROVIDER=better-auth`, rebuild, and sign in with an email
code. The "Development mode" Clerk badge is gone (there's no Clerk widget anymore). Licenses
are keyed by email, so existing users keep their license after switching providers.

## Rollback
Set `VITE_AUTH_PROVIDER=clerk` and rebuild. Nothing else to undo — Clerk was never removed.

## Notes / caveats
- **Routing / basePath:** `index.ts` sets `basePath: "/functions/v1/auth"` to match the
  deployed URL path. If the smoke-test curls 404, the runtime is handing the function a
  different path — try `basePath: "/auth"` or `"/"` and redeploy. This is the most likely
  first-run hiccup; everything else is standard Better Auth.
- **Runtime:** Better Auth runs on the Supabase Deno runtime via `npm:` imports + `npm:pg`
  against the pooler. If `pg` misbehaves on the edge runtime, switch `database:` in `index.ts`
  to a Kysely Postgres dialect (same connection string) — the rest is unchanged.
- **OAuth:** email-OTP only, deliberately (Google OAuth is blocked inside the Electron shell —
  see `frontend/src/auth/AuthGate.jsx`). Social logins can be added later for the browser build.
- **Clerk removal:** once Better Auth is proven in production, delete the Clerk deps, the Clerk
  branch in `AuthGate.jsx`, and `CLERK_SECRET_KEY` — the `license` function already no-ops Clerk
  when `CLERK_SECRET` is empty.
