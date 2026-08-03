# License backend — Supabase Edge Function

All privileged license/admin/notification/release logic runs in the `license`
Edge Function. It holds the **only** copy of the Supabase service key, the Clerk
secret, and the Resend key. The desktop app ships **zero secrets** — it calls
this function with the signed-in user's Clerk token, which the function verifies
server-side to derive a *trusted* email.

```
app (renderer)  --Clerk token-->  license Edge Function  --service key-->  Supabase
                                          |
                                   verifyToken(Clerk) -> trusted email -> isAdmin()
```

## One-time setup

```bash
# from the repo root: /Volumes/Work/CULL&EDIT
supabase login
supabase link --project-ref kmjtgieawfqbpfswzpfh
```

## 1. Set the function secrets (never shipped in the DMG)

```bash
supabase secrets set \
  LICENSE_SUPABASE_URL="https://kmjtgieawfqbpfswzpfh.supabase.co" \
  LICENSE_SUPABASE_SERVICE_KEY="<service_role key from Supabase → Settings → API>" \
  CLERK_SECRET_KEY="sk_test_...    (Clerk → API keys → Secret key)" \
  LICENSE_RESEND_API_KEY="re_..." \
  LICENSE_RESEND_FROM="CullAndEdit <licenses@cullandedit.com>" \
  LICENSE_SIGNUP_DURATION="1_month" \
  LICENSE_ADMIN_EMAILS="cullandedit@gmail.com"
```

(`SUPABASE_URL` / `SUPABASE_SERVICE_ROLE_KEY` are auto-injected by the platform,
but this function reads the `LICENSE_`-prefixed copies so nothing is ambiguous.)

## 2. Deploy the function

```bash
supabase functions deploy license --no-verify-jwt
```

`--no-verify-jwt` is required: the caller authenticates with a **Clerk** token,
not a Supabase JWT. The function does its own verification with `CLERK_SECRET_KEY`.

The endpoint is then:
`https://kmjtgieawfqbpfswzpfh.supabase.co/functions/v1/license`
— already set as `VITE_LICENSE_FN_URL` in `frontend/.env.local`.

## 3. Point the app at it (public, safe-to-ship values only)

In `frontend/.env.local`:

```
VITE_CLERK_PUBLISHABLE_KEY=pk_test_...        # public
VITE_LICENSE_FN_URL=https://kmjtgieawfqbpfswzpfh.supabase.co/functions/v1/license
VITE_SUPABASE_ANON_KEY=<anon public key>      # Supabase → Settings → API → "anon public"
```

Only `VITE_*` vars are baked into the build. The service key / Clerk secret /
Resend key in the lower half of `.env.local` are for local reference and are
**never** bundled (`.env.local` is no longer in electron-builder `extraResources`).

## 4. Build the app

```bash
cd frontend
npm run build        # vite build — no license bundle step anymore
npm run dist:dmg     # -> ../release/CullAndEdit-<version>.dmg
```

## Verify no secrets ship

```bash
grep -rl "service_role\|sk_test_\|re_[A-Za-z0-9]" frontend/dist   # must print nothing
```

## What the function exposes (POST `{ action, ...params }`, Bearer = Clerk token)

| action            | who    | maps to |
|-------------------|--------|---------|
| check             | user   | `licenses` lookup (admin ⇒ `{admin:true}`) |
| activate          | user   | `activate_license` RPC |
| userPlan          | user   | `licenses` latest row |
| provisionSignup / resend | user | issue/re-issue a key + Resend email |
| adminList         | admin  | `admin_list_licenses` RPC |
| adminCreate       | admin  | `admin_create_license` RPC + email |
| adminRenew        | admin  | in-place `licenses` update + email |
| adminUpdateStatus | admin  | `admin_update_license_status` RPC |
| adminDelete       | admin  | `admin_delete_license` RPC |
| notifications     | user   | `app_broadcasts` (active) |
| publishBroadcast  | admin  | `admin_publish_app_broadcast` RPC |
| latestRelease     | user   | `get_latest_app_release` RPC |
| publishRelease    | admin  | `admin_publish_app_release` RPC |
| uploadUrl         | admin  | signed upload URL for the `releases` bucket |

Admin is decided by the **verified** email vs `LICENSE_ADMIN_EMAILS` — the client
cannot spoof it.
