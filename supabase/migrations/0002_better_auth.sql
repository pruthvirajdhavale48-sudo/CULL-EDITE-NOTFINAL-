-- Better Auth core schema (replaces Clerk as the identity provider).
-- Matches better-auth ^1.6 default Postgres layout (singular table names, camelCase columns
-- => quoted identifiers). Lives in the SAME database as the license tables, so the `license`
-- Edge Function can resolve a session -> user email without a cross-service call.
--
-- Verify against the installed version before deploying:
--   cd frontend && npx @better-auth/cli@latest generate   # prints the exact schema
-- then reconcile any diff here. Apply with:  supabase db push   (or run in the SQL editor).

create table if not exists "user" (
  "id"            text primary key,
  "name"          text,
  "email"         text not null unique,
  "emailVerified" boolean not null default false,
  "image"         text,
  "createdAt"     timestamptz not null default now(),
  "updatedAt"     timestamptz not null default now()
);

create table if not exists "session" (
  "id"        text primary key,
  "userId"    text not null references "user"("id") on delete cascade,
  "token"     text not null unique,
  "expiresAt" timestamptz not null,
  "ipAddress" text,
  "userAgent" text,
  "createdAt" timestamptz not null default now(),
  "updatedAt" timestamptz not null default now()
);

create table if not exists "account" (
  "id"                    text primary key,
  "userId"                text not null references "user"("id") on delete cascade,
  "accountId"             text not null,
  "providerId"            text not null,
  "accessToken"           text,
  "refreshToken"          text,
  "idToken"               text,
  "accessTokenExpiresAt"  timestamptz,
  "refreshTokenExpiresAt" timestamptz,
  "scope"                 text,
  "password"              text,
  "createdAt"             timestamptz not null default now(),
  "updatedAt"             timestamptz not null default now()
);

create table if not exists "verification" (
  "id"         text primary key,
  "identifier" text not null,
  "value"      text not null,
  "expiresAt"  timestamptz not null,
  "createdAt"  timestamptz not null default now(),
  "updatedAt"  timestamptz not null default now()
);

create index if not exists "session_userId_idx"     on "session" ("userId");
create index if not exists "session_token_idx"      on "session" ("token");
create index if not exists "verification_ident_idx" on "verification" ("identifier");

-- These tables are written ONLY by the auth Edge Function via the service role (Better Auth
-- uses a privileged pooled connection), never by end users directly, so Row-Level Security is
-- enabled with NO public policies — the anon/authenticated roles get no access.
alter table "user"         enable row level security;
alter table "session"      enable row level security;
alter table "account"      enable row level security;
alter table "verification" enable row level security;
