-- CullAndEdit license backend — licenses, releases, broadcasts + RPCs + storage.
-- Idempotent: safe to run more than once. Applied to the app's own Supabase project.

create extension if not exists pgcrypto with schema extensions;

-- ============================ licenses ====================================
create table if not exists public.licenses (
  id uuid primary key default gen_random_uuid(),
  email text not null,
  key_hash text not null unique,
  key_hint text not null,
  status text not null default 'pending'
    check (status in ('pending', 'active', 'revoked')),
  duration text not null
    check (duration in ('1_day', '1_week', '1_month', '6_months', '1_year', 'lifetime')),
  expires_at timestamptz,
  created_at timestamptz not null default now(),
  activated_at timestamptz,
  updated_at timestamptz not null default now()
);
create index if not exists licenses_email_idx on public.licenses (lower(email));
create index if not exists licenses_status_idx on public.licenses (status);

create or replace function public.touch_license_updated_at()
returns trigger language plpgsql as $$
begin new.updated_at = now(); return new; end; $$;

drop trigger if exists licenses_updated_at on public.licenses;
create trigger licenses_updated_at
  before update on public.licenses
  for each row execute function public.touch_license_updated_at();

create or replace function public.is_license_admin(p_admin_email text)
returns boolean language sql immutable as $$
  select lower(trim(coalesce(p_admin_email, ''))) = 'cullandedit@gmail.com';
$$;

create or replace function public.license_duration_interval(p_duration text)
returns interval language sql immutable as $$
  select case p_duration
    when '1_day' then interval '1 day'
    when '1_week' then interval '7 days'
    when '1_month' then interval '30 days'
    when '6_months' then interval '183 days'
    when '1_year' then interval '365 days'
    else null
  end;
$$;

-- activation starts the clock (final version, activate by pre-hashed key)
drop function if exists public.activate_license(text, text);
create or replace function public.activate_license(p_email text, p_key_hash text)
returns json language plpgsql security definer set search_path = public as $$
declare
  v_row licenses%rowtype;
  v_expires_at timestamptz;
begin
  select * into v_row from licenses
  where key_hash = trim(p_key_hash) and lower(email) = lower(trim(p_email)) limit 1;
  if not found then return json_build_object('ok', false, 'error', 'Invalid license key for this account'); end if;
  if v_row.status = 'revoked' then return json_build_object('ok', false, 'error', 'This license has been revoked'); end if;
  if v_row.status = 'active' and v_row.expires_at is not null and v_row.expires_at < now() then
    return json_build_object('ok', false, 'error', 'This license has expired'); end if;

  if v_row.duration = 'lifetime' then v_expires_at := null;
  elsif v_row.activated_at is null then v_expires_at := now() + public.license_duration_interval(v_row.duration);
  else v_expires_at := v_row.expires_at; end if;

  if v_expires_at is not null and v_expires_at < now() then
    return json_build_object('ok', false, 'error', 'This license has expired'); end if;

  update licenses set status = 'active', activated_at = coalesce(activated_at, now()), expires_at = v_expires_at
  where id = v_row.id returning * into v_row;

  return json_build_object('ok', true, 'licenseId', v_row.id, 'expiresAt', v_row.expires_at,
    'duration', v_row.duration, 'status', 'active');
end; $$;

create or replace function public.admin_list_licenses(p_admin_email text)
returns setof licenses language plpgsql security definer set search_path = public as $$
begin
  if not public.is_license_admin(p_admin_email) then raise exception 'forbidden'; end if;
  return query select * from licenses order by created_at desc;
end; $$;

create or replace function public.admin_create_license(
  p_admin_email text, p_user_email text, p_duration text,
  p_key_hash text, p_key_hint text, p_expires_at timestamptz)
returns json language plpgsql security definer set search_path = public as $$
declare v_row licenses%rowtype;
begin
  if not public.is_license_admin(p_admin_email) then raise exception 'forbidden'; end if;
  insert into licenses (email, key_hash, key_hint, status, duration, expires_at)
  values (lower(trim(p_user_email)), p_key_hash, p_key_hint, 'pending', p_duration, p_expires_at)
  returning * into v_row;
  return json_build_object('ok', true, 'license', row_to_json(v_row));
end; $$;

create or replace function public.admin_update_license_status(p_admin_email text, p_license_id uuid, p_status text)
returns json language plpgsql security definer set search_path = public as $$
declare v_row licenses%rowtype;
begin
  if not public.is_license_admin(p_admin_email) then raise exception 'forbidden'; end if;
  if p_status not in ('pending', 'active', 'revoked') then raise exception 'invalid status'; end if;
  update licenses set status = p_status,
    activated_at = case when p_status = 'active' then coalesce(activated_at, now()) else activated_at end
  where id = p_license_id returning * into v_row;
  if not found then return json_build_object('ok', false, 'error', 'License not found'); end if;
  return json_build_object('ok', true, 'license', row_to_json(v_row));
end; $$;

create or replace function public.admin_delete_license(p_admin_email text, p_license_id uuid)
returns json language plpgsql security definer set search_path = public as $$
declare v_deleted integer;
begin
  if not public.is_license_admin(p_admin_email) then raise exception 'forbidden'; end if;
  delete from licenses where id = p_license_id;
  get diagnostics v_deleted = row_count;
  if v_deleted = 0 then return json_build_object('ok', false, 'error', 'License not found'); end if;
  return json_build_object('ok', true);
end; $$;

-- ============================ app releases ================================
create table if not exists public.app_releases (
  id uuid primary key default gen_random_uuid(),
  version text not null,
  platform text not null default 'darwin-arm64'
    check (platform in ('darwin-arm64', 'darwin-x64', 'win32-x64')),
  changelog text not null default '',
  download_url text not null,
  published_by text not null,
  published_at timestamptz not null default now(),
  is_active boolean not null default true
);
create index if not exists app_releases_platform_active_idx
  on public.app_releases (platform, is_active, published_at desc);

create or replace function public.get_latest_app_release(p_platform text)
returns json language plpgsql security definer set search_path = public as $$
declare v_row app_releases%rowtype;
begin
  select * into v_row from app_releases
  where platform = coalesce(nullif(trim(p_platform), ''), 'darwin-arm64') and is_active = true
  order by published_at desc limit 1;
  if not found then return json_build_object('ok', true, 'release', null); end if;
  return json_build_object('ok', true, 'release', json_build_object(
    'version', v_row.version, 'platform', v_row.platform, 'changelog', v_row.changelog,
    'download_url', v_row.download_url, 'published_at', v_row.published_at, 'published_by', v_row.published_by));
end; $$;

create or replace function public.admin_publish_app_release(
  p_admin_email text, p_version text, p_platform text, p_changelog text, p_download_url text)
returns json language plpgsql security definer set search_path = public as $$
declare
  v_version text := trim(coalesce(p_version, ''));
  v_platform text := coalesce(nullif(trim(p_platform), ''), 'darwin-arm64');
  v_changelog text := trim(coalesce(p_changelog, ''));
  v_download_url text := trim(coalesce(p_download_url, ''));
begin
  if not public.is_license_admin(p_admin_email) then return json_build_object('ok', false, 'error', 'Only admins can publish app updates'); end if;
  if v_version = '' then return json_build_object('ok', false, 'error', 'Version is required'); end if;
  if v_download_url = '' then return json_build_object('ok', false, 'error', 'Download URL is required'); end if;
  if v_platform not in ('darwin-arm64', 'darwin-x64', 'win32-x64') then return json_build_object('ok', false, 'error', 'Unsupported platform'); end if;
  update app_releases set is_active = false where platform = v_platform and is_active = true;
  insert into app_releases (version, platform, changelog, download_url, published_by)
  values (v_version, v_platform, v_changelog, v_download_url, lower(trim(p_admin_email)));
  return json_build_object('ok', true, 'version', v_version, 'platform', v_platform);
end; $$;

-- ============================ storage bucket =============================
insert into storage.buckets (id, name, public, file_size_limit)
values ('releases', 'releases', true, 629145600)
on conflict (id) do update set public = excluded.public, file_size_limit = excluded.file_size_limit;

drop policy if exists "Public read app releases" on storage.objects;
create policy "Public read app releases" on storage.objects
  for select to public using (bucket_id = 'releases');

-- ============================ broadcasts =================================
create table if not exists public.app_broadcasts (
  id uuid primary key default gen_random_uuid(),
  title text not null,
  message text not null default '',
  kind text not null default 'broadcast' check (kind in ('broadcast', 'info', 'warning')),
  action_url text,
  published_by text not null,
  published_at timestamptz not null default now(),
  expires_at timestamptz,
  is_active boolean not null default true
);
create index if not exists app_broadcasts_active_idx on public.app_broadcasts (is_active, published_at desc);

create or replace function public.get_active_app_broadcasts()
returns json language plpgsql security definer set search_path = public as $$
declare v_rows json;
begin
  select coalesce(json_agg(row_to_json(t) order by t.published_at desc), '[]'::json) into v_rows
  from (select id, title, message, kind, action_url, published_by, published_at, expires_at
    from app_broadcasts where is_active = true and (expires_at is null or expires_at > now())
    order by published_at desc limit 20) t;
  return json_build_object('ok', true, 'broadcasts', v_rows);
end; $$;

create or replace function public.admin_publish_app_broadcast(
  p_admin_email text, p_title text, p_message text,
  p_kind text default 'broadcast', p_action_url text default null, p_expires_at timestamptz default null)
returns json language plpgsql security definer set search_path = public as $$
declare
  v_title text := trim(coalesce(p_title, ''));
  v_message text := trim(coalesce(p_message, ''));
  v_kind text := coalesce(nullif(trim(p_kind), ''), 'broadcast');
  v_action_url text := nullif(trim(coalesce(p_action_url, '')), '');
  v_id uuid;
begin
  if not public.is_license_admin(p_admin_email) then return json_build_object('ok', false, 'error', 'Only admins can publish broadcasts'); end if;
  if v_title = '' then return json_build_object('ok', false, 'error', 'Title is required'); end if;
  if v_kind not in ('broadcast', 'info', 'warning') then return json_build_object('ok', false, 'error', 'Unsupported notification kind'); end if;
  insert into app_broadcasts (title, message, kind, action_url, published_by, expires_at)
  values (v_title, v_message, v_kind, v_action_url, lower(trim(p_admin_email)), p_expires_at)
  returning id into v_id;
  return json_build_object('ok', true, 'id', v_id, 'title', v_title, 'kind', v_kind);
end; $$;

-- ============================ grants ====================================
grant execute on function public.activate_license(text, text) to anon, authenticated, service_role;
grant execute on function public.admin_list_licenses(text) to service_role;
grant execute on function public.admin_create_license(text, text, text, text, text, timestamptz) to service_role;
grant execute on function public.admin_update_license_status(text, uuid, text) to service_role;
grant execute on function public.admin_delete_license(text, uuid) to service_role;
grant execute on function public.get_latest_app_release(text) to anon, authenticated, service_role;
grant execute on function public.admin_publish_app_release(text, text, text, text, text) to service_role;
grant execute on function public.get_active_app_broadcasts() to anon, authenticated, service_role;
grant execute on function public.admin_publish_app_broadcast(text, text, text, text, text, timestamptz) to service_role;
grant select, insert, update, delete on public.licenses to service_role;
grant select, insert, update, delete on public.app_broadcasts to service_role;
grant select, insert, update, delete on public.app_releases to service_role;
