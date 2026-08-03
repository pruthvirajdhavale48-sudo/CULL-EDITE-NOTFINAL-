// AI model distribution. Admin trains locally, publishes the model to Supabase
// storage (via the Edge Function's signed upload URL) + a public manifest; every
// app checks the manifest on startup and installs a newer model into its backend,
// so AI WB/Exposure auto-improve without an app update.
import { useLicense } from "./licenseClient.js";
import { api } from "../api.js";

const cull = typeof window !== "undefined" ? window.cullApi : undefined;
const FN_URL = import.meta.env.VITE_LICENSE_FN_URL || "";
// https://<ref>.supabase.co/functions/v1/license -> https://<ref>.supabase.co
const SB_BASE = FN_URL.replace(/\/functions\/v1\/license\/?$/, "");
const MANIFEST_URL = SB_BASE
  ? `${SB_BASE}/storage/v1/object/public/releases/models/latest.json`
  : "";

// User side: install the latest published model if it's newer than the local one.
export async function checkAndInstallModel() {
  if (!MANIFEST_URL) return { ok: false };
  try {
    const res = await fetch(`${MANIFEST_URL}?t=${Date.now()}`, { cache: "no-store" });
    if (!res.ok) return { ok: false };
    const manifest = await res.json(); // { version, url, ... }
    const local = await api.modelInfo().catch(() => ({ version: 0 }));
    if (!manifest.version || manifest.version <= (local.version || 0)) {
      return { ok: true, upToDate: true };
    }
    await api.installModel(manifest.url, manifest.version, manifest);
    return { ok: true, installed: manifest.version };
  } catch (e) {
    return { ok: false, error: String(e.message || e) };
  }
}

// Admin: publish the freshly trained local model to all users.
export function usePublishModel() {
  const lic = useLicense();
  return async function publishModel({ version, nSamples }) {
    const info = await api.modelInfo();
    if (!info?.installed || !info.path) throw new Error("No trained model to publish");
    // 1) upload the model file from the admin's backend to storage.
    const up = await lic.uploadUrl({ platform: "models", fileName: `style_ridge_${version}.npz` });
    if (!up?.ok) throw new Error(up?.error || "Could not get upload URL");
    const putModel = await cull.uploadFile({ filePath: info.path, uploadUrl: up.uploadUrl });
    if (!putModel?.ok) throw new Error(putModel?.error || "Model upload failed");
    // 2) write the public manifest so every app can discover it.
    const manifest = { version, url: up.publicUrl, trained_at: new Date().toISOString(), n_samples: nSamples };
    const man = await lic.uploadUrl({ platform: "models", fileName: "latest.json" });
    if (!man?.ok) throw new Error(man?.error || "Could not get manifest URL");
    const putMan = await cull.uploadBytes({
      content: JSON.stringify(manifest), uploadUrl: man.uploadUrl, contentType: "application/json",
    });
    if (!putMan?.ok) throw new Error(putMan?.error || "Manifest upload failed");
    return { ok: true, version };
  };
}
