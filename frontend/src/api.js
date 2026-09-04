// Thin client for the local FastAPI backend (port 8765). No external hosts.
const bridge = typeof window !== "undefined" ? window.cullApi : undefined;
const BASE = (bridge && bridge.baseUrl) || "http://127.0.0.1:8765";

async function req(path, opts = {}) {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json();
}

export const api = {
  health: () => req("/health"),
  providers: () => req("/providers"),
  models: () => req("/models"),
  summary: () => req("/summary"),

  // --- classification settings (AI Classification panel) ---------------------
  // Global settings live OUTSIDE /jobs: `/jobs/{job_id}` is registered first and
  // swallows any two-segment /jobs/... path.
  classificationSettings: () => req("/classification-settings"),
  saveClassificationSettings: (patch) =>
    req("/classification-settings", { method: "PUT", body: JSON.stringify(patch) }),
  resetClassificationSettings: () =>
    req("/classification-settings/reset", { method: "POST", body: "{}" }),
  projectClassificationSettings: (id) => req(`/jobs/${id}/classification-settings`),
  saveProjectClassificationSettings: (id, patch) =>
    req(`/jobs/${id}/classification-settings`,
        { method: "PUT", body: JSON.stringify(patch) }),
  resetProjectClassificationSettings: (id) =>
    req(`/jobs/${id}/classification-settings`, { method: "DELETE" }),

  // --- style-training data quality ------------------------------------------
  // What a catalog can actually TEACH, per slider, BEFORE an hour of decoding.
  inspectCatalogs: (catalogs, targets = null) =>
    req("/style/inspect-catalogs",
        { method: "POST", body: JSON.stringify({ catalogs, targets }) }),
  trainTargets: () => req("/style/train-targets"),

  // Smart Groups / AI classification — never wired to any screen until now. `getCategories`
  // 404s/409s until POST classify has run at least once; callers must treat that as
  // "no data yet", never as an error to surface loudly.
  getCategories: (id) => req(`/jobs/${id}/categories`),
  startClassify: (id, preset) =>
    req(`/jobs/${id}/classify`, { method: "POST", body: JSON.stringify({ preset }) }),
  classifyStatus: (id) => req(`/jobs/${id}/classify/status`),
  // One photo's manual category correction — ALWAYS wins over the automatic labels.
  // `keys` is the frame's complete desired set: including a new key adds it, omitting
  // one that was there removes it.
  correctFrameCategories: (id, basename, keys) =>
    req(`/jobs/${id}/frames/${encodeURIComponent(basename)}/categories`,
        { method: "POST", body: JSON.stringify({ keys }) }),
  renameCategory: (id, key, name) =>
    req(`/jobs/${id}/categories/rename`, { method: "POST", body: JSON.stringify({ key, name }) }),
  mergeCategories: (id, from_keys, into_key) =>
    req(`/jobs/${id}/categories/merge`,
        { method: "POST", body: JSON.stringify({ from_keys, into_key }) }),
  // Attribute search over classification metadata — a plain AND-of-tokens filter, not
  // an LLM call, so it's instant and costs nothing extra.
  searchCategories: (id, q) =>
    req(`/jobs/${id}/categories/search?q=${encodeURIComponent(q)}`),
  // `job_id` in the path is unused by the handler (the taxonomy is global) — any job
  // id works, so callers pass whichever one they already have on screen.
  categoryTaxonomy: (id) => req(`/jobs/${id}/categories/taxonomy`),

  listJobs: () => req("/jobs"),
  // History shows RUNS, not jobs: one click of Edit/Cull fans out into a job per folder.
  listRuns: () => req("/jobs/runs"),
  // History tab: continue a job that was interrupted, or drop it from the list.
  resumeJob: (id) => req(`/jobs/${id}/resume`, { method: "POST", body: "{}" }),
  deleteJob: (id) => req(`/jobs/${id}`, { method: "DELETE" }),
  // Empty the History list. Job records only — photos and catalogs are untouched, and
  // anything still running is kept.
  clearJobs: (kind = null) =>
    req("/jobs/clear", { method: "POST", body: JSON.stringify({ kind }) }),
  // `extra_folders`: additional catalog folders culled as ONE session with source_folder
  // (a shoot split across card folders). Omitted/empty keeps the single-folder behaviour.
  // color_labels: {Selected:"Green", Extra:"Yellow", Rejected:"Red"} — which Lightroom
  // colour each bucket gets written as. "None" = no label for that bucket.
  createJob: (name, source_folder, delivery_cap, catalog_path = null, filters = null, kind = "cull",
              run_id = null, run_label = null, extra_folders = null, color_labels = null) =>
    req("/jobs", { method: "POST", body: JSON.stringify({ name, source_folder, delivery_cap, catalog_path, filters, kind, run_id, run_label, extra_folders, color_labels }) }),
  getJob: (id) => req(`/jobs/${id}`),
  ingest: (id) => req(`/jobs/${id}/ingest`, { method: "POST", body: "{}" }),
  cull: (id, delivery_cap) =>
    req(`/jobs/${id}/cull`, { method: "POST", body: JSON.stringify({ delivery_cap }) }),
  // options = detection settings from the Culling Settings panel
  startCulling: (id, delivery_cap, options = null) =>
    req(`/jobs/${id}/start-culling`, { method: "POST", body: JSON.stringify({ delivery_cap, options }) }),
  startIngest: (id) => req(`/jobs/${id}/start-ingest`, { method: "POST", body: "{}" }),
  cancelJob: (id) => req(`/jobs/${id}/cancel`, { method: "POST", body: "{}" }),
  // Re-save an already-culled job's verdicts to the catalog / sidecars without re-culling —
  // used to retry the write after Lightroom (which had the catalog open) is closed.
  writeCatalog: (id) => req(`/jobs/${id}/write-catalog`, { method: "POST", body: "{}" }),
  // limit defaults high on purpose: it used to cap at 5000, so a 7,629-photo shoot
  // silently hid 2,629 photos from the review grid (the header read "5000 photos" while
  // culling reported 7629/7629). Callers that know the real count should still pass it.
  getFrames: (id, limit = 200000, offset = 0) => req(`/jobs/${id}/frames?limit=${limit}&offset=${offset}`),
  setBucket: (id, basename, bucket) =>
    req(`/jobs/${id}/frames/${encodeURIComponent(basename)}/bucket`,
      { method: "POST", body: JSON.stringify({ bucket }) }),
  framePreviewUrl: (id, basename, w) =>
    `${BASE}/jobs/${id}/frames/${encodeURIComponent(basename)}/preview${w ? `?w=${w}` : ""}`,
  resolveWb: (id, wbOpts = {}) => req(`/jobs/${id}/resolve-wb`, { method: "POST", body: JSON.stringify(wbOpts) }),
  // --- AI Retouch (Module 7) ---
  retouchStatus: () => req("/retouch/status"),
  retouchDownload: (keys = null, force = false) =>
    req("/retouch/download", { method: "POST", body: JSON.stringify({ keys, force }) }),
  retouchPreview: (src, dst = null, sliders = null) =>
    req("/retouch/preview", { method: "POST", body: JSON.stringify({ src, dst, sliders }) }),
  retouchRun: (pairs, sliders = null) =>
    req("/retouch/run", { method: "POST", body: JSON.stringify({ pairs, sliders }) }),
  retouchRunFolder: (opts) =>   // { folder?, files?, out_dir?, fmt?, sliders? }
    req("/retouch/run-folder", { method: "POST", body: JSON.stringify(opts) }),
  retouchRunProgress: () => req("/retouch/run-progress"),
  // serve a LOCAL image (optionally downscaled) as an <img> src — for the editor preview/filmstrip
  retouchImageUrl: (path, w = 0) =>
    `${BASE}/retouch/image?path=${encodeURIComponent(path)}${w ? `&w=${w}` : ""}`,
  retouchFaces: (path) => req(`/retouch/faces?path=${encodeURIComponent(path)}`),
  retouchList: (folder) => req(`/retouch/list?folder=${encodeURIComponent(folder)}`),
  retouchFlyawayDebugUrl: (path, strength = 60, w = 1500) =>
    `${BASE}/retouch/flyaway-debug?path=${encodeURIComponent(path)}&strength=${strength}&w=${w}`,
  // live single-photo retouch -> returns an object URL to the rendered JPEG (revoke when done)
  retouchPreviewLive: async (src, sliders, w = 1400) => {
    const res = await fetch(`${BASE}/retouch/preview-live`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ src, sliders, w }),
    });
    if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
    return URL.createObjectURL(await res.blob());
  },
  deliver: (id, out_dir, options = {}) =>
    req(`/jobs/${id}/deliver`, { method: "POST", body: JSON.stringify({ out_dir, ...options }) }),
  startDeliver: (id, out_dir, options = {}) =>
    req(`/jobs/${id}/start-deliver`, { method: "POST", body: JSON.stringify({ out_dir, ...options }) }),

  listPresets: (kind) => req(`/presets${kind ? `?kind=${kind}` : ""}`),
  importPreset: (path) => req("/presets/import", { method: "POST", body: JSON.stringify({ path }) }),
  deletePreset: (id) => req(`/presets/${id}`, { method: "DELETE" }),
  activatePreset: (id) => req(`/presets/${id}/activate`, { method: "POST", body: "{}" }),

  styleStats: () => req("/style/stats"),
  // Admin training + model distribution
  // aspects: which parts of the model to teach — ["wb"] | ["exposure"] | ["profile"].
  // Omitted = train everything (the behaviour before aspects existed).
  // rebuild: discard the existing model and fit from scratch on exactly these catalogs.
  // The only way to correct a model that has drifted — every other path preserves it.
  trainCatalog: (catalogs, aspects = null, rebuild = false) =>
    req("/style/train-catalog", { method: "POST", body: JSON.stringify({ catalogs, aspects, rebuild }) }),
  trainAspects: () => req("/style/train-aspects"),
  trainProgress: () => req("/style/train-progress"),
  trainCancel: () => req("/style/train-cancel", { method: "POST", body: "{}" }),
  modelInfo: () => req("/style/model-info"),
  installModel: (url, version, manifest) =>
    req("/style/install-model", { method: "POST", body: JSON.stringify({ url, version, manifest }) }),
  modelFileUrl: () => `${BASE}/style/model-file`,
  scanFolder: (path) => req("/catalog/scan", { method: "POST", body: JSON.stringify({ path }) }),
  lrcatTree: (path) => req("/catalog/lrcat", { method: "POST", body: JSON.stringify({ path }) }),
  smartScan: (catalog_path, folder) =>
    req("/catalog/smart-scan", { method: "POST", body: JSON.stringify({ catalog_path, folder }) }),
  // Filters panel: available star ratings / labels / flags / cameras / file types.
  catalogFilters: (path, folders = null) =>
    req("/catalog/filters", { method: "POST", body: JSON.stringify({ path, folders }) }),
  // How many photos the current filter selection actually matches.
  filterCount: (catalog_path, folders, filters) =>
    req("/catalog/filter-count", { method: "POST", body: JSON.stringify({ catalog_path, folders, filters }) }),
};

// Native dialogs (Electron) with a graceful browser fallback (prompt()).
export const dialogs = {
  isElectron: !!(bridge && bridge.isElectron),
  async selectFolder() {
    if (bridge && bridge.selectFolder) return bridge.selectFolder();
    return window.prompt("Enter folder path");
  },
  async selectFile(filters) {
    if (bridge && bridge.selectFile) return bridge.selectFile(filters);
    return window.prompt("Enter file path");
  },
  async openLightroom(catalog) {
    if (bridge && bridge.openLightroom) return bridge.openLightroom(catalog);
    return { ok: false, error: "Only available in the desktop app" };
  },
  async revealFolder(folder) {
    if (bridge && bridge.revealFolder) return bridge.revealFolder(folder);
    return { ok: false };
  },
  // Absolute path of a dropped File. Uses the preload bridge, falling back to
  // the Chromium-populated file.path (works after a plain renderer reload).
  pathForFile(file) {
    if (bridge && bridge.pathForFile) {
      const p = bridge.pathForFile(file);
      if (p) return p;
    }
    return file && file.path;
  },
};

// Given a drop event, return { path, isDirectory } for the first item.
// All dropped items (multi-select). Returns [{path, isDirectory}, ...].
export function droppedPaths(e) {
  const dt = e.dataTransfer;
  if (!dt || !dt.files) return [];
  const items = dt.items ? Array.from(dt.items) : [];
  const out = [];
  Array.from(dt.files).forEach((file, i) => {
    const path = dialogs.pathForFile(file);
    if (!path) return;
    const entry = items[i] && items[i].webkitGetAsEntry && items[i].webkitGetAsEntry();
    const isDirectory = entry ? entry.isDirectory : (file.type === "" && !/\.\w+$/.test(path));
    out.push({ path, isDirectory });
  });
  return out;
}

export function droppedPath(e) {
  const dt = e.dataTransfer;
  if (!dt) return null;
  const item = dt.items && dt.items[0];
  const entry = item && item.webkitGetAsEntry && item.webkitGetAsEntry();
  const file = dt.files && dt.files[0];
  const path = file ? dialogs.pathForFile(file) : null;
  const isDirectory = entry ? entry.isDirectory : (file && file.type === "" && !/\.\w+$/.test(path || ""));
  return path ? { path, isDirectory } : null;
}

export function parentDir(p) {
  if (!p) return p;
  const i = Math.max(p.lastIndexOf("/"), p.lastIndexOf("\\"));
  return i > 0 ? p.slice(0, i) : p;
}
