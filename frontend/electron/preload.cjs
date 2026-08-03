// Preload — safe bridge to the local backend + native file pickers.
const { contextBridge, ipcRenderer, webUtils } = require("electron");

contextBridge.exposeInMainWorld("cullApi", {
  baseUrl: "http://127.0.0.1:8765",
  selectFolder: () => ipcRenderer.invoke("dialog:openFolder"),
  selectFile: (filters) => ipcRenderer.invoke("dialog:openFile", filters),
  // Resolve the absolute path of a dropped File (Electron 29+ safe API).
  pathForFile: (file) => {
    try { return webUtils.getPathForFile(file); }
    catch { return file && file.path; }
  },
  openLightroom: (catalog) => ipcRenderer.invoke("app:openLightroom", catalog),
  revealFolder: (folder) => ipcRenderer.invoke("app:revealFolder", folder),
  // Admin: auto version + changelog, and build a macOS .dmg installer.
  releaseInfo: () => ipcRenderer.invoke("app:releaseInfo"),
  buildDmg: (data) => ipcRenderer.invoke("app:buildDmg", data),
  // Stream a local installer to a signed storage URL (from the Edge Function).
  uploadFile: (data) => ipcRenderer.invoke("app:uploadFile", data),
  uploadBytes: (data) => ipcRenderer.invoke("app:uploadBytes", data),
  onDmgBuildLog: (cb) => {
    const h = (_e, line) => cb(line);
    ipcRenderer.on("dmg-build-log", h);
    return () => ipcRenderer.removeListener("dmg-build-log", h);
  },
  isElectron: true,
});

// Local-only bridge. All license/admin/notification/release logic now lives in
// the `license` Supabase Edge Function (called from the renderer with the Clerk
// token via src/lib/licenseClient.js) — nothing here touches a secret.
contextBridge.exposeInMainWorld("licenseApi", {
  // performance tiers (local machine tuning)
  getPerformanceSettings: () => ipcRenderer.invoke("get-performance-settings"),
  setPerformanceTier: (tier) => ipcRenderer.invoke("set-performance-tier", tier),
  // restart the Python backend (picks up updated code / clears a wedged process)
  restartBackend: () => ipcRenderer.invoke("app:restartBackend"),
  // clear the Electron auth partition (Clerk/Google cookies) on logout
  clearAuthSession: () => ipcRenderer.invoke("auth:clearSession"),
  // open the update download link in the system browser
  openExternalUrl: (url) => ipcRenderer.invoke("open-external-url", url),
  isElectron: true,
});
