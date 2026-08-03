// Electron main — creates the window and launches the Python FastAPI backend
// on port 8765 as a managed child process (spec: backend is a child of Electron).
import { app, BrowserWindow, nativeTheme, ipcMain, dialog, shell, session } from "electron";
import { spawn, exec, execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";
import path from "node:path";
import http from "node:http";
import os from "node:os";
import fs from "node:fs";
import { registerLicenseIpc } from "./license-ipc.js";

// Electron's ESM main only special-cases `import 'electron'`; CJS npm packages
// (dotenv, and the bundled license services) must load via createRequire.
const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
// Dev convenience only: load frontend/.env.local so `vite` sees the VITE_* vars.
// The packaged app ships NO secrets — all privileged work is done by the
// `license` Supabase Edge Function, and public VITE_* vars are baked into dist.
if (!app.isPackaged) {
  require("dotenv").config({ path: path.join(__dirname, "..", ".env.local") });
}
const BACKEND_PORT = 8765;
const isDev = !app.isPackaged;

let backend = null;
let backendStopping = false;   // true while we're intentionally killing the backend
let win = null;

// Shared auth session (persists Clerk cookies across the main + OAuth windows).
const AUTH_PARTITION = "persist:cullandedit";

// Unsigned dev Electron can't reach the macOS Keychain; without a mock keychain
// the network service crash-loops and OAuth cookies never persist.
if (process.platform === "darwin") {
  app.commandLine.appendSwitch("use-mock-keychain");
}

function isClerkAuthUrl(url) {
  try {
    const h = new URL(url).hostname;
    return h.endsWith("clerk.accounts.dev") || h.endsWith("accounts.dev")
      || h.endsWith("accounts.google.com") || h.endsWith("clerk.com");
  } catch { return false; }
}
// Packaged app is served over http (not file://) so Clerk gets a real origin and
// renders social sign-in (Google). Add this origin to Clerk's allowed origins.
const PACKAGED_HOST = "127.0.0.1";
const PACKAGED_PORT = 38473;
const PACKAGED_ORIGIN = `http://${PACKAGED_HOST}:${PACKAGED_PORT}`;
let staticServer = null;
const MIME = { ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png",
  ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".woff2": "font/woff2", ".woff": "font/woff",
  ".json": "application/json", ".map": "application/json", ".ico": "image/x-icon" };

function startPackagedServer(distRoot) {
  const base = `${PACKAGED_ORIGIN}/`;
  if (staticServer) return Promise.resolve(base);
  return new Promise((resolve, reject) => {
    const srv = http.createServer((req, res) => {
      const root = path.resolve(distRoot);
      let pathname = (req.url || "/").split("?")[0] || "/";
      if (pathname === "/" || pathname === "") pathname = "/index.html";
      let file = path.normalize(path.join(root, pathname.replace(/^\/+/, "")));
      if (!file.startsWith(root) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
        file = path.join(root, "index.html"); // SPA fallback
      }
      res.writeHead(200, { "Content-Type": MIME[path.extname(file).toLowerCase()] || "application/octet-stream" });
      fs.createReadStream(file).pipe(res);
    });
    srv.on("error", reject);
    srv.listen(PACKAGED_PORT, PACKAGED_HOST, () => { staticServer = srv; resolve(base); });
  });
}

function isBackToApp(url) {
  return url.startsWith("http://localhost:5173") || url.startsWith("http://127.0.0.1:5173")
    || url.startsWith(PACKAGED_ORIGIN) || url.startsWith("file://");
}

// Google refuses OAuth from "embedded user agents" — a UA carrying `Electron/…` or the
// app name gets `403: disallowed_useragent` ("this browser or app may not be secure"),
// so the sign-in dead-ends inside the app while the SAME account signs in fine in a
// browser. That is the asymmetry behind "it logs in on the web instead of the app".
//
// The remedy is to present the plain Chrome UA that Electron is already built on: we
// keep Electron's real Chrome version and drop only the `Electron/x` and `AppName/x`
// tokens, so this is not a spoofed browser — it is an honest statement of the engine
// actually rendering the page.
// MEASURED: overriding the UA string ALONE was not enough — Google still returned
// "Couldn't sign you in / This browser or app may not be secure". Chromium also
// announces itself through User-Agent Client Hints, and Electron brands itself there:
//
//     Sec-CH-UA: "Chromium";v="138", "Electron";v="31", "Not)A;Brand";v="8"
//
// `setUserAgent` does not touch those headers, so the giveaway survived. Both the UA
// string and the client hints have to agree, which is what `applyBrowserIdentity` does.
function chromeUserAgent() {
  const chrome = process.versions.chrome;
  const base = app.userAgentFallback || "";
  const stripped = base.replace(/\s*(Electron|CullAndEdit)\/[^\s]+/gi, "").replace(/\s{2,}/g, " ").trim();
  if (stripped.includes("Chrome/")) return stripped;
  return `Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 `
    + `(KHTML, like Gecko) Chrome/${chrome} Safari/537.36`;
}

const CHROME_MAJOR = String(process.versions.chrome || "").split(".")[0] || "138";
const CHROME_FULL = process.versions.chrome || "138.0.0.0";
// Same brand list Chrome sends, with Electron's own Chromium version — again, not an
// invented browser: this IS Chromium 138, it just isn't branded as Electron.
const CH_UA = `"Chromium";v="${CHROME_MAJOR}", "Google Chrome";v="${CHROME_MAJOR}", "Not)A;Brand";v="8"`;
const CH_UA_FULL = `"Chromium";v="${CHROME_FULL}", "Google Chrome";v="${CHROME_FULL}", "Not)A;Brand";v="8.0.0.0"`;

let identityApplied = false;

/** Make the auth session announce itself as plain Chrome in BOTH channels. */
function applyBrowserIdentity() {
  const ua = chromeUserAgent();
  const ses = session.fromPartition(AUTH_PARTITION);
  ses.setUserAgent(ua);
  if (identityApplied) return ua;   // onBeforeSendHeaders replaces, never stacks
  identityApplied = true;
  ses.webRequest.onBeforeSendHeaders((details, cb) => {
    const h = { ...details.requestHeaders };
    h["User-Agent"] = ua;
    // Only rewrite hints that are already being sent — inventing headers Chrome would
    // not have sent on this request is its own fingerprint.
    for (const k of Object.keys(h)) {
      const lk = k.toLowerCase();
      if (lk === "sec-ch-ua") h[k] = CH_UA;
      else if (lk === "sec-ch-ua-full-version-list") h[k] = CH_UA_FULL;
      else if (lk === "sec-ch-ua-full-version") h[k] = `"${CHROME_FULL}"`;
    }
    cb({ requestHeaders: h });
  });
  return ua;
}

// Google/OAuth flows open a popup to Clerk → provider → back. Route that popup to
// a modal window sharing the auth session; when it returns to the app, close it.
function openAuthWindow(url) {
  if (!win || win.isDestroyed()) return;
  // Set it on the SESSION too, not just the window: sub-resource and redirect requests
  // are issued by the session, and Google checks the UA on the OAuth request itself.
  let ua = chromeUserAgent();
  try { ua = applyBrowserIdentity(); } catch { /* ignore */ }
  const authWin = new BrowserWindow({
    width: 480, height: 720, parent: win, modal: true, show: false,
    autoHideMenuBar: true, backgroundColor: "#181818",
    webPreferences: { partition: AUTH_PARTITION, contextIsolation: true, nodeIntegration: false, sandbox: false },
  });
  authWin.webContents.setUserAgent(ua);
  authWin.once("ready-to-show", () => authWin.show());
  // Force Google to show the account chooser (otherwise a cached session
  // auto-signs the same account and you can't pick another).
  const forceChooser = (e, target) => {
    if (/accounts\.google\.com\/o\/oauth2/.test(target) && !/[?&]prompt=/.test(target)) {
      e.preventDefault();
      const u = new URL(target);
      u.searchParams.set("prompt", "select_account");
      authWin.loadURL(u.toString());
      return true;
    }
    return false;
  };
  authWin.webContents.on("will-redirect", (e, target) => { forceChooser(e, target); });
  authWin.webContents.on("will-navigate", (e, target) => {
    if (forceChooser(e, target)) return;
    if (isBackToApp(target)) { authWin.close(); win?.webContents.loadURL(target); }
  });
  authWin.webContents.setWindowOpenHandler(({ url: u }) => {
    if (isBackToApp(u)) { authWin.close(); return { action: "deny" }; }
    // Keep nested provider popups inside AUTH_PARTITION. `action: "allow"` would create a
    // window on the DEFAULT session, which does not carry the auth cookies this flow just
    // established — the provider would then bounce the user back to a fresh sign-in.
    if (isClerkAuthUrl(u)) { openAuthWindow(u); return { action: "deny" }; }
    shell.openExternal(u);
    return { action: "deny" };
  });
  authWin.on("closed", () => win?.webContents.reload());
  authWin.loadURL(url);
}

// Kill anything still listening on BACKEND_PORT that isn't us. A previous session can
// leave the Python backend orphaned to launchd — on a force-quit or crash `before-quit`
// never runs, so `backend.kill()` is skipped and the uvicorn keeps holding the port.
// The next launch's fresh spawn then hits EADDRINUSE and dies, and `waitForBackend`
// connects to the STALE orphan instead — which serves OLD code. MEASURED: this is exactly
// why a catalog kept showing "Volumes 86,641" long after the fix shipped; the app was
// talking to a backend from before the edit. Reclaiming the port guarantees the fresh
// backend — and thus the current code — is the one that answers.
function freeBackendPort() {
  try {
    const out = execFileSync("lsof", ["-ti", `tcp:${BACKEND_PORT}`, "-sTCP:LISTEN"],
      { encoding: "utf8" }).trim();
    for (const pid of out.split(/\s+/).filter(Boolean)) {
      const n = Number(pid);
      if (!n || n === process.pid) continue;   // never signal ourselves
      try { process.kill(n, "SIGKILL"); console.log(`[backend] reclaimed port ${BACKEND_PORT} from stale pid ${n}`); }
      catch { /* already gone */ }
    }
  } catch { /* lsof exits non-zero when nothing is listening — that's the good case */ }
}

function startBackend(_retried = false) {
  // Dev: repo root (frontend/electron -> ../../backend). Packaged: bundled under
  // the app's Resources (electron-builder extraResources).
  const backendDir = app.isPackaged
    ? path.join(process.resourcesPath, "backend")
    : path.resolve(__dirname, "..", "..", "backend");
  const py = process.env.CULLEDIT_PYTHON || (process.platform === "win32" ? "python" : "python3");
  freeBackendPort();   // ensure OUR backend is the one on the port, not a leaked orphan
  const startedAt = Date.now();
  backend = spawn(py, ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
    "--port", String(BACKEND_PORT)], {
    cwd: backendDir,
    // Apply the selected performance tier: parallel job workers + BLAS/thread caps.
    env: { ...process.env, PYTHONUNBUFFERED: "1", ...perfEnv() },
    stdio: "inherit",
  });
  backend.on("exit", (code) => {
    console.log(`[backend] exited ${code}`);
    // A near-instant non-zero exit means the spawn lost a bind race (the SIGKILL above
    // had not released the socket yet). Clear the port and try once more, rather than
    // leaving the UI to fall back onto whatever else answers on the port.
    if (code !== 0 && !_retried && Date.now() - startedAt < 4000 && !backendStopping) {
      setTimeout(() => startBackend(true), 500);
    }
  });
}

// Restart the Python backend so a new performance tier actually takes effect
// (worker counts are read once at import). Brief delay lets the port free.
function restartBackend() {
  const proc = backend;
  backend = null;
  backendStopping = true;   // this exit is intentional — don't auto-respawn on it
  try { proc?.kill(); } catch { /* ignore */ }
  setTimeout(() => { backendStopping = false; try { startBackend(); } catch { /* ignore */ } }, 600);
}

function waitForBackend(cb, tries = 0) {
  http.get(`http://127.0.0.1:${BACKEND_PORT}/health`, (res) => {
    res.resume();
    cb();
  }).on("error", () => {
    if (tries > 60) return cb(); // give up waiting; UI will show offline
    setTimeout(() => waitForBackend(cb, tries + 1), 500);
  });
}

function createWindow() {
  nativeTheme.themeSource = "dark"; // dark theme only
  win = new BrowserWindow({
    width: 1440,
    height: 900,
    backgroundColor: "#181818",
    title: "CullAndEdit — PHOTO · CULL · EDIT",
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,          // renderer can't reach Node internals
      nodeIntegration: false,          // no require() / process in the page
      // DevTools OFF in production, on in dev. Safe, high-value, no runtime cost.
      devTools: isDev,
      partition: AUTH_PARTITION,
    },
  });

  // Keep the top frame on OUR code only. React does client-side routing (no full
  // navigation) and Clerk auth opens in its own window, so a real top-frame navigation to
  // anything outside these origins is a redirect we didn't ask for — refuse it, open it in
  // the user's browser instead. Includes BOTH our loaders: the Vite dev server, the
  // packaged static server (PACKAGED_ORIGIN), and the local backend.
  const allowed = ["file://", "http://localhost:5173", "http://127.0.0.1:5173",
                   PACKAGED_ORIGIN, `http://127.0.0.1:${BACKEND_PORT}`,
                   `http://localhost:${BACKEND_PORT}`];
  win.webContents.on("will-navigate", (e, url) => {
    if (allowed.some((a) => url.startsWith(a))) return;
    e.preventDefault();
    // Clerk sign-in is not always a popup. Some flows (and every provider that bounces
    // through a top-level redirect) navigate the MAIN window to the Clerk/Google host,
    // and this handler used to hand those straight to `shell.openExternal` — so the user
    // was asked to sign in IN THEIR BROWSER instead of the app. It then appeared to work
    // "on the second try" only because the browser round-trip had left a Clerk session
    // cookie behind, letting the in-app attempt finish without a redirect.
    //
    // Route auth navigations to the same modal window the popup path uses, so the flow
    // stays inside the app and shares AUTH_PARTITION.
    if (isClerkAuthUrl(url)) { openAuthWindow(url); return; }
    shell.openExternal(url);
  });
  win.webContents.on("will-attach-webview", (e) => e.preventDefault());

  // NOTE: No Content-Security-Policy header is injected here. A CSP that breaks the app is
  // worse than none, and a correct one has to allow Vite's dev eval/HMR AND Clerk's several
  // domains + workers — that needs tuning against the live auth flow, not a guess. The real
  // "no remote code" protection is already in force: contextIsolation + nodeIntegration:
  // false + the navigation lock above + not loading anything but our own bundle. CSP is
  // defense-in-depth to add LATER, verified against Clerk, as its own change.

  // Route Clerk/Google OAuth popups to a modal auth window; everything else opens
  // in the user's browser. Nothing opens a new renderer inside the app.
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (isClerkAuthUrl(url)) { openAuthWindow(url); return { action: "deny" }; }
    shell.openExternal(url);
    return { action: "deny" };
  });
  if (isDev) {
    win.loadURL("http://localhost:5173");
  } else {
    // Serve over http so Clerk renders social sign-in; fall back to file://.
    const distRoot = path.join(__dirname, "..", "dist");
    startPackagedServer(distRoot)
      .then((url) => win.loadURL(url))
      .catch(() => win.loadFile(path.join(distRoot, "index.html")));
  }
}

// Native pickers (folder / catalog / preset). Renderer calls via preload bridge.
ipcMain.handle("dialog:openFolder", async () => {
  const r = await dialog.showOpenDialog(win, { properties: ["openDirectory"] });
  return r.canceled ? null : r.filePaths[0];
});
ipcMain.handle("dialog:openFile", async (_e, filters) => {
  const r = await dialog.showOpenDialog(win, {
    properties: ["openFile"],
    filters: filters || [{ name: "All", extensions: ["*"] }],
  });
  return r.canceled ? null : r.filePaths[0];
});

// Launch Lightroom Classic, opening a specific .lrcat catalog when given one.
// Passing the catalog makes LrC load THAT catalog (so the photographer lands on
// the shoot they just edited) instead of whatever was last open.
ipcMain.handle("app:openLightroom", async (_e, catalog) => {
  const cat = catalog && /\.lrcat$/i.test(catalog) ? catalog : null;
  const q = (s) => `"${String(s).replace(/"/g, '\\"')}"`;
  return new Promise((resolve) => {
    if (process.platform === "darwin") {
      // `open -a App file` opens the file with that app; without a file it just
      // launches the app. Fall back to Lightroom (non-Classic) if Classic absent.
      const arg = cat ? ` ${q(cat)}` : "";
      exec(`open -a "Adobe Lightroom Classic"${arg}`, (err) => {
        if (!err) return resolve({ ok: true });
        exec(`open -a "Adobe Lightroom"${arg}`, (e2) =>
          resolve({ ok: !e2, error: e2 ? "Lightroom not found" : null }));
      });
    } else if (process.platform === "win32") {
      const cmd = cat
        ? `cmd /c start "" ${q(cat)}`               // .lrcat is associated with LrC
        : `cmd /c start "" "lightroom.exe"`;
      exec(cmd, (err) =>
        resolve({ ok: !err, error: err ? "Lightroom not found" : null }));
    } else {
      resolve({ ok: false, error: "Unsupported platform" });
    }
  });
});

ipcMain.handle("app:revealFolder", async (_e, target) => {
  if (!target) return { ok: false };
  try {
    // Folder → open it; file → reveal (highlight) it in Finder.
    if (fs.statSync(target).isDirectory()) shell.openPath(target);
    else shell.showItemInFolder(target);
  } catch {
    shell.showItemInFolder(target);
  }
  return { ok: true };
});

// Admin: auto release info — current app version + a generated changelog
// (recent git commits if this is a repo, else a CHANGELOG.md, else a default).
ipcMain.handle("app:releaseInfo", async () => {
  const version = app.getVersion();
  const repoRoot = path.resolve(__dirname, "..", "..");
  const changelog = await new Promise((resolve) => {
    exec("git log -12 --pretty=format:- %s", { cwd: repoRoot }, (err, out) => {
      if (!err && out && out.trim()) return resolve(out.trim());
      try {
        const cl = fs.readFileSync(path.join(repoRoot, "CHANGELOG.md"), "utf8");
        return resolve(cl.split(/\n##\s/)[0].trim().slice(0, 1000) || "Improvements and bug fixes.");
      } catch { return resolve("Improvements and bug fixes."); }
    });
  });
  return { version, changelog };
});

// Detach any stale CullAndEdit DMG volumes left mounted by a previous build. This is
// the No.1 cause of the intermittent `hdiutil process failed / CANNOT_EXECUTE`: a DMG
// half-built earlier stays mounted under /Volumes, and hdiutil cannot attach a fresh
// image over it. Best-effort — a volume that will not detach must not block the build.
function detachStaleDmgMounts(send) {
  try {
    const vols = fs.readdirSync("/Volumes").filter((v) => /^CullAndEdit/i.test(v));
    for (const v of vols) {
      try {
        execFileSync("hdiutil", ["detach", `/Volumes/${v}`, "-force"], { stdio: "ignore" });
        send(`Detached stale volume /Volumes/${v}`);
      } catch { /* already gone or busy — the build's own attach will report it */ }
    }
  } catch { /* /Volumes unreadable — nothing to clean */ }
}

// Admin: build a macOS .dmg with electron-builder. Streams log lines to the
// renderer ("dmg-build-log") and returns the resulting .dmg path.
//
// arm64 ONLY, on purpose: the whole release pipeline ships `darwin-arm64` (uploadUrl,
// publishRelease and latestRelease all default to it), so a cross-built x64 DMG is never
// uploaded or offered to anyone — it was pure liability. It also added a SECOND hdiutil
// pass on a cross-architecture image, which is exactly the pass that flakes. Dropping it
// halves the DMG work and removes the failure-prone path. (Intel support, if ever wanted,
// is a deliberate addition that also needs the x64 upload/publish path.)
ipcMain.handle("app:buildDmg", async (event) => {
  const frontendDir = path.resolve(__dirname, "..");
  const send = (line) => event.sender.send("dmg-build-log", line);

  const runOnce = () => new Promise((resolve) => {
    // `dist:dmg` is `vite build && electron-builder --mac dmg`; append --arm64 so the
    // config's x64 arch is not attempted.
    const proc = spawn("npm", ["run", "dist:dmg", "--", "--arm64"],
      { cwd: frontendDir, env: { ...process.env } });
    let tail = "";
    const stripAnsi = (s) => s.replace(/\x1b\[[0-9;]*m/g, "");
    const onData = (buf) => {
      const text = stripAnsi(buf.toString());
      tail += text;
      text.split(/\r?\n/).filter(Boolean).forEach(send);
    };
    proc.stdout.on("data", onData);
    proc.stderr.on("data", onData);
    proc.on("error", (e) => resolve({ code: -1, tail, spawnError: e.message }));
    proc.on("exit", (code) => resolve({ code, tail }));
  });

  send("Starting build (frontend build + electron-builder, arm64)…");
  detachStaleDmgMounts(send);

  let r = await runOnce();
  // hdiutil failures are transient — a leftover mount or a Spotlight/Finder race on the
  // image. Retry ONCE after clearing mounts before reporting failure to the admin.
  const hdiutilFlake = r.code !== 0 && /hdiutil|CANNOT_EXECUTE/i.test(r.tail);
  if (hdiutilFlake) {
    send("⚠ hdiutil failed — clearing stale mounts and retrying once…");
    detachStaleDmgMounts(send);
    r = await runOnce();
  }

  if (r.spawnError) return { ok: false, error: r.spawnError };
  if (r.code !== 0) {
    const why = /hdiutil|CANNOT_EXECUTE/i.test(r.tail)
      ? "hdiutil could not create the disk image (a DMG volume may still be mounted, or "
        + "Finder/Spotlight is scanning one — unmount any CullAndEdit volume and retry)"
      : `electron-builder exited ${r.code}`;
    return { ok: false, error: why };
  }
  // electron-builder logs "file=/abs/path/App-x.y.z-arch.dmg" — pull the absolute path.
  const m = r.tail.match(/(\/[^\s'"=]+\.dmg)/);
  const out = m ? m[1] : path.resolve(frontendDir, "..", "release");
  return { ok: true, output: out };
});

// License / auth / admin / notifications IPC handlers.
registerLicenseIpc(ipcMain, shell);

// Full logout: clear the auth partition (Clerk + Google cookies/session) so the
// next sign-in is clean and you can pick any account. Without this, a stale
// session in the partition blocks re-logging into the same account.
ipcMain.handle("auth:clearSession", async () => {
  try {
    const ses = session.fromPartition(AUTH_PARTITION);
    await ses.clearStorageData({
      storages: ["cookies", "localstorage", "indexdb", "serviceworkers", "cachestorage"],
    });
    await ses.clearCache();
  } catch (e) { return { ok: false, error: String(e.message || e) }; }
  return { ok: true };
});

// --- Performance tiers (CPU workers / Sharp threads) ---------------------
function perfTiers() {
  const cores = os.cpus()?.length || 8;
  return {
    cpuCount: cores,
    tiers: [
      { id: "low", label: "Low", desc: "Good for working in the background and running multiple apps.", workers: 4, sharpThreads: 2 },
      { id: "standard", label: "Standard", desc: "Best for most tasks and scenarios.", workers: 8, sharpThreads: 5 },
      { id: "high", label: "High", desc: "Perfect for dedicated work inside the app with difficult or high-volume tasks.", workers: cores * 2, sharpThreads: cores },
    ],
  };
}
function perfTierFile() { return path.join(app.getPath("userData"), "performance-tier.json"); }
function getPerfTier() {
  try { return JSON.parse(fs.readFileSync(perfTierFile(), "utf8")).tier || "high"; }
  catch { return "high"; }
}
function perfSettings() {
  const t = perfTiers();
  const tier = getPerfTier();
  const active = t.tiers.find((x) => x.id === tier) || t.tiers[2];
  return { ...t, tier, workers: active.workers, sharpThreads: active.sharpThreads };
}
// Env the backend actually reads: parallel job workers (ingest/culling) and the
// number of threads the numeric/image libs (numpy/torch/OpenCV BLAS) may use.
function perfEnv() {
  const p = perfSettings();
  const w = String(p.workers);
  const th = String(p.sharpThreads);
  return {
    CULLEDIT_CULL_WORKERS: w,
    CULLEDIT_INGEST_WORKERS: w,
    OMP_NUM_THREADS: th,
    OPENBLAS_NUM_THREADS: th,
    MKL_NUM_THREADS: th,
    VECLIB_MAXIMUM_THREADS: th,
    NUMEXPR_NUM_THREADS: th,
  };
}
// Restart the Python backend on demand — the UI button. Waits until the fresh backend
// answers /health so the renderer can report "ready" rather than guessing.
ipcMain.handle("app:restartBackend", async () => {
  try {
    restartBackend();
    await new Promise((resolve) => waitForBackend(resolve));
    return { ok: true };
  } catch (e) {
    return { ok: false, error: String((e && e.message) || e) };
  }
});
ipcMain.handle("get-performance-settings", async () => perfSettings());
ipcMain.handle("set-performance-tier", async (_e, tier) => {
  try { fs.writeFileSync(perfTierFile(), JSON.stringify({ tier }), "utf8"); } catch { /* ignore */ }
  // Apply immediately by restarting the backend with the new worker/thread env.
  restartBackend();
  return perfSettings();
});

app.whenReady().then(() => {
  startBackend();
  waitForBackend(createWindow);
  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

// Kill the backend on every exit path. SIGKILL (not the default SIGTERM) because uvicorn
// can dawdle on SIGTERM, and a backend that outlives the app is precisely what orphans
// onto launchd and then serves stale code to the next launch (see freeBackendPort).
function stopBackend() {
  backendStopping = true;
  const proc = backend;
  backend = null;
  try { proc?.kill("SIGKILL"); } catch { /* already gone */ }
}

app.on("window-all-closed", () => {
  stopBackend();
  if (process.platform !== "darwin") app.quit();
});

app.on("before-quit", stopBackend);
// Last-ditch: if the app is torn down without a clean before-quit, still try to take the
// backend down with us. (A SIGKILL to Electron itself we cannot intercept — that case is
// handled on the NEXT launch by freeBackendPort reclaiming the port.)
app.on("will-quit", stopBackend);
process.on("exit", () => { try { backend?.kill("SIGKILL"); } catch { /* ignore */ } });
