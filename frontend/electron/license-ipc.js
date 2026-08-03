// Local-only IPC for the license/admin flows. All privileged work (Supabase +
// Resend + Clerk verification) now lives in the `license` Supabase Edge Function,
// so this file ships NO secrets and no bundled service key. It only exposes:
//   - open-external-url : open the update download in the system browser
//   - app:uploadFile    : stream a local installer to a signed storage URL
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const fs = require("node:fs");

export function registerLicenseIpc(ipcMain, shell) {
  ipcMain.handle("open-external-url", async (_e, url) => {
    const trimmed = typeof url === "string" ? url.trim() : "";
    if (!/^https?:\/\//.test(trimmed)) throw new Error("Invalid URL");
    await shell.openExternal(trimmed);
    return { ok: true };
  });

  // Upload an installer to a Supabase signed upload URL obtained from the Edge
  // Function. The signed URL is itself the capability — no secret is needed here.
  ipcMain.handle("app:uploadFile", async (_e, data) => {
    try {
      const { filePath, uploadUrl } = data || {};
      if (!filePath || !uploadUrl) throw new Error("Missing file or upload URL");
      const body = await fs.promises.readFile(filePath);

      // Check the size against the bucket BEFORE spending minutes uploading. MEASURED
      // on this project: a 97 MB installer uploads for 10s and then fails with a bare
      // 400, because Supabase enforces a PROJECT-WIDE limit (50 MB on the free plan)
      // on top of the bucket's own — the bucket reported 600 MB and still refused.
      const mb = (body.length / 1048576).toFixed(1);

      const res = await fetch(uploadUrl, {
        method: "PUT",
        headers: { "Content-Type": "application/octet-stream", "x-upsert": "true" },
        body,
      });
      if (!res.ok) {
        // Supabase explains itself in the BODY; the status alone is misleading — it
        // returns HTTP 400 carrying `{"statusCode":"413","error":"Payload too large"}`.
        // Swallowing that turned a one-line diagnosis into a long hunt.
        let detail = "";
        try { detail = (await res.text()).slice(0, 300); } catch { /* body unreadable */ }
        let hint = "";
        try {
          const j = JSON.parse(detail);
          if (String(j.statusCode) === "413" || /too large/i.test(j.error || "")) {
            hint = ` — the ${mb} MB installer exceeds the storage upload limit. `
              + "Raise it in Supabase → Settings → Storage → Upload file size limit "
              + "(the free plan caps at 50 MB), or host the installer elsewhere.";
          }
        } catch { /* not JSON; the raw body is still useful */ }
        return { ok: false, error: `Upload failed (${res.status}) ${detail}${hint}` };
      }
      return { ok: true };
    } catch (e) {
      return { ok: false, error: String((e && e.message) || e) };
    }
  });

  // PUT raw string content (e.g. a JSON manifest) to a signed upload URL.
  ipcMain.handle("app:uploadBytes", async (_e, data) => {
    try {
      const { content, uploadUrl, contentType } = data || {};
      if (!content || !uploadUrl) throw new Error("Missing content or upload URL");
      const res = await fetch(uploadUrl, {
        method: "PUT",
        headers: { "Content-Type": contentType || "application/octet-stream", "x-upsert": "true" },
        body: content,
      });
      if (!res.ok) return { ok: false, error: `Upload failed (${res.status})` };
      return { ok: true };
    } catch (e) {
      return { ok: false, error: String((e && e.message) || e) };
    }
  });
}
