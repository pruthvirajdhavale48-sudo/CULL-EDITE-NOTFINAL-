import React, { useEffect, useState } from "react";
import s from "../App.module.css";
import { useLicense } from "../lib/licenseClient.js";

const cull = typeof window !== "undefined" ? window.cullApi : undefined;
const openExternal = (url) => window.licenseApi?.openExternalUrl?.(url);

// Compare dotted versions: returns true if `a` is strictly newer than `b`.
function isNewer(a, b) {
  const pa = String(a || "").split(".").map((n) => parseInt(n, 10) || 0);
  const pb = String(b || "").split(".").map((n) => parseInt(n, 10) || 0);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    if ((pa[i] || 0) > (pb[i] || 0)) return true;
    if ((pa[i] || 0) < (pb[i] || 0)) return false;
  }
  return false;
}

// Checks the license Edge Function for the latest published release and prompts
// the user to download it when it's newer than the running app.
export default function UpdateBanner() {
  const lic = useLicense();
  const [update, setUpdate] = useState(null);
  const [dismissed, setDismissed] = useState(false);

  useEffect(() => {
    (async () => {
      try {
        const info = await cull?.releaseInfo?.();
        const current = info?.version || "0.0.0";
        const rel = await lic.latestRelease("darwin-arm64");
        if (rel?.ok && rel.version && isNewer(rel.version, current)) {
          setUpdate({ version: rel.version, changelog: rel.changelog, downloadUrl: rel.download_url });
        }
      } catch { /* ignore */ }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (!update || dismissed) return null;
  return (
    <div className={s.updateBar}>
      <span>🚀 <b>Update {update.version}</b> is available. {update.changelog || ""}</span>
      <span className={s.updateActions}>
        <button className={s.updateBtn} onClick={() => openExternal(update.downloadUrl)}>Download</button>
        <button className={s.updateX} onClick={() => setDismissed(true)}>✕</button>
      </span>
    </div>
  );
}
