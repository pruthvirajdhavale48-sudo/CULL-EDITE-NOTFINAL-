// Full logout: clear the Clerk session + the Electron auth partition
// (Clerk/Google cookies), then reload — so the next sign-in is completely clean
// and any account (including the same one) can log in again.
export async function fullLogout(signOut) {
  const lic = typeof window !== "undefined" ? window.licenseApi : undefined;
  try { await signOut?.(); } catch { /* ignore */ }
  try { await lic?.clearAuthSession?.(); } catch { /* ignore */ }
  try { window.location.reload(); } catch { /* ignore */ }
}
