// Which auth provider is active — build-time constant, so the choice never changes across
// renders (safe to select hooks on it). Flip to "better-auth" only AFTER the `auth` Edge
// Function + migration are deployed and smoke-tested; Clerk stays the default until then.
export const AUTH_PROVIDER = (import.meta.env.VITE_AUTH_PROVIDER || "clerk").trim();
export const isBetterAuth = AUTH_PROVIDER === "better-auth";
export const isClerk = !isBetterAuth;
