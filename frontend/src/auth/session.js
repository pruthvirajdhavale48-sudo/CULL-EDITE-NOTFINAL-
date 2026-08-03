// Provider-agnostic session hooks. The active provider is a build-time constant, so we SELECT
// the implementation once (never a conditional hook call at render time). Consumers
// (LicenseGate, AccountMenu, licenseClient) import from here and don't care which provider runs.
import { useAuth as useClerkAuth, useClerk, useUser as useClerkUser } from "@clerk/clerk-react";

import { authClient, getBearerToken, signOutBetterAuth } from "./betterAuthClient";
import { isBetterAuth } from "./provider";

const norm = (e) => (e || "").trim().toLowerCase();

// --- trusted email of the signed-in user ---
function useClerkEmail() {
  const { user } = useClerkUser();
  return norm(user?.primaryEmailAddress?.emailAddress);
}
function useBetterAuthEmail() {
  const { data } = authClient.useSession();
  return norm(data?.user?.email);
}
export const useAuthEmail = isBetterAuth ? useBetterAuthEmail : useClerkEmail;

// --- a function that returns a fresh session token for the license backend ---
function useClerkToken() {
  const { getToken } = useClerkAuth();
  return getToken;
}
function useBetterAuthToken() {
  return async () => getBearerToken();
}
export const useAuthToken = isBetterAuth ? useBetterAuthToken : useClerkToken;

// --- sign out ---
function useClerkSignOut() {
  const { signOut } = useClerk();
  return signOut;
}
function useBetterAuthSignOut() {
  return signOutBetterAuth;
}
export const useSignOut = isBetterAuth ? useBetterAuthSignOut : useClerkSignOut;
