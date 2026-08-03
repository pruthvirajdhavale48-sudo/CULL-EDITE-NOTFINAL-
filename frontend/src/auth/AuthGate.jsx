import React from "react";
import { SignedIn, SignedOut, SignIn, useUser } from "@clerk/clerk-react";
import LicenseGate from "./LicenseGate.jsx";
import BetterAuthGate from "./BetterAuthGate.jsx";
import { isBetterAuth } from "./provider.js";
import { useAuthEmail } from "./session.js";
import s from "./auth.module.css";

// Hide "Continue with Google" INSIDE THE APP. Google refuses OAuth from embedded
// browsers and returns "Couldn't sign you in — this browser or app may not be secure"
// (`disallowed_useragent`). MEASURED: overriding the Electron user-agent string did not
// satisfy it, and neither did also rewriting the Sec-CH-UA client hints — Google is
// deliberately winning that arms race, and it is their stated policy to.
//
// So the button is a dead end here: every click ends on Google's error page. Email code
// is a first factor on this instance and runs entirely over XHR inside the app, so it
// works where Google cannot. Showing only routes that CAN succeed beats showing one that
// looks official and always fails.
//
// This hides it in the Electron shell only; a browser build keeps Google, where it works.
// Detected via the preload bridge, NOT the user-agent: the main window shares the auth
// session whose UA is deliberately rewritten to plain Chrome, so sniffing `navigator`
// here would report "not Electron" inside Electron and put the dead-end button back.
const IS_ELECTRON = typeof window !== "undefined" && !!window.cullApi;
const signInAppearance = IS_ELECTRON
  ? { elements: { socialButtons: { display: "none" }, dividerRow: { display: "none" } } }
  : undefined;

// Gate the whole app: must be signed in AND hold a valid license.
// With VITE_AUTH_PROVIDER=better-auth this delegates to the Better Auth email-OTP gate; the
// Clerk implementation below stays intact and is used by default until the switch is verified.
export default function AuthGate({ children }) {
  if (isBetterAuth) return <BetterAuthGate>{children}</BetterAuthGate>;
  return (
    <>
      <SignedOut>
        <div className={s.authWrap}>
          <div className={s.authCard}>
            <div className={s.brandRow}>
              <span className={s.dot} />
              <span className={s.brandName}>CullAndEdit</span>
            </div>
            <p className={s.tagline}>PHOTO · CULL · EDIT</p>
            <SignIn routing="virtual" appearance={signInAppearance} />
          </div>
        </div>
      </SignedOut>
      <SignedIn>
        <LicenseGate>{children}</LicenseGate>
      </SignedIn>
    </>
  );
}

// Convenience hook used across admin/account features. Provider-agnostic: resolves the
// signed-in user's email from whichever provider is active.
export function usePrimaryEmail() {
  return useAuthEmail();
}
