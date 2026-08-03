import React from "react";
import { createRoot } from "react-dom/client";
import { ClerkProvider } from "@clerk/clerk-react";
import "./theme/global.css";
import App from "./App.jsx";
import AuthGate from "./auth/AuthGate.jsx";
import { isBetterAuth } from "./auth/provider.js";

const clerkKey = import.meta.env.VITE_CLERK_PUBLISHABLE_KEY;

// Dark-theme appearance tuned to the Pure Graphite palette.
const clerkAppearance = {
  variables: {
    colorPrimary: "#e6b84a",
    colorBackground: "#181818",
    colorText: "#f2f2f2",
    colorInputBackground: "#202020",
    colorInputText: "#f2f2f2",
    borderRadius: "10px",
  },
};

function Root() {
  // Better Auth needs no React provider — its client is a singleton. AuthGate itself renders
  // the Better-Auth email-OTP gate when VITE_AUTH_PROVIDER=better-auth.
  if (isBetterAuth) {
    return (
      <AuthGate>
        <App />
      </AuthGate>
    );
  }
  if (!clerkKey) {
    // No auth configured — run the app ungated (dev fallback).
    return <App />;
  }
  return (
    <ClerkProvider publishableKey={clerkKey} appearance={clerkAppearance}
      afterSignOutUrl="/">
      <AuthGate>
        <App />
      </AuthGate>
    </ClerkProvider>
  );
}

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <Root />
  </React.StrictMode>
);
