import React, { useEffect, useState, useCallback } from "react";
import s from "./App.module.css";
import { api } from "./api.js";
import { LogoCE } from "./icons.jsx";
import Home from "./pages/Home.jsx";
import Culling from "./pages/Culling.jsx";
import Edit from "./pages/Edit.jsx";
import Retouch from "./pages/Retouch.jsx";
import Presets from "./pages/Presets.jsx";
import History from "./pages/History.jsx";
import { TasksProvider } from "./TaskManager.jsx";
import HeaderControls from "./header/HeaderControls.jsx";
import LicenseAdmin from "./admin/LicenseAdmin.jsx";
import PushUpdate from "./admin/PushUpdate.jsx";
import UpdateBanner from "./header/UpdateBanner.jsx";
import TaskBar from "./TaskBar.jsx";
import { checkAndInstallModel } from "./lib/modelClient.js";

const TABS = ["Home", "Culling", "Edit", "Retouch", "Presets", "History"];
const hasClerk = !!import.meta.env.VITE_CLERK_PUBLISHABLE_KEY;

export default function App() {
  const [tab, setTab] = useState("Home");
  const [health, setHealth] = useState(null);
  const [admin, setAdmin] = useState(null); // { view, email, tab } | null
  const [lastAdminEmail, setLastAdminEmail] = useState(null);

  const poll = useCallback(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
  }, []);
  useEffect(() => {
    poll();
    const iv = setInterval(poll, 3000);
    return () => clearInterval(iv);
  }, [poll]);

  // On launch, pull the latest published AI model (if newer) so AI edits improve
  // automatically after an admin trains + publishes — no app update needed.
  useEffect(() => {
    const t = setTimeout(() => { checkAndInstallModel().catch(() => {}); }, 4000);
    return () => clearTimeout(t);
  }, []);

  const online = !!health;
  const nav = (t) => setTab(t);

  return (
    <TasksProvider>
      {/* data-section re-points --accent to this section's wavelength; every accent in
          the app (all 138 --gold uses) follows it. See theme/global.css.
          Admin overrides the tab: it's a privileged area with its own hue, not whichever
          section you happened to be on when you opened it. */}
      <div className={s.app} data-section={admin ? "Admin" : tab}>
      {hasClerk && <UpdateBanner />}
      <header className={s.header}>
        <div className={s.brand}>
          <LogoCE />
          <span className={s.brandName}>CullAndEdit</span>
        </div>

        <nav className={s.nav}>
          {TABS.map((t) => (
            <button key={t} data-tab={t}
              className={`${s.navItem} ${tab === t ? s.navOn : ""}`}
              onClick={() => setTab(t)}>{t}</button>
          ))}
        </nav>

        <HeaderControls hasClerk={hasClerk}
          onOpenAdmin={(email, view) => { setLastAdminEmail(email); setAdmin({ email, view }); }} />
      </header>

      <div className={s.content}>
        {admin?.view === "licenses"
          ? <LicenseAdmin adminEmail={admin.email} onBack={() => setAdmin(null)} />
          : admin?.view === "update"
          ? <PushUpdate adminEmail={admin.email} initialTab={admin.tab} onBack={() => setAdmin(null)} />
          : <>
              {tab === "Home" && <Home go={nav} />}
              {tab === "Culling" && <Culling />}
              {tab === "Edit" && <Edit go={nav} />}
              {tab === "Retouch" && <Retouch />}
              {tab === "Presets" && <Presets go={nav} />}
              {tab === "History" && <History />}
            </>}
      </div>

      {/* Global task widget — persists across tabs so background jobs keep
          running and stay visible, minimizable. */}
      <TaskBar onOpen={lastAdminEmail
        ? () => setAdmin({ email: lastAdminEmail, view: "update", tab: "train" })
        : null} />
    </div>
    </TasksProvider>
  );
}

