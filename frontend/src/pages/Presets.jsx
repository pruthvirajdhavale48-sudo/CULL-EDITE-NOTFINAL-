import React, { useEffect, useState, useCallback } from "react";
import k from "../theme/kit.module.css";
import s from "./Presets.module.css";
import { api, dialogs } from "../api.js";
import { IconArrowLeft, IconStar, IconStore, IconUser, IconPlus, IconTrash } from "../icons.jsx";

const TABS = [
  { key: "free", label: "Free Presets", icon: <IconStar width={15} height={15} /> },
  { key: "store", label: "Preset Store", icon: <IconStore width={15} height={15} /> },
  { key: "mine", label: "My Presets", icon: <IconUser width={15} height={15} /> },
];

export default function Presets({ go }) {
  const [tab, setTab] = useState("mine");
  const [presets, setPresets] = useState([]);
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(() => {
    api.listPresets().then((p) => setPresets(p.filter((x) => x.kind === "user"))).catch(() => setPresets([]));
  }, []);
  useEffect(() => { refresh(); }, [refresh]);

  async function importXmp() {
    const path = await dialogs.selectFile([{ name: "XMP Preset", extensions: ["xmp"] }]);
    if (!path) return;
    setBusy(true);
    try { await api.importPreset(path); refresh(); }
    catch (e) { alert(e.message); }
    finally { setBusy(false); }
  }

  async function remove(id) { await api.deletePreset(id); refresh(); }
  async function use(id) { await api.activatePreset(id); refresh(); }

  return (
    <div className={s.wrap}>
      <div className={`${k.pageHead} ${s.bar}`}>
        <div className={k.pageHeadMain}>
          <button className={`${k.crumbLink} ${s.backLink}`} onClick={() => go && go("Home")}>
            <IconArrowLeft width={15} height={15} /> Home
          </button>
          <div className={k.kicker}>Your Look</div>
          <h2 className={k.h2}>Presets</h2>
          <div className={k.rule} />
          <p className={k.lead}>Import and manage develop presets. Apply them from the Edit tab.</p>
        </div>
        <div className={k.pageHeadActions}>
          <button className={`${k.btn} ${k.btnGold}`} onClick={importXmp} disabled={busy}>
            <IconPlus width={16} height={16} /> Import .xmp
          </button>
        </div>
      </div>

      <div className={s.body}>
        <div className={s.tabsRow}>
          <div className={k.segmented}>
            {TABS.map((t) => (
              <button key={t.key} className={`${k.segItem} ${tab === t.key ? k.segOn : ""}`}
                onClick={() => setTab(t.key)}>{t.icon}{t.label}</button>
            ))}
          </div>
        </div>

        {tab === "mine" && (
          presets.length ? (
            <div className={s.grid}>
              {presets.map((p) => (
                <div key={p.id} className={`${k.card} ${k.cardHover} ${s.pcard}`}
                  style={p.active ? { borderColor: "var(--gold-dim)" } : undefined}>
                  <div className={s.pcardTop}>
                    <div>
                      <div className={s.pname}>{p.name}</div>
                      <div className={s.pmeta}>by User · {p.adjustments} adjustments</div>
                    </div>
                    <span className={k.badge}>User Preset</span>
                  </div>
                  <div className={s.pnote}>{p.note}</div>
                  <div className={s.prow}>
                    <button className={`${k.btn} ${k.btnGoldOutline} ${s.useBtn}`} onClick={() => use(p.id)}>
                      {p.active ? "In Use" : "Use for Editing"}
                    </button>
                    <button className={s.del} onClick={() => remove(p.id)}><IconTrash width={16} height={16} /></button>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className={s.emptyList}>
              <div className={s.big}>No presets yet</div>
              Import a Lightroom develop preset (.xmp) to build your library.
            </div>
          )
        )}

        {tab === "free" && (
          <div className={s.emptyList}>
            <div className={s.big}>Free Presets</div>
            Curated starter looks ship here. Fully offline — nothing is downloaded at runtime.
          </div>
        )}
        {tab === "store" && (
          <div className={s.emptyList}>
            <div className={s.big}>Preset Store</div>
            Browse and install preset packs. (Offline build — store is disabled.)
          </div>
        )}
      </div>
    </div>
  );
}
