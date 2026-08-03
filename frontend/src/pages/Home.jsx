import React, { useEffect, useState } from "react";
import k from "../theme/kit.module.css";
import s from "./Home.module.css";
import { api } from "../api.js";

const fmt = (n) => (n ?? 0).toLocaleString("en-US");

export default function Home() {
  const [sum, setSum] = useState(null);
  useEffect(() => { api.summary().then(setSum).catch(() => setSum(null)); }, []);

  // One additive primary each: the three together make the white light the rest of the
  // theme splits, which is why they sit on a single band rather than in three cards.
  // The COLOUR carries that on its own — the channel letters that used to sit beside each
  // number were the design captioning itself, and "R" tells a photographer nothing about
  // how many photos they culled.
  const stats = [
    { cls: s.statR, label: "Photos Culled", value: fmt(sum?.photos_culled) },
    { cls: s.statG, label: "Photos Edited", value: fmt(sum?.photos_edited) },
    { cls: s.statB, label: "Time Saved", value: sum?.time_saved_label ?? "0h 00m" },
  ];

  return (
    <div className={s.wrap}>
      <div className={s.leak} aria-hidden="true" />

      <div className={s.inner}>
        <div className={s.hero}>
          <div>
            <div className={k.kicker}>Professional Photo Workflow</div>
            <h1 className={s.title}>
              <span className={s.titleText}>Every frame<br />deserves<br />a discerning eye.</span>
            </h1>
            <div className={k.rule} />
            <p className={s.lead}>
              <span className={s.flow}>
                Import<span className={s.flowSep}>→</span>
                cull<span className={s.flowSep}>→</span>
                edit<span className={s.flowSep}>→</span>
                deliver
              </span>
              {" "}— focused culling, Lightroom-native editing, and preset-driven
              consistency for wedding and event photographers.
            </p>
          </div>

          <div className={s.quotes}>
            <div className={`${k.card} ${s.quote}`}>
              <div className={s.quoteText}>“The best wedding photographs are not taken — they are recognized in the decisive moment.”</div>
              <div className={s.quoteBy}>— CullAndEdit workflow philosophy</div>
            </div>
            <div className={`${k.card} ${s.quote}`}>
              <div className={s.quoteText}>“Cull with conviction. Edit with restraint. Deliver with consistency.”</div>
              <div className={s.quoteBy}>— Studio practice note</div>
            </div>
          </div>
        </div>
      </div>

      {/* Full-bleed: a direct child of .wrap so it spans the window. */}
      <div className={s.band}>
        <div className={s.bandInner}>
          {stats.map((st) => (
            <div key={st.label} className={`${s.stat} ${st.cls}`}>
              <div className={s.statValue}>{st.value}</div>
              <div className={s.statLabel}>{st.label}</div>
            </div>
          ))}
        </div>
      </div>

      <div className={s.inner}>
        <div className={s.footer}><span className={s.flag}>🇮🇳</span> MADE IN INDIA</div>
      </div>
    </div>
  );
}
