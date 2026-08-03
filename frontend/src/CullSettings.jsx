import React, { useState } from "react";
import s from "./CullSettings.module.css";
import Dropdown from "./Dropdown.jsx";

// What KIND of shoot this is. Asked, never guessed — the photographer knows for
// certain, and a zero-shot classifier measured 63% of a real library into one class.
// This re-points the gate that would otherwise reject whole genres outright: the
// wedding default rejects a 98%-black night sky as "Exposure destroyed".
// Order/keys mirror backend/app/culling/genre.py.
export const GENRES = [
  { key: "wedding", label: "Wedding" },
  { key: "event", label: "Event" },
  { key: "portrait", label: "Portrait" },
  { key: "fashion", label: "Fashion" },
  { key: "documentary", label: "Documentary" },
  { key: "street", label: "Street" },
  { key: "sports", label: "Sports" },
  { key: "concert", label: "Concert" },
  { key: "wildlife", label: "Wildlife" },
  { key: "landscape", label: "Landscape" },
  { key: "travel", label: "Travel" },
  { key: "drone", label: "Drone" },
  { key: "architecture", label: "Architecture" },
  { key: "real_estate", label: "Real Estate" },
  { key: "night", label: "Night" },
  { key: "astro", label: "Astrophotography" },
  { key: "macro", label: "Macro" },
  { key: "food", label: "Food" },
  { key: "product", label: "Product" },
];

// One line per genre, saying what the AI will DO differently — so the choice is a
// decision, not a label.
export const GENRE_HINT = {
  wedding: "Faces, eyes and expressions decide. Details and decor judged on their own.",
  event: "Faces, eyes and expressions decide. Details and decor judged on their own.",
  portrait: "Faces, eyes and expressions decide everything.",
  fashion: "Faces and styling decide; expression matters less than the look.",
  documentary: "Moments over technical polish. Motion blur is allowed.",
  street: "Candid moments. Motion blur allowed; eyes not judged.",
  sports: "Peak action over sharpness. Panning blur allowed; eyes not judged.",
  concert: "Dark venue + stage light + movement. Darkness and blur are the craft.",
  wildlife: "No human faces expected. Never rejected for blinks or missing faces.",
  landscape: "No faces expected. Sharpness, composition and tone decide.",
  travel: "Mixed scenes. No faces expected.",
  drone: "Aerial and wide. No faces expected.",
  architecture: "No faces expected. Sharpness and composition decide.",
  real_estate: "Blown windows are normal — not counted as a bad exposure.",
  night: "Dark is the point. Never rejected for a dark frame; blur allowed.",
  astro: "Almost-black frames are correct. Never rejected for darkness.",
  macro: "Shallow depth of field is the point — background blur is never a fault.",
  food: "No faces expected. The dish is the subject.",
  product: "No faces expected. Clean, bright backgrounds are normal.",
};

export const DEFAULT_CULL = {
  genre: "wedding",
  detect_duplicates: true, duplicates: 50,
  detect_blur: true, blur: 50,
  detect_closed_eyes: true, closed_eyes: 50,
  detect_exposure: true,
  faces: 50,
  keepers_per_group: 2,   // best N of a burst -> Selected
  extras_per_group: 1,    // next N -> Extra; the rest of the burst is Rejected
  strict: false,          // hard per-burst limits, no exceptions (ranking-based strict cull)
  thorough: false,        // opt-in: adds the subject-matte "background separation" signal
};

const KEY = "cullandedit.cullSettings";
// Older saved settings used words — carry them over so nothing resets to default.
const WORDS = { lenient: 0, moderate: 50, strict: 100 };
const toPct = (v) => (typeof v === "string" ? (WORDS[v] ?? 50) : Math.max(0, Math.min(100, v | 0)));

export function loadCullSettings() {
  try {
    const v = { ...DEFAULT_CULL, ...JSON.parse(localStorage.getItem(KEY) || "{}") };
    for (const key of ["duplicates", "blur", "closed_eyes", "faces"]) v[key] = toPct(v[key]);
    return v;
  } catch { return { ...DEFAULT_CULL }; }
}
export function saveCullSettings(v) {
  try { localStorage.setItem(KEY, JSON.stringify(v)); } catch { /* ignore */ }
}

/** Strictness as a percentage: 0 = barely acts, 100 = acts hardest. */
function Level({ value, onChange, hint }) {
  const pct = toPct(value);
  return (
    <div className={s.level}>
      <div className={s.levelTop}>
        <span className={s.levelHint}>{hint ? hint(pct) : ""}</span>
        <span className={s.pct}>{pct}%</span>
      </div>
      <input className={s.range} type="range" min="0" max="100" step="5" value={pct}
        onChange={(e) => onChange(+e.target.value)}
        style={{ "--fill": `${pct}%` }} />
    </div>
  );
}

function Row({ title, hint, on, onToggle, children }) {
  return (
    <div className={`${s.row} ${on ? "" : s.rowOff}`}>
      <div className={s.rowHead}>
        <div>
          <div className={s.rowTitle}>{title}</div>
          <div className={s.rowHint}>{hint}</div>
        </div>
        <button className={`${s.sw} ${on ? s.swOn : ""}`} onClick={() => onToggle(!on)}
          aria-pressed={on}><span className={s.knob} /></button>
      </div>
      {on && children}
    </div>
  );
}

/**
 * Detection settings the photographer picks BEFORE culling. Every knob maps to a
 * real threshold in the engine. Duplicates and aesthetics only ever demote to
 * Extra — only blur / shut eyes / destroyed exposure can Reject — so turning
 * anything up can never lose a keeper.
 */
export default function CullSettings({ value, photoCount, deliveryCap, onApply, onClose }) {
  const [v, setV] = useState(() => ({ ...DEFAULT_CULL, ...(value || {}) }));
  const set = (patch) => setV((p) => ({ ...p, ...patch }));
  // The exact-number cap is deliberately NOT part of the persisted settings: it belongs
  // to one delivery, not to the photographer's taste. Persisting it is how a 2,500 cap
  // set on an older shoot silently demoted 1,204 good photos on a 5,715-frame one.
  const [cap, setCap] = useState(deliveryCap ?? null);

  const apply = () => { saveCullSettings(v); onApply(v, cap); onClose(); };

  return (
    <div className={s.overlay} onClick={onClose}>
      <div className={s.panel} onClick={(e) => e.stopPropagation()}>
        <div className={s.head}>
          <div>
            <div className={s.title}>Culling Settings</div>
            <div className={s.sub}>
              {photoCount
                ? <><b className={s.ready}>{photoCount.toLocaleString()} photos ready</b> — choose how strict the AI should be</>
                : "What the AI should look for before it culls"}
            </div>
          </div>
          <button className={s.x} onClick={onClose}>✕</button>
        </div>

        {/* The FIRST question, above the strictness rules, because it changes what the
            rules mean. Every other setting is a degree; this one is a kind. */}
        <div className={s.genreRow}>
          <div className={s.genreLabel}>
            <span className={s.genreTitle}>What kind of shoot is this?</span>
            <span className={s.genreHint}>{GENRE_HINT[v.genre] || ""}</span>
          </div>
          <div className={s.genreSelect}>
            <Dropdown value={v.genre} options={GENRES} hint={GENRE_HINT}
              placeholder="Choose shoot type…"
              onChange={(g) => set({ genre: g })} />
          </div>
        </div>

        {/* The cap OVERRIDES every rule below it, so it is stated here rather than
            hidden on the job. Off by default: "give me the keepers" is the normal ask. */}
        <div className={s.capRow}>
          <label className={s.capToggle}>
            <input type="checkbox" checked={cap != null}
              onChange={(e) => setCap(e.target.checked
                ? Math.min(500, photoCount || 500) : null)} />
            <span className={s.capTitle}>Cull to an exact number</span>
          </label>
          {cap != null ? (
            <div className={s.capRight}>
              <input className={s.capInput} type="number" min={1} max={photoCount || undefined}
                value={cap}
                onChange={(e) => {
                  const n = parseInt(e.target.value, 10);
                  setCap(Number.isFinite(n) ? Math.max(1, n) : 1);
                }} />
              <span className={s.capHint}>
                Exactly <b>{cap.toLocaleString()}</b> photos end up <b className={s.sel}>Selected</b>
                {v.strict
                  ? <> — <b>Extra</b> holds only the per-Selected backups, and everything past the
                      count is <b className={s.rej}>rejected</b>.</>
                  : <> — any further keepers become <b>Extra</b>, never rejected.</>}
              </span>
            </div>
          ) : (
            <span className={s.capHint}>
              The AI keeps every photo worth keeping — no fixed count.
            </span>
          )}
        </div>

        {/* Two columns so every rule is visible at once — no scrolling. */}
        <div className={s.body}>
          <div className={s.col}>
            <Row title="Detect Duplicates"
              hint="Group bursts, keep only the best of each"
              on={v.detect_duplicates} onToggle={(x) => set({ detect_duplicates: x })}>
              <Level value={v.duplicates} onChange={(x) => set({ duplicates: x })}
                hint={(p) => p < 25 ? "Only near-identical frames group"
                  : p < 70 ? "Typical bursts group"
                  : "Loosely-similar shots too — culls hardest"} />
              {/* From each burst of near-identical clicks: how many go to Selected, and how
                  many to Extra. These counts are now honored EXACTLY — Keep 3 keeps 3. */}
              <div className={s.burstLabel}>From each burst of similar shots:</div>
              <div className={s.keepers}>
                <span className={s.keepLabel}>Keep</span>
                {[1, 2, 3, 4, 5].map((n) => (
                  <button key={n} className={`${s.keepBtn} ${v.keepers_per_group === n ? s.keepOn : ""}`}
                    onClick={() => set({ keepers_per_group: n })}>{n}</button>
                ))}
                <span className={s.keepLabel} style={{ marginLeft: 10 }}>Extra</span>
                {[0, 1, 2, 3].map((n) => (
                  <button key={n} className={`${s.keepBtn} ${v.extras_per_group === n ? s.keepOn : ""}`}
                    onClick={() => set({ extras_per_group: n })}>{n}</button>
                ))}
              </div>
              <div className={s.burst}>
                The best <b>{v.keepers_per_group}</b> of each burst → <b className={s.sel}>Selected</b>
                {v.extras_per_group > 0 && <>, the next <b>{v.extras_per_group}</b> → <b>Extra</b></>}
                {" "}— the rest of the clicks are <b className={s.rej}>rejected</b>.
              </div>
              {/* Strict mode: enforce the Keep/Extra counts as HARD limits — exactly that many
                  survive each burst, no high-scoring surplus ever escapes rejection. */}
              <label className={s.capToggle} style={{ marginTop: 10 }}>
                <button type="button" className={`${s.sw} ${v.strict ? s.swOn : ""}`}
                  onClick={() => set({ strict: !v.strict })} aria-pressed={!!v.strict}>
                  <span className={s.knob} /></button>
                <span>
                  <b>Strict mode</b> — keep <i>exactly</i> {v.keepers_per_group} + {v.extras_per_group} per
                  burst, no exceptions. A great shot in a burst is still rejected if it's over
                  the count, and the exact-count top-up is disabled.
                </span>
              </label>
            </Row>

            <Row title="Detect Blurry Photos"
              hint="Reject genuinely out-of-focus frames"
              on={v.detect_blur} onToggle={(x) => set({ detect_blur: x })}>
              <Level value={v.blur} onChange={(x) => set({ blur: x })}
                hint={(p) => p < 25 ? "Only badly destroyed frames"
                  : p < 70 ? "Clearly soft frames rejected"
                  : "Anything softer than typical rejected"} />
            </Row>
          </div>

          <div className={s.col}>
            <Row title="Detect Closed Eyes"
              hint="Reject frames where the subject is blinking"
              on={v.detect_closed_eyes} onToggle={(x) => set({ detect_closed_eyes: x })}>
              <Level value={v.closed_eyes} onChange={(x) => set({ closed_eyes: x })}
                hint={(p) => p < 25 ? "Only fully-shut eyes, large faces"
                  : p < 70 ? "Clear blinks on the subject"
                  : "Half-blinks and smaller faces too"} />
            </Row>

            <Row title="Face Detection"
              hint="Drives eyes, expression and focus scoring"
              on={true} onToggle={() => {}}>
              <Level value={v.faces} onChange={(x) => set({ faces: x })}
                hint={(p) => p < 25 ? "Only large, clear faces"
                  : p < 70 ? "Balanced"
                  : "Small / profile / distant faces too"} />
            </Row>

            <Row title="Detect Bad Exposure"
              hint="Blown-out or crushed frames (misfires, lens caps)"
              on={v.detect_exposure} onToggle={(x) => set({ detect_exposure: x })} />

            <Row title="Thorough Mode"
              hint="Adds subject/background separation to portrait ranking (runs an extra AI pass per photo — slower)"
              on={v.thorough} onToggle={(x) => set({ thorough: x })} />
          </div>
        </div>

        <div className={s.foot}>
          <div className={s.safety}>
            <b>Only redundant clicks are cut</b> — a photo is never rejected for
            resembling a <i>different</i> shot, and one-off frames are never grouped.
          </div>
          <div className={s.footRight}>
            <button className={s.reset} onClick={() => setV({ ...DEFAULT_CULL })}>Reset</button>
            <button className={s.cancel} onClick={onClose}>Cancel</button>
            <button className={s.apply} onClick={apply}>Save &amp; Cull</button>
          </div>
        </div>
      </div>
    </div>
  );
}
