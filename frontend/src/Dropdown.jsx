import React, { useEffect, useRef, useState } from "react";
import s from "./Dropdown.module.css";
import { IconChevron } from "./icons.jsx";

/**
 * A styled select. The native <select> renders macOS's own control — its chrome, its
 * focus ring, its popup — which is why it looked pasted into the app rather than part
 * of it, and why it can't carry a per-option description.
 *
 * `value === null` shows `placeholder`, which is how the caller can require a
 * deliberate choice rather than letting a default slide through.
 *
 * Keyboard is real, not decorative: this replaces a native control that had arrows,
 * Home/End, Enter and Escape for free, and losing them would be a regression.
 */
export default function Dropdown({ value, options, onChange, placeholder = "Select…",
                                   hint, id, invalid = false }) {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);   // keyboard cursor
  const wrap = useRef(null);
  const listRef = useRef(null);

  const idx = options.findIndex((o) => o.key === value);
  const current = idx >= 0 ? options[idx] : null;

  useEffect(() => {
    if (!open) return;
    const onDoc = (e) => { if (wrap.current && !wrap.current.contains(e.target)) setOpen(false); };
    document.addEventListener("mousedown", onDoc);
    return () => document.removeEventListener("mousedown", onDoc);
  }, [open]);

  // Open with the current item under the cursor, and scrolled to — with 19 options the
  // selected one is often out of view.
  useEffect(() => {
    if (!open) return;
    setActive(idx >= 0 ? idx : 0);
    const t = setTimeout(() => {
      listRef.current?.querySelector(`[data-i="${idx >= 0 ? idx : 0}"]`)
        ?.scrollIntoView({ block: "nearest" });
    }, 0);
    return () => clearTimeout(t);
  }, [open, idx]);

  const commit = (i) => { onChange(options[i].key); setOpen(false); };

  function onKey(e) {
    if (!open) {
      if (["Enter", " ", "ArrowDown", "ArrowUp"].includes(e.key)) { e.preventDefault(); setOpen(true); }
      return;
    }
    if (e.key === "Escape") { e.preventDefault(); setOpen(false); return; }
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); if (active >= 0) commit(active); return; }
    if (e.key === "ArrowDown" || e.key === "ArrowUp" || e.key === "Home" || e.key === "End") {
      e.preventDefault();
      const next = e.key === "Home" ? 0
        : e.key === "End" ? options.length - 1
        : Math.min(options.length - 1, Math.max(0, active + (e.key === "ArrowDown" ? 1 : -1)));
      setActive(next);
      listRef.current?.querySelector(`[data-i="${next}"]`)?.scrollIntoView({ block: "nearest" });
    }
  }

  return (
    <div className={s.wrap} ref={wrap}>
      <button type="button" id={id}
        className={`${s.trigger} ${open ? s.open : ""} ${invalid ? s.invalid : ""} ${!current ? s.placeholder : ""}`}
        onClick={() => setOpen((v) => !v)} onKeyDown={onKey}
        aria-haspopup="listbox" aria-expanded={open}>
        <span className={s.value}>{current ? current.label : placeholder}</span>
        <span className={`${s.chev} ${open ? s.chevOpen : ""}`}><IconChevron width={15} height={15} /></span>
      </button>

      {open && (
        <div className={s.menu} role="listbox" ref={listRef} tabIndex={-1}>
          {options.map((o, i) => (
            <button type="button" key={o.key} data-i={i} role="option"
              aria-selected={o.key === value}
              className={`${s.opt} ${o.key === value ? s.optOn : ""} ${i === active ? s.optActive : ""}`}
              onMouseEnter={() => setActive(i)}
              onClick={() => commit(i)}>
              <span className={s.optLabel}>{o.label}</span>
              {/* The description belongs IN the menu — it's what makes the choice a
                  decision instead of a word you don't have context for. */}
              {hint?.[o.key] && <span className={s.optHint}>{hint[o.key]}</span>}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
