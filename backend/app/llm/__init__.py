"""LLM layer — QUARANTINED to read-only post-run narration.

HARD CONSTRAINT: this layer may NEVER write develop settings, XMP values, or
influence the pipeline. It only READS a finished debug report and produces a
human-readable summary string. To make that provable:

  - This package imports NOTHING from delivery.xmp, wb.resolver, or any writer.
  - `narrate()` accepts a plain dict (the already-written report) and returns str.
  - `assert_readonly()` verifies at import/test time that no forbidden writer
    symbol is reachable from this module's namespace.

There is no network call here either (offline narration is a templated summary;
a local LLM may be slotted in behind `narrate()` without changing the contract).
"""
from __future__ import annotations

from typing import Dict

_FORBIDDEN_MODULES = {
    "app.delivery.xmp", "app.delivery.service", "app.wb.resolver",
    "app.ingest.service", "app.culling.service",
}


def narrate(report: Dict) -> str:
    """Return a read-only prose summary of a finished job's debug report."""
    counts = report.get("counts") or {}
    n = len(report.get("frames", []))
    clusters = report.get("lighting_clusters")
    tiers: Dict[str, int] = {}
    warm = cool = 0
    for f in report.get("frames", []):
        t = f.get("wb_tier")
        if t:
            tiers[t] = tiers.get(t, 0) + 1
        d = f.get("temp_delta_from_as_shot")
        if isinstance(d, (int, float)):
            if d > 0:
                warm += 1
            elif d < 0:
                cool += 1
    lines = [
        f"Job '{report.get('name')}' — {n} frames across {clusters} lighting clusters.",
        f"Culling: {counts.get('Selected', 0)} Selected, "
        f"{counts.get('Extra', 0)} Extra, {counts.get('Rejected', 0)} Rejected.",
        f"White balance tiers: " + ", ".join(f"{k}={v}" for k, v in sorted(tiers.items())) + ".",
        f"WB corrections warmed {warm} frames and cooled {cool} frames "
        f"relative to as-shot.",
    ]
    return "\n".join(lines)


def assert_readonly() -> bool:
    """Prove this module cannot reach a pipeline writer. Raises on violation."""
    import sys
    mod = sys.modules[__name__]
    for attr in vars(mod).values():
        modname = getattr(attr, "__module__", "") or getattr(attr, "__name__", "")
        if isinstance(modname, str) and modname in _FORBIDDEN_MODULES:
            raise AssertionError(f"LLM layer reached forbidden writer: {modname}")
    return True
