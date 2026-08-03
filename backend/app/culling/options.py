"""Culling settings the photographer chooses before a run.

Each detector has a STRICTNESS PERCENT (0–100). 0 = most lenient (barely acts),
100 = most strict (acts hardest). Thresholds are interpolated linearly between the
two endpoints, so every step of the slider changes real behaviour — nothing here is
cosmetic.

Safety rule that survives every setting: only HARD defects (blur, shut eyes,
destroyed exposure) can Reject. Duplicates and aesthetics only demote to Extra, so
turning a slider up can never lose a keeper — at worst a photo lands in Extra.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# Legacy words still accepted from older clients / saved settings.
_WORDS = {"lenient": 0, "moderate": 50, "strict": 100}


def _pct(v, default: int = 50) -> int:
    """Coerce a slider value to 0–100 (accepts the old lenient/moderate/strict)."""
    if v is None:
        return default
    if isinstance(v, str):
        w = v.strip().lower()
        if w in _WORDS:
            return _WORDS[w]
        try:
            v = float(w)
        except ValueError:
            return default
    try:
        return max(0, min(100, int(round(float(v)))))
    except (TypeError, ValueError):
        return default


def _lerp(lo: float, hi: float, pct: int) -> float:
    return lo + (hi - lo) * (pct / 100.0)


@dataclass
class CullOptions:
    # What KIND of shoot this is — declared by the photographer before the run, never
    # guessed. It re-points the gate that would otherwise reject whole genres: the
    # wedding-tuned `frac_black < 0.45` hard-rejects a 97.9%-black night sky as
    # "Exposure destroyed". See genre.py.
    genre: str = "wedding"

    detect_duplicates: bool = True
    duplicates: int = 50          # 0 = only near-identical group … 100 = group loosely

    detect_blur: bool = True
    blur: int = 50                # 0 = only destroyed frames … 100 = anything soft

    detect_closed_eyes: bool = True
    closed_eyes: int = 50         # 0 = only fully shut, big faces … 100 = half-blinks

    detect_exposure: bool = True

    faces: int = 50               # 0 = only big clear faces … 100 = find small/profile
    keepers_per_group: int = 2    # best N of a burst -> Selected
    extras_per_group: int = 1     # next N -> Extra; the rest of the burst is Rejected
    # STRICT MODE: enforce the per-cluster Keep/Extra counts as HARD limits with no
    # exceptions. Every duplicate/burst cluster keeps EXACTLY the best `keepers_per_group`
    # as Selected and the next `extras_per_group` as Extra; everything else is Rejected —
    # a high score can never let a surplus frame escape rejection, and the exact-count
    # delivery top-up (which promoted rejected duplicates back to Selected) is disabled.
    strict: bool = False
    # THOROUGH mode: run the heavy per-frame segmentation signals (MODNet subject matte ->
    # background separation; face-region skin exposure). OFF by default because it adds a
    # model pass per photo and materially slows culling — opt-in for the photographer who
    # wants the extra ranking signal and will accept the time.
    thorough: bool = False

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "CullOptions":
        d = d or {}
        return cls(
            genre=str(d.get("genre") or "wedding"),
            detect_duplicates=bool(d.get("detect_duplicates", True)),
            duplicates=_pct(d.get("duplicates")),
            detect_blur=bool(d.get("detect_blur", True)),
            blur=_pct(d.get("blur")),
            detect_closed_eyes=bool(d.get("detect_closed_eyes", True)),
            closed_eyes=_pct(d.get("closed_eyes")),
            detect_exposure=bool(d.get("detect_exposure", True)),
            faces=_pct(d.get("faces")),
            keepers_per_group=max(1, min(5, int(d.get("keepers_per_group", 2)))),
            extras_per_group=max(0, min(3, int(d.get("extras_per_group", 1)))),
            strict=bool(d.get("strict", False)),
            thorough=bool(d.get("thorough", False)),
        )

    @property
    def profile(self):
        """The declared genre's profile (gate limits, whether faces/eyes/darkness are
        expected). Always resolves — an unknown genre falls back to wedding."""
        from .genre import get
        return get(self.genre)

    # --- resolved thresholds (linear between the lenient and strict endpoints) ---
    # blur: must be below BOTH a relative and an absolute bar to count as out of focus
    @property
    def blur_rel(self) -> float:
        return _lerp(0.20, 0.45, self.blur)

    @property
    def blur_abs(self) -> float:
        return _lerp(450.0, 1100.0, self.blur)

    # Contrast-normalised floor: a frame is only called out of focus if its high-frequency
    # detail is low RELATIVE TO ITS OWN CONTRAST. This is what stops the blur gate binning
    # in-focus low-texture frames (mist, white ponchos, backlit skin) — they have little
    # texture but their sharpness-to-contrast ratio stays high. Measured on a real shoot,
    # adding this term cut false out-of-focus rejects by ~70% while still flagging genuine
    # blur (whose ratio collapses). Higher slider = higher floor = catches more.
    @property
    def blur_norm(self) -> float:
        return _lerp(0.05, 0.12, self.blur)

    # eyes: openness below which we call a blink; and how big a face must be to judge.
    # Top capped at 0.22 (was 0.32). A person LOOKING DOWN — at a watch, a phone, a drink, a
    # child — has lowered eyelids that the eye model reads as ~0.22–0.30 "closed", identical to
    # a half-blink; the old 0.32 ceiling binned those downcast CANDIDS as "Eyes closed"
    # (measured false rejects: 7F6A0216 at a watch, the champagne pour). A genuine blink reads
    # far lower (~0.00–0.15), so the 0.22 ceiling still rejects real closures while sparing the
    # 0.22–0.32 band where downcast-open and half-blink overlap — those are demoted by RANKING
    # (the open frame of a burst wins) instead of being hard-rejected. Never bin a keeper.
    @property
    def eye_shut_t(self) -> float:
        return _lerp(0.10, 0.22, self.closed_eyes)

    @property
    def min_eye_face_px(self) -> float:
        return _lerp(90.0, 45.0, self.closed_eyes)      # stricter = judge smaller faces

    # faces: YuNet confidence — stricter = lower bar = finds more faces
    @property
    def yunet_score(self) -> float:
        return _lerp(0.80, 0.45, self.faces)

    # duplicates: stricter = looser match = more frames collapse into a group
    @property
    def dupe_phash(self) -> int:
        return int(round(_lerp(10, 20, self.duplicates)))

    @property
    def dupe_cosine(self) -> float:
        return _lerp(0.93, 0.78, self.duplicates)

    @property
    def dupe_gap_s(self) -> float:
        return _lerp(5.0, 14.0, self.duplicates)
