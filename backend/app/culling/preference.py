"""Stage 5 — photographer preference learning + global/personal blend.

Learn what THIS photographer consistently keeps, from the decisions already recorded in
their Lightroom catalogs (pick/reject flags, star rating), and blend it with a global model
so a brand-new user gets sensible defaults immediately and the software adapts over time:

    score = (1 - w) * global + w * personal          # w default 0.30, configurable

Two honest constraints, both learned from the real catalogs (kishor test 1: 11,651 photos
at 5★, 7,672 unrated, ~500 picks, ZERO reject flags):

1. **Unrated is NOT a reject.** Absence of a rating means "not labelled", not "rejected" —
   treating it as a negative would teach the model to reject half the shoot. `keep_label`
   returns None for no-signal frames and the trainer SKIPS them.
2. **A delivered set is almost all positives.** The real negative signal is "this frame was
   NOT the one chosen from its burst" — a within-group comparison. `relative_labels()`
   provides that from a grouping, so the personal model can learn what LOSES a burst, not
   just what a good photo looks like. (The absolute-label path still works for catalogs that
   do use rejects/low ratings.)

The model is a small numpy logistic regression over the SAME FrameSignals the culler already
computes — no new inference at score time, and the feature schema is fixed + versioned so a
saved personal model can't be fed the wrong vector.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .scene import SceneCategory, classify_scene

# --------------------------------------------------------------------------- #
# Feature schema — fixed order, versioned. A personal model saved on v1 must never be fed a
# v2 vector, so the version rides with the weights.
# --------------------------------------------------------------------------- #
PREF_SCHEMA_VERSION = 1
_SCALAR_FEATURES = [
    "sharpness", "subject_sharpness", "eye_score", "expression", "composition",
    "tone", "face_prominence", "creative_score", "n_faces_norm",
    "blink", "focus_problem", "exposure_ok",
]
_SCENES = list(SceneCategory)             # one-hot; stable order


def feature_dim() -> int:
    return len(_SCALAR_FEATURES) + len(_SCENES)


def feature_vector(sig, scene: Optional[SceneCategory] = None) -> np.ndarray:
    """Fixed-length feature vector from a FrameSignals (+ optional scene; classified if None).
    Deterministic and cheap — no image access, just the already-computed signals."""
    scene = scene or classify_scene(sig)
    scal = [
        _f(sig, "sharpness"), _f(sig, "subject_sharpness"), _f(sig, "eye_score"),
        _f(sig, "expression"), _f(sig, "composition"), _f(sig, "tone"),
        _f(sig, "face_prominence"), _f(sig, "creative_score"),
        min(1.0, (sig.n_faces or len(getattr(sig, "faces", []))) / 10.0),
        1.0 if getattr(sig, "blink_flag", False) else 0.0,
        1.0 if getattr(sig, "focus_flag", False) else 0.0,
        1.0 if getattr(sig, "exposure_ok", True) else 0.0,
    ]
    onehot = [1.0 if s == scene else 0.0 for s in _SCENES]
    return np.asarray(scal + onehot, dtype=np.float32)


def _f(sig, name: str) -> float:
    v = getattr(sig, name, 0.0)
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


# --------------------------------------------------------------------------- #
# Labels from a catalog
# --------------------------------------------------------------------------- #
@dataclass
class KeepSignal:
    keep: Optional[float]     # 0..1 target, or None = no usable signal (SKIP in training)
    source: str               # "pick" | "reject" | "rating" | "none"


def keep_label(pick, rating, *, rating_full: float = 5.0) -> KeepSignal:
    """Map a Lightroom pick flag (+1 pick / -1 reject / 0 none) and star rating to a keep
    target. Explicit flags win; a rating is a soft target; nothing => None (never assume
    unrated means reject)."""
    p = None if pick is None else int(round(float(pick)))
    if p == -1:
        return KeepSignal(0.0, "reject")
    if p == 1:
        return KeepSignal(1.0, "pick")
    if rating is not None:
        r = float(rating)
        if r > 0:
            return KeepSignal(min(1.0, r / rating_full), "rating")
    return KeepSignal(None, "none")


def read_keep_labels(catalog_path: str) -> Dict[str, KeepSignal]:
    """{basename -> KeepSignal} from a catalog. Read-only/immutable open (never writes, and
    tolerates the catalog being open in Lightroom). basename is the key so it joins to the
    culler's per-photo signals the same way training/lrcat does."""
    p = Path(catalog_path)
    uri = f"file:{p.as_posix()}?immutable=1&mode=ro"
    out: Dict[str, KeepSignal] = {}
    con = sqlite3.connect(uri, uri=True)
    try:
        rows = con.execute(
            "SELECT lf.baseName, ai.pick, ai.rating "
            "FROM Adobe_images ai JOIN AgLibraryFile lf ON lf.id_local = ai.rootFile"
        ).fetchall()
    finally:
        con.close()
    for base, pick, rating in rows:
        if base:
            out[str(base)] = keep_label(pick, rating)
    return out


def relative_labels(group_of: Dict[int, int], keeps: Dict[int, Optional[float]]
                    ) -> Dict[int, float]:
    """Within-burst keep/reject: the frame(s) the photographer rated highest in a group are
    the KEEP (1.0); clearly-lower siblings are the REJECT (0.0). This is the real negative
    signal a delivered set lacks. Frames in a group with no rating spread yield nothing.

    `group_of`: frame_index -> duplicate_group_id (from grouping.py).
    `keeps`: frame_index -> rating-derived keep in [0,1] or None.
    Returns frame_index -> target in {0.0, 1.0} for the frames that carry a clear signal.
    """
    by_group: Dict[int, List[int]] = {}
    for idx, gid in group_of.items():
        by_group.setdefault(gid, []).append(idx)

    out: Dict[int, float] = {}
    for members in by_group.values():
        vals = [(i, keeps.get(i)) for i in members]
        rated = [(i, v) for i, v in vals if v is not None]
        if len(rated) < 2:
            continue                      # need a spread to call a winner vs a loser
        hi = max(v for _, v in rated)
        lo = min(v for _, v in rated)
        if hi - lo < 0.2:                 # everyone scored the same -> no decision to learn
            continue
        for i, v in rated:
            out[i] = 1.0 if v >= hi - 1e-6 else (0.0 if v <= lo + 1e-6 else v)
    return out


# --------------------------------------------------------------------------- #
# The model — a small L2 logistic regression (soft targets ok via cross-entropy).
# --------------------------------------------------------------------------- #
@dataclass
class PreferenceModel:
    w: np.ndarray                          # (features,)
    b: float
    mu: np.ndarray                         # standardisation
    sd: np.ndarray
    schema_version: int = PREF_SCHEMA_VERSION
    n_samples: int = 0

    @staticmethod
    def fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0,
            iters: int = 400, lr: float = 0.5) -> "PreferenceModel":
        X = np.asarray(X, dtype=np.float64)
        y = np.clip(np.asarray(y, dtype=np.float64), 0.0, 1.0)
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd < 1e-6] = 1.0
        Xs = (X - mu) / sd
        n, d = Xs.shape
        w = np.zeros(d)
        b = 0.0
        for _ in range(iters):
            z = Xs @ w + b
            p = 1.0 / (1.0 + np.exp(-z))
            g = p - y
            gw = Xs.T @ g / n + l2 * w / n
            gb = float(g.mean())
            w -= lr * gw
            b -= lr * gb
        return PreferenceModel(w=w, b=b, mu=mu, sd=sd, n_samples=int(n))

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        Xs = (X - self.mu) / self.sd
        z = Xs @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-z))

    def predict_one(self, x: np.ndarray) -> float:
        return float(self.predict(x)[0])

    def save(self, path: str) -> None:
        np.savez(path, w=self.w, b=self.b, mu=self.mu, sd=self.sd,
                 schema_version=self.schema_version, n_samples=self.n_samples)

    @staticmethod
    def load(path: str) -> "PreferenceModel":
        z = np.load(path, allow_pickle=False)
        return PreferenceModel(w=z["w"], b=float(z["b"]), mu=z["mu"], sd=z["sd"],
                               schema_version=int(z["schema_version"]),
                               n_samples=int(z["n_samples"]))


# --------------------------------------------------------------------------- #
# Global + personal blend
# --------------------------------------------------------------------------- #
DEFAULT_PERSONAL_WEIGHT = 0.30


@dataclass
class BlendedPreference:
    """global keeps the whole userbase's taste; personal adapts to one photographer.
    A NEW user (no personal model) scores at 100% global — good results from day one."""
    global_model: Optional[PreferenceModel]
    personal_model: Optional[PreferenceModel] = None
    personal_weight: float = DEFAULT_PERSONAL_WEIGHT

    def __post_init__(self):
        # A personal model trained on a different feature schema is unusable — ignore it
        # rather than feed it a wrong-width vector.
        if (self.personal_model is not None and self.global_model is not None
                and self.personal_model.schema_version != self.global_model.schema_version):
            self.personal_model = None

    def score(self, sig, scene: Optional[SceneCategory] = None) -> float:
        x = feature_vector(sig, scene)
        g = self.global_model.predict_one(x) if self.global_model else 0.5
        if self.personal_model is None:
            return g
        p = self.personal_model.predict_one(x)
        w = float(np.clip(self.personal_weight, 0.0, 1.0))
        return (1.0 - w) * g + w * p


def build_training_matrix(sig_label_pairs: Sequence[Tuple[object, float]]
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """(X, y) from [(FrameSignals, keep_target), ...] — the seam the offline trainer fills
    once it has run the culler's detectors over a catalog's previews."""
    X = np.stack([feature_vector(s) for s, _ in sig_label_pairs]) if sig_label_pairs \
        else np.zeros((0, feature_dim()), dtype=np.float32)
    y = np.asarray([t for _, t in sig_label_pairs], dtype=np.float32)
    return X, y
