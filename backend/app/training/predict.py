"""Style predictor — the inference face of Module 3, consumed by Module 4.

Loads the trained style model and predicts, per frame (from its preview features
+ as-shot WB anchor):
    temp_delta, tint_delta, exposure  (+ predictive variance -> confidence)

Model selection order:
  1. ONNX ConvNeXt-Tiny via model_zoo ('style_regressor') if the weight exists.
  2. numpy HeteroscedasticRidge (.npz) trained by train.py.
Both honor the delta-from-as-shot design: WB outputs are corrections to be added
to the camera's as-shot temp/tint.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .. import model_zoo
from .develop_params import TARGET_NAMES
from .features import FeatureSchema, extract_features
from .regressor_numpy import HeteroscedasticRidge
from .train import NUMPY_MODEL

log = logging.getLogger("cullandedit.predict")


# --------------------------------------------------------------------------------------- #
# V4 white-balance override. When active AND a V4 MLP checkpoint resolves, the V4 model
# supplies temp/tint ONLY — confidence, exposure and every other develop slider still come
# from the shipping V2 model, so tiering / blend / scene priors / Layer-3 are byte-identical
# and the ONLY variable is the WB number.
#
# GRADUATED (default ON) after clearing both gates on held-out kishor 3:
#   - raw prediction  : V4 −99 K temp vs V2, airtight at full scale (tools/measure_wb_v4.py)
#   - end-to-end      : V4 −40 K temp through the real resolver + scene priors, tint neutral
#                       (tools/measure_wb_v4_endtoend.py) — the downstream did not erase it.
# Reversible: set CULLEDIT_WB_V4=0 to force the V2 path. If no checkpoint is present, the
# loader returns None and the resolver falls back to V2 automatically (never fails).
# --------------------------------------------------------------------------------------- #
def _v4_enabled() -> bool:
    v = os.environ.get("CULLEDIT_WB_V4", "").strip().lower()
    if v in ("0", "false", "off", "no"):
        return False
    return True                     # default ON; both gates cleared. CULLEDIT_WB_V4=0 to disable.


def _v4_model_path() -> Path:
    p = os.environ.get("CULLEDIT_WB_V4_PATH")
    if p:
        return Path(p)
    return Path(__file__).resolve().parents[2] / "models" / "wb_v4" / "model.pt"


def _load_v4():
    """The V4 MLP model, or None when the flag is off / weights absent / load fails."""
    if not _v4_enabled():
        return None
    try:
        path = _v4_model_path()
        if not path.is_file():
            log.info("WB V4 requested but no checkpoint at %s — using V2", path)
            return None
        from ..wb.v4.model import WBMLPModel
        m = WBMLPModel.load(path)
        log.info("WB V4 MLP active (%s, %d features)", path, m.in_dim)
        return m
    except Exception as e:                               # noqa: BLE001
        log.warning("WB V4 load failed (%s); using V2", e)
        return None


# --------------------------------------------------------------------------------------- #
# wb_x10 — the DINOv2+SigLIP2 fusion WB (target_space=mired_residual). Default OFF (opposite of
# V4, which defaults on): it must be explicitly enabled per catalog to A/B in the app, because it
# runs two large ViTs per frame (much slower than V4's classical features). When on and a
# checkpoint exists, it OVERRIDES temp/tint (taking precedence over V4). See wb-x10-beats-v4 /
# wb-mired-rejected-v7: it beats V4 on median AND flattens the indoor/outdoor scene-flip IN
# AGGREGATE across cameras — but a camera-isolated check on ILCE-7M4 alone (2026-09-20, partial
# kishor-2-only sample, n=62 indoor) still showed a -814K signed indoor bias (sign_flip=True for
# this camera specifically). Do not flip this default again without a full-pool, per-camera V7
# check (needs the kishor-1 feature cache rebuilt; see reports/ for the partial run).
def _wb_x10_enabled() -> bool:
    v = os.environ.get("CULLEDIT_WB_X10", "").strip().lower()
    return v in ("1", "true", "on", "yes")          # default OFF


# --debug-wb (spec §2). No CLI in this class owns argv, so it is threaded as an env var —
# tools/wb_debug.py (the actual --debug-wb entry point) sets this before importing anything
# that reads it, and any other caller can set it directly for the same effect. Checked live
# (not cached), so a script can flip it on/off per-image without reloading the predictor.
def _wb_debug_enabled() -> bool:
    return os.environ.get("CULLEDIT_WB_DEBUG", "").strip().lower() in ("1", "true", "on", "yes")


def _wb_x10_path() -> Path:
    p = os.environ.get("CULLEDIT_WB_X10_PATH")
    if p:
        return Path(p)
    return Path(__file__).resolve().parents[2] / "models" / "wb_x10" / "model.pt"


# Target spaces the resolver's decode logic (X10Model._decode_pred / wb_space.py) is
# actually written to handle. Section 3 of the production-fix investigation: the
# checkpoint's target_space must be read from ITS OWN saved config (never assumed), and
# an unrecognised one must refuse to run rather than have `_decode_pred` silently treat
# it as something it isn't. `X10Model._decode_pred` already branches on
# `("mired", "mired_residual")` vs. everything else (kelvin_delta); those are the only
# two branches that exist, so those are the only two families this may pass.
KNOWN_WB_X10_TARGET_SPACES = ("kelvin_delta", "mired", "mired_residual")


def _load_wb_x10():
    """An X10Predictor, or None when the flag is off / weights absent / load fails. Lazy: the
    heavy wb_x10 + encoder imports only happen when the flag is explicitly on."""
    if not _wb_x10_enabled():
        return None
    try:
        path = _wb_x10_path()
        if not path.is_file():
            log.info("WB x10 requested but no checkpoint at %s — staying on V4/V2", path)
            return None
        from wb_x10.inference.predict import X10Predictor
        pred = X10Predictor.load(path)
        ckpt_space = str(getattr(pred.model.cfg, "target_space", "") or "")
        # FAIL LOUDLY on a target-space this build cannot decode (spec §3) — refuse to
        # activate wb_x10 rather than let `_decode_pred` silently fall through to the
        # kelvin_delta branch for a space it was never written to handle. This is an
        # ERROR-level, unmistakable log, not the routine "no checkpoint" info line above
        # — a mismatch here means the checkpoint and this code have drifted apart.
        if ckpt_space not in KNOWN_WB_X10_TARGET_SPACES:
            log.error("WB x10 REFUSING to activate: checkpoint target_space=%r is not one "
                     "of %s — decoding it would silently misinterpret the model's output "
                     "units. Staying on V4/V2 until this is resolved.",
                     ckpt_space, KNOWN_WB_X10_TARGET_SPACES)
            return None
        log.info("WB x10 active (%s, target_space=%s) — SLOW: two ViTs/frame",
                 path, ckpt_space)
        return pred
    except Exception as e:                               # noqa: BLE001
        log.warning("WB x10 load failed (%s); staying on V4/V2", e)
        return None


@dataclass
class StylePrediction:
    temp_delta: float
    tint_delta: float
    exposure_delta: float
    confidence: float  # 0..1 from predictive variance
    source: str        # "onnx" | "ridge" | "none"
    develop: dict = None  # ALL sliders keyed by internal name (temp/tint = delta)
    # PRODUCTION WB REGRESSION FIX (wb_x10 wild casts): whether `tint_delta` above is a
    # DELTA to add to as-shot tint (the field's name, and every other producer's
    # contract) or an ALREADY-ABSOLUTE final tint value. Before this field existed, the
    # resolver decided this ENTIRELY from `learned_targets()` — a check that has zero
    # knowledge of wb_x10 and only happened to come out right when an ONNX base model
    # was also loaded. wb_x10's tint (see _maybe_wb_x10 below) IS absolute — confirmed
    # by tracing wb_head.blend_with_camera, which blends the model's raw tint toward
    # as_shot_tint in absolute LR-tint units, not delta units. Setting this explicitly
    # makes that fact part of the data instead of an inferred side effect.
    tint_is_absolute: bool = False

    def absolute_sliders(self) -> dict:
        """The non-WB/exposure sliders to write straight into XMP."""
        d = self.develop or {}
        return {n: v for n, v in d.items()
                if n not in ("temp_delta", "tint_delta", "exposure_delta")}


class StylePredictor:
    def __init__(self):
        self._ridge: Optional[HeteroscedasticRidge] = None
        self._onnx = model_zoo.load_onnx("style_regressor")  # None if absent
        self.schema = FeatureSchema()               # v1 until a model says otherwise
        if self._onnx is None and Path(NUMPY_MODEL).exists():
            self._ridge = HeteroscedasticRidge.load(Path(NUMPY_MODEL))
            self.schema = self._schema_for(self._ridge)
        self._learned: Optional[set] = None
        self._constants: dict = {}
        self._routes = self._load_routes()
        self._v4 = None if {"temp_delta", "tint_delta"} <= self._routes.keys() else _load_v4()          # None unless CULLEDIT_WB_V4 is on and a checkpoint exists
        self._wb_x10 = None if {"temp_delta", "tint_delta"} <= self._routes.keys() else _load_wb_x10()  # None unless CULLEDIT_WB_X10 is on and a checkpoint exists

    def _load_routes(self) -> dict:
        """Per-slider routing: {slider: (ridge, schema)} from a sibling manifest.

        WHY THIS IS NOT A WEIGHT MERGE. Two models fitted on different catalogs have
        different camera registries and therefore different feature spaces — measured
        here, 56 features against 86. Row i of one model's W is a different feature from
        row i of the other's, the standardisation vectors differ, and the shapes do not
        align. Copying a column across would map one model's camera weights onto
        another's slots and silently produce a third, never-evaluated function.

        So a slider is served by whichever model actually won it, evaluated through THAT
        model's own schema. Every weight is used in the space it was fitted in, and the
        measured per-slider numbers carry over exactly.

        Absent manifest => empty dict => the single-model path, byte-identical to before.
        """
        routes: dict = {}
        self._constants = {}
        try:
            manifest = Path(NUMPY_MODEL).with_name("slider_routing.json")
            if not manifest.exists():
                return routes
            doc = json.loads(manifest.read_text())
            sources = {}
            for key, spec in (doc.get("sources") or {}).items():
                p = manifest.with_name(spec["file"])
                if p.exists():
                    r = HeteroscedasticRidge.load(p)
                    sources[key] = (r, self._schema_for(r))
            for slider, key in (doc.get("routing") or {}).items():
                if key in sources:
                    routes[slider] = sources[key]
            # A slider whose target is effectively a preset value is served by that
            # value, not by a regression. See `_constants` for why this is not laziness.
            self._constants = {k: float(v) for k, v in (doc.get("constants") or {}).items()
                               if not str(k).startswith("_")}
            if self._constants:
                log.info("style model: constant sliders %s",
                         ", ".join(f"{k}={v:g}" for k, v in self._constants.items()))
            if routes:
                log.info("style model: per-slider routing active for %s",
                         ", ".join(f"{s}<-{k}" for s, k in (doc.get("routing") or {}).items()))
        except Exception as e:                                  # noqa: BLE001
            log.warning("slider routing manifest unusable (%s) — using the single model", e)
            return {}
        return routes

    def _apply_routes(self, base: "StylePrediction", preview_path: str,
                      meta) -> "StylePrediction":
        """Overwrite the routed sliders with their own model's prediction, then pin any
        constant sliders.

        WHY A CONSTANT IS THE RIGHT ANSWER FOR SOME SLIDERS, measured on contrast:

          the target is a preset, not a decision   -21 on 56.4% of photos and -22 on
                                                   36.3% — 92.7% is two values
          the features cannot see it               max |r| over all 56 features is 0.226,
                                                   none above 0.30, train R^2 0.133
          the fit is UNDERfit, not overfit         train MAE 1.680 vs held-out 0.827 —
                                                   held-out is BETTER than train
          the objective disagrees with the metric  a squared-error ridge predicts the
                                                   conditional MEAN; MAE is minimised by
                                                   the MEDIAN, and on a near-binary target
                                                   that gap is most of the error

        So the regression can only add noise around a value it cannot predict, and every
        wobble is pure error. Held-out camera MAN: ridge 0.827, train mean 0.549,
        median/modal -21 -> 0.531.
        """
        if not self._routes and not self._constants:
            return base
        if not preview_path and not self._constants:
            return base
        develop = dict(base.develop or {})
        by_model: dict = {}
        for slider, (ridge, schema) in (self._routes if preview_path else {}).items():
            k = id(ridge)
            if k not in by_model:
                feats = schema.extract(preview_path, meta)
                if feats is None or feats.shape[-1] != ridge.n_features:
                    by_model[k] = None
                else:
                    mean, _ = ridge.predict(feats[None, :])
                    by_model[k] = {n: float(mean[0][i])
                                   for i, n in enumerate(TARGET_NAMES) if i < len(mean[0])}
            got = by_model[k]
            if got and slider in got:
                develop[slider] = got[slider]
        # A CONSTANT IS A FALLBACK, NOT AN OVERRIDE.
        #
        # These used to be written last and unconditionally, so they clobbered whatever a
        # model had just predicted for the same slider. That silently defeated the Learner:
        # pushing "Basic Settings" trains contrast/highlights/shadows/whites/blacks and
        # routes them to the new model, and then every one of those five was overwritten by
        # the constant on its way out. The push reported success, the panel said trained, and
        # not one of the photographer's values reached the edit.
        #
        # A constant now yields to an EXPLICIT route only. That is deliberately narrow: the
        # default source predicts these sliders too, so "any prediction wins" would have
        # changed the shipped look for everyone (measured: blacks +70 -> +29, whites -38 ->
        # -56) on a change nobody asked for. An explicit entry in `routing` is a statement
        # that this slider is now served by a trained model -- which is precisely what a
        # Learner push writes -- so that, and only that, overrides the recipe.
        for slider, value in (self._constants or {}).items():
            if slider not in self._routes:
                develop[slider] = value
        return StylePrediction(
            develop.get("temp_delta", base.temp_delta),
            develop.get("tint_delta", base.tint_delta),
            develop.get("exposure_delta", base.exposure_delta), base.confidence,
            (base.source if base.source != "none" else "routed") if any(by_model.values()) else base.source,
            develop, tint_is_absolute=(False if "tint_delta" in self._routes and any(by_model.values())
                                       else base.tint_is_absolute))

    @staticmethod
    def _schema_for(ridge) -> FeatureSchema:
        """The model tells us how to feed it — never the other way round.

        A model carrying a schema is authoritative (it was saved with its own registry).
        One without is from before schemas existed, so it is v1 by definition; we infer
        from the weight shape rather than assume, and REFUSE to invent a registry for a
        wide model, because a guessed registry maps camera slots to the wrong cameras and
        would be worse than not being camera-aware at all.
        """
        s = FeatureSchema.from_dict(ridge.schema) if getattr(ridge, "schema", None) else None
        if s is not None:
            if s.dim != ridge.n_features:
                log.error("model schema says %d features but the weights want %d — "
                          "ignoring the schema and treating it as v1", s.dim, ridge.n_features)
                return FeatureSchema.for_dim(ridge.n_features)
            return s
        return FeatureSchema.for_dim(ridge.n_features)

    @property
    def camera_aware(self) -> bool:
        return self.schema.camera_aware

    @property
    def ready(self) -> bool:
        return self._onnx is not None or self._ridge is not None

    def learned_targets(self) -> set:
        """The sliders this model actually learned something about.

        A slider whose weights AND bias are all zero was never taught: the training
        catalogs never moved it. The model still "predicts" it — as a confident 0.0 —
        and that zero is indistinguishable from a real decision downstream, so it gets
        written into Lightroom and silently flattens whatever was there.

        The shipped model learned nothing for highlights, shadows, whites, texture,
        dehaze or saturation. Callers use this to tell "the model says leave it alone"
        apart from "the model has no opinion", and fall back to the content-aware
        auto-tone for the latter.
        """
        if self._learned is not None:
            return self._learned
        learned = set()
        if self._ridge is not None:
            W = getattr(self._ridge, "W", None)
            if W is not None:
                for i, name in enumerate(TARGET_NAMES):
                    if i >= W.shape[1]:
                        break
                    if float(np.abs(W[:, i]).sum()) > 1e-9:
                        learned.add(name)
        elif self._onnx is not None:
            # ONNX: we cannot inspect weights directly. Be conservative — only trust
            # the targets we KNOW the model was trained to predict (WB + exposure).
            # Highlights/shadows/whites/blacks/contrast/etc. fall back to auto_tone
            # unless a future model proves it actually learned them.
            learned = {"temp_delta", "tint_delta", "exposure_delta"}
        # A routed slider is learned when the model SERVING it learned it — asking the
        # primary would report "not learned" for a slider the primary never owns, and
        # the resolver would fall back to auto-tone over a perfectly good prediction.
        for slider, (ridge, _schema) in (self._routes or {}).items():
            j = TARGET_NAMES.index(slider) if slider in TARGET_NAMES else -1
            if j >= 0 and j < ridge.W.shape[1]:
                col = ridge.W[:, j]
                if float(np.abs(col).sum()) > 1e-9:      # weights OR a non-zero bias
                    learned.add(slider)
                else:
                    learned.discard(slider)
        learned |= set(self._constants or {})
        self._learned = learned
        return learned

    def predict_from_features(self, feats: np.ndarray) -> StylePrediction:
        if self._ridge is not None:
            # Do not silently mix schemas. extract_features() pads to FEATURE_DIM, so a
            # wrong-width vector could sail through and predict confident garbage; a
            # mismatch here means the caller built the vector with a different schema than
            # the model was trained on, and the honest answer is no prediction.
            if feats.shape[-1] != self._ridge.n_features:
                log.error("feature/model mismatch: got %d, model wants %d (schema v%d) — "
                          "refusing to predict", feats.shape[-1], self._ridge.n_features,
                          self.schema.version)
                return StylePrediction(0.0, 0.0, 0.0, 0.0, "none", {})
            mean, var = self._ridge.predict(feats[None, :])
            m = mean[0]; v = var[0]
            conf = float(np.clip(1.0 / (1.0 + np.mean(v)), 0.0, 1.0))
            develop = {name: float(m[i]) for i, name in enumerate(TARGET_NAMES) if i < len(m)}
            return StylePrediction(
                develop.get("temp_delta", 0.0), develop.get("tint_delta", 0.0),
                develop.get("exposure_delta", develop.get("exposure", 0.0)), conf, "ridge", develop)
        # ONNX path requires the raw image; predict_from_preview handles that.
        return StylePrediction(0.0, 0.0, 0.0, 0.0, "none", {})

    def predict_batch_from_features(self, feats: np.ndarray) -> list[StylePrediction]:
        """Batch prediction from feature array (n_samples, n_features)."""
        if self._ridge is None:
            return [StylePrediction(0.0, 0.0, 0.0, 0.0, "none", {}) for _ in range(len(feats))]
        if feats.shape[-1] != self._ridge.n_features:
            log.error("feature/model mismatch: got %d, model wants %d (schema v%d) — "
                      "refusing to predict", feats.shape[-1], self._ridge.n_features,
                      self.schema.version)
            return [StylePrediction(0.0, 0.0, 0.0, 0.0, "none", {}) for _ in range(len(feats))]
        mean, var = self._ridge.predict(feats)
        results = []
        for i in range(len(feats)):
            m = mean[i]; v = var[i]
            conf = float(np.clip(1.0 / (1.0 + np.mean(v)), 0.0, 1.0))
            develop = {name: float(m[j]) for j, name in enumerate(TARGET_NAMES) if j < len(m)}
            results.append(StylePrediction(
                develop.get("temp_delta", 0.0), develop.get("tint_delta", 0.0),
                develop.get("exposure_delta", develop.get("exposure", 0.0)), conf, "ridge", develop))
        return results

    def predict_from_preview(self, preview_path: str,
                             as_shot_temp: float, as_shot_tint: float,
                             meta=None) -> StylePrediction:
        """`meta` is a CameraMetadata. A v1 model ignores it entirely (so old models are
        bit-identical to what they trained on); a v2 model uses it to become camera-aware.
        Passing None to a v2 model is safe — the camera one-hot is then all-zeros, i.e.
        'no camera opinion', and it falls back to the shared behaviour."""
        if self._onnx is not None:
            base = self._predict_onnx(preview_path, as_shot_temp, as_shot_tint)
        elif self._ridge is None:
            base = StylePrediction(0.0, 0.0, 0.0, 0.0, "none")
        else:
            feats = self.schema.extract(preview_path, meta)
            base = (self.predict_from_features(feats) if feats is not None
                    else StylePrediction(0.0, 0.0, 0.0, 0.0, "none"))
        base = self._maybe_v4(base, preview_path, meta)
        base = self._maybe_wb_x10(base, preview_path, as_shot_temp, as_shot_tint, meta)
        return self._apply_routes(base, preview_path, meta)

    def _maybe_v4(self, base: StylePrediction, preview_path: str, meta) -> StylePrediction:
        """Override ONLY temp/tint with the V4 MLP when active. Confidence, exposure and all
        other sliders stay as the V2 model produced them, so the resolver's tiering, blend,
        scene priors and Layer-3 see an identical prediction except for the WB value."""
        if self._v4 is None or not preview_path:
            return base
        td = self._v4.predict_preview(preview_path, meta)
        if td is None:
            return base
        base.temp_delta = float(td[0])
        base.tint_delta = float(td[1])
        if base.develop is not None:
            base.develop["temp_delta"] = float(td[0])
            base.develop["tint_delta"] = float(td[1])
        base.source = "v4_mlp" if base.source == "none" else f"{base.source}+v4"
        return base

    def _maybe_wb_x10(self, base: StylePrediction, preview_path: str,
                      as_shot_temp: float, as_shot_tint: float, meta) -> StylePrediction:
        """Override temp/tint with wb_x10 (mired_residual) when active — takes precedence over V4.
        Everything else (confidence, exposure, other sliders) is untouched, so the resolver sees an
        identical prediction except for the WB value. No-op unless CULLEDIT_WB_X10 is on.

        SAFETY VALIDATION (spec §10) + explicit absolute-tint contract (spec §3/§9), added as part
        of the production wild-white-balance-cast investigation: `res.tint` is a BLENDED ABSOLUTE
        tint (confirmed by tracing wb_head.blend_with_camera — it interpolates toward as_shot_tint
        in absolute units), never a delta, so it is marked as such via `tint_is_absolute` instead of
        being silently reinterpreted downstream. A NaN/Inf/impossible value is rejected outright
        (kept-prior-WB fallback, loudly logged) rather than clamped-and-trusted.
        """
        if self._wb_x10 is None or not preview_path:
            return base
        debug = _wb_debug_enabled()
        try:
            import cv2
            bgr = cv2.imread(str(preview_path))
            if bgr is None:
                if debug:
                    log.info("WB_DEBUG %s: wb_x10 skipped (preview unreadable)", preview_path)
                return base
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            camera = getattr(meta, "model", None) if meta is not None else None
            res = self._wb_x10.predict_rgb(rgb, float(as_shot_temp), camera=camera,
                                           as_shot_tint=float(as_shot_tint))
        except Exception as e:                           # noqa: BLE001 — never fail a job on WB
            log.debug("wb_x10 predict failed for %s (%s); keeping prior WB", preview_path, e)
            return base

        # --- safety validation (spec §10): NaN/Inf/impossible values are REJECTED, never
        # silently clamped-and-trusted. Physical bounds mirror wb_space.py's own KELVIN/TINT
        # limits — the ONE place that owns model<->Lightroom unit conversion — so this check
        # can never drift from what the model was actually trained to produce.
        from wb_space import KELVIN_MIN, KELVIN_MAX, TINT_MIN, TINT_MAX
        reason = None
        if not np.isfinite(res.temp) or not np.isfinite(res.tint):
            reason = f"non-finite prediction (temp={res.temp}, tint={res.tint})"
        elif not (KELVIN_MIN <= res.temp <= KELVIN_MAX):
            reason = f"temp {res.temp:.0f}K outside physical range [{KELVIN_MIN:.0f},{KELVIN_MAX:.0f}]"
        elif not (TINT_MIN <= res.tint <= TINT_MAX):
            reason = f"tint {res.tint:.1f} outside physical range [{TINT_MIN:.0f},{TINT_MAX:.0f}]"
        if reason:
            log.error("WB_FALLBACK_REASON wb_x10 rejected for %s: %s — keeping prior WB",
                      preview_path, reason)
            return base
        # Large jumps from as-shot are FLAGGED (spec §10) but not auto-rejected — spec §16
        # explicitly forbids destroying legitimate extreme lighting (sunset, tungsten,
        # coloured stage light), which looks identical to a bad prediction from the delta
        # alone. What distinguishes them is confidence, which blend_with_camera already used
        # to pull an uncertain prediction back toward as-shot; a large jump AND low confidence
        # both surviving to here is exactly the case worth a loud note.
        jump_k = abs(res.temp - as_shot_temp)
        jump_tint = abs(res.tint - as_shot_tint)
        if (jump_k > 2000.0 or jump_tint > 60.0) and res.confidence < 0.5:
            log.warning("WB_FALLBACK_REASON wb_x10 large low-confidence jump for %s: "
                       "temp %+.0fK tint %+.1f at confidence %.2f — applying anyway (spec "
                       "§16: could be real lighting), flagged for review",
                       preview_path, res.temp - as_shot_temp, res.tint - as_shot_tint,
                       res.confidence)

        base.temp_delta = float(res.temp - as_shot_temp)   # blended absolute -> delta the resolver wants
        base.tint_delta = float(res.tint)                  # blended absolute — NOT a delta
        base.tint_is_absolute = True                       # make the contract explicit (spec §3/§9)
        if base.develop is not None:
            base.develop["temp_delta"] = base.temp_delta
            base.develop["tint_delta"] = base.tint_delta
        base.source = "wb_x10" if base.source == "none" else f"{base.source}+x10"

        if debug:
            log.info(
                "WB_DEBUG %s\n"
                "  EXIF: as_shot_temp=%.0fK as_shot_tint=%.1f\n"
                "  CHECKPOINT: path=%s target_space=%s\n"
                "  MODEL: raw_temp_delta=%.1f raw_tint=%.1f confidence=%.3f blended=%s\n"
                "  DECODING: target_space_source=checkpoint.cfg.target_space "
                "tint_is_absolute=True tint_is_absolute_source=_maybe_wb_x10(explicit)\n"
                "  RESOLUTION: base_kelvin_used=%.0fK base_kelvin_source=as_shot_temp_arg "
                "delta_applied=%.1fK tint_source=wb_x10_blended_absolute\n"
                "  RESULT: final_temp=%.0fK final_tint=%.1f",
                preview_path, as_shot_temp, as_shot_tint, _wb_x10_path(),
                getattr(self._wb_x10.model.cfg, "target_space", "?"),
                res.temp_delta, res.tint, res.confidence, res.blended,
                as_shot_temp, base.temp_delta, res.temp, res.tint,
            )
        return base

    def _predict_onnx(self, preview_path: str, as_shot_temp: float,
                      as_shot_tint: float) -> StylePrediction:
        try:
            from PIL import Image
            with Image.open(preview_path) as im:
                arr = np.asarray(im.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
            chw = np.transpose(arr, (2, 0, 1))[None, ...]
            as_shot = np.array([[as_shot_temp / 10000.0, as_shot_tint / 100.0]], dtype=np.float32)
            outs = self._onnx.run(None, {"image": chw, "as_shot": as_shot})
            mean, logvar = outs[0][0], outs[1][0]
            conf = float(np.clip(1.0 / (1.0 + np.mean(np.exp(logvar))), 0.0, 1.0))
            return StylePrediction(float(mean[0]), float(mean[1]), float(mean[2]), conf, "onnx")
        except Exception as e:
            log.warning("ONNX style predict failed (%s); returning neutral", e)
            return StylePrediction(0.0, 0.0, 0.0, 0.0, "none")
