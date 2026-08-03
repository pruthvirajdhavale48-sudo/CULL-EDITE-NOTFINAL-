# AI Auto-Straightening

Estimates camera roll and corrects it — or, far more often, decides not to.

```python
from app.straighten import auto_straighten, straighten_batch, StraightenSettings

r = auto_straighten("photo.jpg")
r.applied_rotation      # degrees; 0.0 when it declined
r.crop_rectangle        # only ever set when it DID rotate
r.reason                # human-readable, shown in the review UI
```

## The API

| call | does |
|---|---|
| `auto_straighten(image, settings=None, debug_path=None) -> StraightenResult` | one image; never raises |
| `straighten_batch(images, settings, workers, progress_cb) -> [StraightenResult]` | parallel; preserves input order |
| `apply_rotation(bgr, angle, crop=None) -> bgr` | applies a result (use this — the sign is easy to invert) |

`StraightenResult` carries `rotation_angle`, `confidence`, `scene_type`, the four
per-estimator angles (`face_angle`, `body_angle`, `line_angle`,
`vanishing_point_angle`), `applied_rotation`, `crop_rectangle`, `reason`, and
`debug_image`. `as_dict()` serialises it for the API/UI.

## How it decides

Four estimators each answer "how far is this rolled?" from different evidence, and
`fuse.py` combines them with scene-adaptive weights (`settings.DEFAULT_WEIGHTS`).

| estimator | evidence | fires | right within 1° | median error |
|---|---|---|---|---|
| `lines` | LSD segments that should be level (walls, floors, horizons) | often | **98%** | 0.12° |
| `vp` | RANSAC vertical vanishing point | often | 65% | 0.54° |
| `face` | eye line — YuNet detects, MediaPipe Face Mesh measures | most photos | 60% | 0.43° |
| `pose` | shoulder line, only when the face is hidden | rarely | ~45% | — |

Measured on 120 real wedding photos with synthetic known tilts
(`tools/calibrate_straighten.py`). Three things fall out of that table and are worth
understanding before changing anything:

**Evidence is not all worth the same.** Estimators are scaled by their measured track
record (`settings.ESTIMATOR_RELIABILITY`) before they get a vote.

**Dissent from a weak estimator is rejected, not averaged.** A guest tilting their head
disagrees with a confidently measured wall; that is not evidence the wall is wrong.
Treating it as doubt cut the straightening rate by two thirds.

**Confidence is a calibrated probability, not a dial.** The raw agreement score is
passed through a fitted logistic (`settings.CALIBRATION`), so `confidence_threshold =
0.80` really does mean *"only act when it's ≥80% likely to be right"*. Measured:

| threshold | straightened | correct |
|---|---|---|
| 0.90 | 12% | 94% |
| **0.80** (default) | **18%** | **92%** |
| 0.70 | 27% | 88% |
| 0.60 | 39% | 78% |

## Two rules it will not break

1. **No rotation → no crop.** A crop is only ever the consequence of a rotation. This
   module exists because the previous one conflated the two and cropped photos it had
   not rotated.
2. **It fails closed.** A wrong rotation is destructive and invisible until the
   photographer opens Lightroom; a missed 0.5° tilt costs nothing. Rotations beyond
   `max_rotation` are *refused, not clamped* — an estimate that extreme is far likelier
   to be a misread than a real 20° tilt. And if levelling would crop into a detected
   face, the rotation is dropped entirely.

## Models

Both are optional and fetched by `setup_models.py`; the module degrades signal by signal
rather than breaking.

- **`face_landmarker`** (3.7 MB) — strongly recommended. Without it the eye line falls
  back to YuNet's 5 coarse landmarks, whose ~2.7° error is *larger than the tilts we are
  trying to correct* (17% vs 60% accurate).
- **`pose_landmarker`** (5 MB) — optional; only consulted when the face is hidden.

## Cost

~43 ms/image on the 1800px previews ingest already produced → **≈3.5 min for a
5,000-image gallery** on the thread pool. That budget is why SAM 2 / DINOv2 / YOLO are
not in the hot path: they would add hours for signal the geometry already provides. They
plug in behind the same `Estimate` interface if that trade ever changes — add one module
under `estimators/` and one weight in `settings.DEFAULT_WEIGHTS`.

## Debugging

`StraightenSettings(debug=True)` + `debug_path=...` renders an overlay: green = lines
that voted, red = rejected outliers, cyan = face boxes and their eye lines, yellow = the
crop, plus a panel with every estimator's angle, confidence and the final decision.

## Re-calibrating

Any change to an estimator invalidates the fitted numbers. Re-derive with:

```
python3 tools/calibrate_straighten.py '/path/to/previews/*.jpg'
```

and paste the printed `CALIBRATION` into `settings.py`.
