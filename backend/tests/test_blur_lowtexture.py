"""Blur detection must not reject in-focus low-texture frames.

Regression from a real shoot (2,154 frames): with the blur slider at 100% the gate binned
154 GOOD photos — family in white ponchos in waterfall mist, backlit faces, a group in a
haze. Every one was in focus; they simply had little texture, so variance-of-Laplacian read
them as soft. The fix is a THIRD necessary condition: the frame must also be soft relative
to its OWN contrast (sharp_norm), which stays high for an in-focus low-contrast scene.
"""
import numpy as np

from app.culling.detectors import FrameSignals, analyze_frame
from app.culling.options import CullOptions


def test_sharp_norm_is_populated():
    """Every analysed frame carries the contrast-normalised sharpness the gate needs."""
    import tempfile
    from PIL import Image
    rng = np.random.default_rng(0)
    img = (rng.normal(128, 40, (400, 600, 3)).clip(0, 255)).astype(np.uint8)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        Image.fromarray(img).save(f.name)
        sig = analyze_frame(f.name, CullOptions())
    assert sig.sharp_norm > 0


def _flag(sig, opts, face_med, frame_med):
    """The service's blur rule, in isolation."""
    rel = opts.blur_rel * (0.5 if opts.profile.allow_motion else 1.0)
    med = face_med if sig.n_faces else frame_med
    if not sig.sharpness or not med:
        return False
    return (sig.sharpness < med * rel
            and sig.sharpness < opts.blur_abs
            and sig.sharp_norm < opts.blur_norm)


def test_low_texture_in_focus_frame_is_spared():
    """Low raw sharpness but HIGH sharp-to-contrast ratio = in focus, just low texture."""
    opts = CullOptions.from_dict({"blur": 100})
    # sharpness far below the pool AND below the absolute floor, but its ratio to its own
    # contrast is healthy — a misty poncho scene, not blur.
    sig = FrameSignals(quality_score=0.5, blink_flag=False, focus_flag=False,
                       n_faces=1, sharpness=800.0, sharp_norm=0.30)
    assert _flag(sig, opts, face_med=3000.0, frame_med=2500.0) is False


def test_genuinely_blurred_frame_is_still_flagged():
    """Smeared focus collapses BOTH raw sharpness and the contrast-normalised ratio."""
    opts = CullOptions.from_dict({"blur": 100})
    sig = FrameSignals(quality_score=0.5, blink_flag=False, focus_flag=False,
                       n_faces=1, sharpness=300.0, sharp_norm=0.04)
    assert _flag(sig, opts, face_med=3000.0, frame_med=2500.0) is True


def test_a_sharp_frame_is_never_flagged():
    opts = CullOptions.from_dict({"blur": 100})
    sig = FrameSignals(quality_score=0.5, blink_flag=False, focus_flag=False,
                       n_faces=1, sharpness=3200.0, sharp_norm=0.5)
    assert _flag(sig, opts, face_med=3000.0, frame_med=2500.0) is False


def test_blur_norm_scales_with_the_slider():
    lenient = CullOptions.from_dict({"blur": 0}).blur_norm
    strict = CullOptions.from_dict({"blur": 100}).blur_norm
    assert lenient < strict            # stricter = higher floor = catches more


def test_a_sharp_region_anywhere_rescues_a_smooth_face(tmp_path):
    """Kitty's 50th 7F6A0013: a man holding a finely-printed sign. His face is in focus but
    smooth-skinned, so its region variance was only 276 and the gate binned the shot 'Out of
    focus' — while the sign's fine text measured 3041. focus_ref must be the sharpest thing
    ANYWHERE in the frame, so a sharp plane proves focus even when the face is low-texture."""
    from PIL import Image
    img = np.full((480, 720), 120, np.float32)
    img[100:400, 80:320] = 150.0                                  # flat smooth "face"
    yy, xx = np.indices((300, 300))
    img[100:400, 360:660] = ((yy // 12 + xx // 12) % 2) * 220 + 15   # crisp coarse "sign"
    p = tmp_path / "sign.png"
    Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(p)
    sig = analyze_frame(str(p), CullOptions.from_dict({"blur": 100}))
    # The crisp region must dominate focus_ref, lifting it well clear of the floors.
    assert sig.sharpness > 1100
    assert sig.sharp_norm > 0.12


def test_a_uniformly_blurred_frame_is_still_out_of_focus(tmp_path):
    """The gate must not become a no-op: when NOTHING in the frame is sharp, it is blur."""
    from PIL import Image, ImageFilter
    base = np.zeros((480, 720), np.float32)
    for i in range(0, 720, 40):
        base[:, i:i + 20] = 200
    for j in range(0, 480, 60):
        base[j:j + 30, :] += 40
    blurred = Image.fromarray(base.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(8))
    p = tmp_path / "blur.png"
    blurred.save(p)
    sig = analyze_frame(str(p), CullOptions.from_dict({"blur": 100}))
    assert sig.sharp_norm < CullOptions.from_dict({"blur": 100}).blur_norm
