"""Conservative light metering from camera previews, with explicit evidence.

This is not a RAW renderer: camera tone curves and local masks limit precision.
Use robust subject/midtone statistics, not a blanket indoor/outdoor EV offset.
"""
import math
import numpy as np
from PIL import Image
from .final_validator import neutral_candidates, neutral_consensus, render_wb


def linear(x):
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def measure(rgb, skin=None):
    rgb = np.asarray(rgb, dtype=np.float32)
    lum = linear(rgb) @ np.array([.2126, .7152, .0722])
    h, w = lum.shape
    region = lum[h//4: max(h//4+1,3*h//4), w//4:max(w//4+1,3*w//4)]
    source = 'central_midtones'
    if skin is not None and skin.shape == lum.shape:
        # Face parsing on a wide shot can label bright sky as skin. Require
        # plausible chroma too; never meter those pixels as a person's face.
        r, g, b = rgb[...,0], rgb[...,1], rgb[...,2]
        plausible = (r > g * 1.025) & (r > b * 1.05) & (r-g < .30) & (lum > .015) & (lum < .8)
        skin = skin.astype(bool) & plausible
        if .004 < skin.mean() < .35:
            region = lum[skin]
            source = 'skin'
    key = float(np.median(region))
    # A range preserves naturally dark/light subjects. Only correct departures
    # from it; do not force all complexions or scenes to the same gray value.
    low, high = float(linear(np.array(.36))), float(linear(np.array(.58)))
    target = min(high, max(low, key))
    needed = math.log2(max(target, .001) / max(key, .001))
    # Smooth around an already acceptable exposure.
    needed *= abs(needed) / (abs(needed) + .15)
    highlight = float(np.quantile(lum, .98))
    headroom = math.log2(float(linear(np.array(.96))) / max(highlight, .001))
    neutral = neutral_consensus(neutral_candidates(rgb, skin))
    return dict(subject_source=source, subject_luminance=key, required_ev=needed,
                highlight_headroom_ev=headroom, clipped_fraction=float((lum > .98).mean()),
                neutral=list(neutral) if neutral is not None else None)


def analyze(path, skin=None):
    if not path:
        return None
    try:
        with Image.open(path) as im:
            im = im.convert('RGB'); im.thumbnail((384, 384))
            rgb = np.asarray(im, dtype=np.float32) / 255
        if skin is not None:
            skin = np.asarray(Image.fromarray(skin.astype('uint8')).resize(
                (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST), dtype=bool)
        return measure(rgb, skin)
    except (OSError, ValueError, TypeError):
        return None


def exposure(predicted, evidence):
    need = evidence['required_ev']
    # Learned style may move the metered result a little, not overpower it.
    result = need + .15 * math.tanh((predicted - need) / .4)
    if result > 0:
        # Protect broad highlights while ignoring isolated tiny speculars.
        result = min(result, max(0.0, evidence['highlight_headroom_ev']))
    return result


def white_balance(temp, tint, anchor_temp, anchor_tint, evidence):
    neutral = evidence.get('neutral')
    if neutral is None or neutral[2] < .55:
        return temp, tint, False
    warmth, green, confidence = neutral
    # A mildly creamy reference is allowed. Do not cool already neutral/warm
    # material merely to make every surface perfectly gray.
    target_warmth = min(.018, max(.004, warmth))
    target_green = min(.004, max(-.004, green))
    g = (1 + 2*green) / 3
    r = (1 - g + warmth) / 2
    pixel = np.array([[[r, g, r-warmth]]], dtype=np.float32)
    def chroma(t, i):
        p = render_wb(pixel, anchor_temp, anchor_tint, t, i)[0,0]
        p = p / p.sum()
        return np.array([p[0]-p[2], p[1]-(p[0]+p[2])/2])
    base = chroma(anchor_temp, anchor_tint)
    # Numerical response of the preview transform, on a perceptual Kelvin scale.
    tstep = 1e6/(1e6/anchor_temp - 1)
    jac = np.column_stack((chroma(tstep, anchor_tint)-base,
                           chroma(anchor_temp, anchor_tint+1)-base))
    delta = np.linalg.lstsq(jac, np.array([target_warmth,target_green])-base, rcond=None)[0]
    mired, dtint = np.clip(delta, [-15, -6], [15, 6]) * confidence
    measured_temp = 1e6/(1e6/anchor_temp - mired)
    # Trust the measured residual over a strong historical stylistic cast.
    return float(np.clip(measured_temp, 2000, 12000)), float(np.clip(anchor_tint + dtint, -150, 150)), True
