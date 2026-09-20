"""Bounded per-photo adjustments for the user's gentle-warm preference."""
import math


def gentle_warm(temperature: float, anchor: float) -> float:
    if not (math.isfinite(temperature) and math.isfinite(anchor)) or min(temperature, anchor) <= 0:
        return temperature
    # A smooth perceptual range avoids the identical Kelvin values produced by
    # clipping. Keep a modest warm bias relative to this photo's neutral anchor.
    correction = 1_000_000 / temperature - 1_000_000 / anchor
    delta = -5.0 + 4.0 * correction / math.hypot(correction, 24.0)
    return 1_000_000 / (1_000_000 / anchor + delta)


def natural_tint(predicted: float, anchor: float, pixel_delta: float, style_limit: float = 6.0) -> float:
    """Retain measured variation, allowing a small learned stylistic correction."""
    if not all(math.isfinite(v) for v in (predicted, anchor, pixel_delta)):
        return anchor
    neutral = anchor + 4.0 * math.tanh(pixel_delta / 4.0)
    limit = max(0.0, min(6.0, style_limit))
    return max(-150.0, min(150.0, neutral + limit * math.tanh((predicted - neutral) / 18.0)))


def balanced_exposure(predicted: float, automatic: float) -> float:
    """Suppress unsupported lifts smoothly; don't equalize unrelated photos' EVs.

    The preview is only supporting evidence, not a RAW rendering. Preserve
    modest learned differences, and progressively reduce a lift that disagrees
    with the actual image brightness. Negative targets remain available.
    """
    if not all(math.isfinite(v) for v in (predicted, automatic)):
        return 0.0
    excess = max(0.0, predicted - automatic - 0.35)
    if predicted <= 0 or excess == 0:
        return predicted
    weight = excess / (excess + 0.35)
    return predicted - weight * min(predicted, excess)


def baby_pink_tint(neutral_tint: float, amount: float = 2.0) -> float:
    """Apply the user's subtle pink preference after measured green correction."""
    if not (math.isfinite(neutral_tint) and math.isfinite(amount)):
        return neutral_tint
    return max(-150.0, min(150.0, neutral_tint + max(0.0, min(6.0, amount))))
