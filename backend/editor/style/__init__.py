"""Phase 5 — photographer-style encoder.

Learns a latent style vector per photographer, discovered from the data (no manual presets).
Two interchangeable modes:
  - "id"      : a learned embedding table keyed by photographer/catalog id — the latent IS the
                style, found by end-to-end training.
  - "content" : an MLP over a photographer's mean visual embedding — generalises to an unseen
                photographer from a few of their edits (few-shot), no retrain.
Different photographers therefore land on different latent vectors; the regression trunk is
conditioned on this vector, so the same scene is graded in each photographer's own style.
"""
from __future__ import annotations

from .encoder import StyleEncoder

__all__ = ["StyleEncoder"]
