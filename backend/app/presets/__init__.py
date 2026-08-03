"""Develop-preset store — import/manage Lightroom .xmp develop presets.

Presets are read-only develop-setting bundles the photographer applies at Edit
time. We parse the crs: adjustments out of an .xmp, count them, and persist a
small JSON index (no catalog writes). Applying a preset composes its settings
with the pipeline's resolved WB/exposure at delivery time.
"""
