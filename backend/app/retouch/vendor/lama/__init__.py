"""Vendored big-LaMa generator — torch-only, so the real FFC-ResNet inpainter runs on Python 3.14
without the saicinpainting framework / pytorch-lightning / kornia.

ffc.py, base.py, spatial_transform.py, squeeze_excitation.py are fetched verbatim from
github.com/advimman/lama (saicinpainting/training/modules) — only their import lines were made
self-contained (the depthwise/multidilated/kornia/SE deps are optional modes big-lama's default
config never enables). The network math and parameter names are upstream, so the big-lama
checkpoint loads strict against FFCResNetGenerator.
"""
from .ffc import FFCResNetGenerator  # noqa: F401
