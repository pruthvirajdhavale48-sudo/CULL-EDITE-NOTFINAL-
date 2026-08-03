"""Vendored CodeFormer network — torch-only, so it runs on Python 3.14 without basicsr.

The upstream arch files (codeformer_arch.py, vqgan_arch.py — fetched verbatim from
github.com/sczhou/CodeFormer) import a handful of basicsr symbols (ARCH_REGISTRY, get_root_logger)
that are trivial to satisfy without the whole library (basicsr pins a Pillow that won't build on
3.14). We register lightweight stub modules under the `basicsr.*` names BEFORE importing the arch,
so the downloaded files stay byte-for-byte upstream (fidelity: state_dict keys match exactly).

The deformable-conv op (basicsr.ops.dcn) is imported only by arch_util.py, which CodeFormer does
NOT use — that file is removed, and dcn is stubbed defensively anyway.
"""
from __future__ import annotations

import logging
import sys
import types

_log = logging.getLogger("cullandedit.retouch.codeformer")


def _module(name: str) -> types.ModuleType:
    m = sys.modules.get(name)
    if m is None:
        m = types.ModuleType(name)
        sys.modules[name] = m
    return m


class _Registry:
    """No-op stand-in for basicsr's ARCH_REGISTRY (@register() is a pass-through decorator)."""
    def register(self, *_a, **_k):
        def deco(cls):
            return cls
        return deco

    def get(self, name):  # not used by our load path, present for completeness
        raise KeyError(name)


# Build the minimal fake basicsr tree the arch files import.
for _pkg in ("basicsr", "basicsr.utils", "basicsr.utils.registry",
             "basicsr.archs", "basicsr.ops", "basicsr.ops.dcn"):
    _module(_pkg)
_module("basicsr.utils.registry").ARCH_REGISTRY = _Registry()
_module("basicsr.utils").get_root_logger = lambda *_a, **_k: _log
_dcn = _module("basicsr.ops.dcn")
_dcn.ModulatedDeformConvPack = object
_dcn.modulated_deform_conv = lambda *_a, **_k: None

# Import the vendored vqgan_arch, then expose it under the name codeformer_arch's `import *` uses.
from . import vqgan_arch as _vqgan  # noqa: E402
sys.modules["basicsr.archs.vqgan_arch"] = _vqgan

from .codeformer_arch import CodeFormer  # noqa: E402,F401
