"""Model adapters — every model is reached only through these interfaces."""
from .base import BaseAdapter
from .firered_adapter import FireRedAdapter
from .hair_adapter import HairAdapter
from .mirrorppr_adapter import MirrorPPRAdapter
from .skin_adapter import SkinAdapter

__all__ = [
    "BaseAdapter",
    "MirrorPPRAdapter", "FireRedAdapter",
    "SkinAdapter", "HairAdapter",
]
