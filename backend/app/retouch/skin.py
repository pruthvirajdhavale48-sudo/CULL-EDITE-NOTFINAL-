"""Skin step entry — thin re-export of the adapter (the logic lives in adapters/skin_adapter.py
so the model routing stays behind the adapter interface). Import from here or from adapters; both
resolve to the same class."""
from .adapters.skin_adapter import SkinAdapter

__all__ = ["SkinAdapter"]
