"""Hair step entry — thin re-export of the adapter (logic in adapters/hair_adapter.py). Import
from here or from adapters; both resolve to the same class."""
from .adapters.hair_adapter import HairAdapter

__all__ = ["HairAdapter"]
