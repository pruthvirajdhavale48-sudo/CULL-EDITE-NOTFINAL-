"""Clustering — DINOv2-embedding burst grouping (spec §6 FAISS + §7 HDBSCAN).

Works today on sklearn (HDBSCAN + NearestNeighbors); if the optional `faiss` package is present
it is used for the nearest-neighbour index automatically. Consumes DINOv2 embeddings (the same
768-d vectors the culler can already produce) and returns cluster ids + NN distances.
"""
from __future__ import annotations

from .cluster import BurstClusterer, NeighborIndex, cluster_embeddings

__all__ = ["BurstClusterer", "NeighborIndex", "cluster_embeddings"]
