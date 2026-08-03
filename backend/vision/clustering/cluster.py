"""Burst / duplicate clustering over DINOv2 embeddings (spec §6, §7).

`NeighborIndex` — a FAISS-style nearest-neighbour index (spec §6). Uses `faiss` if installed
(inner-product on L2-normalised vectors = cosine), else a numpy/sklearn fallback with the SAME
interface, so `nearest_neighbor_distance` is available everywhere.

`cluster_embeddings` — HDBSCAN over the embeddings (spec §7) to auto-detect burst / similar /
duplicate groups without a preset K. Uses `sklearn.cluster.HDBSCAN` (shipped in sklearn ≥1.3);
the standalone `hdbscan` package is used instead if present. Returns a `cluster_id` per frame
(noise points get their own singleton id, never dropped) and each frame's nearest-neighbour
cosine distance (0 = identical). Cluster granularity maps to the spec's three bands:
  distance ≈ 0.00–0.03  → duplicate
  distance ≈ 0.03–0.15  → burst (same moment)
  larger                → similar / distinct
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


def _l2norm(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, np.float32)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


class NeighborIndex:
    """FAISS-style index (spec §6). Cosine via inner product on normalised vectors."""

    def __init__(self, X: np.ndarray):
        self.X = _l2norm(X)
        self._faiss = None
        try:
            import faiss                                  # optional accelerator
            idx = faiss.IndexFlatIP(self.X.shape[1])
            idx.add(self.X)
            self._faiss = idx
        except Exception:                                 # noqa: BLE001
            self._faiss = None

    def search(self, q: np.ndarray, k: int = 2):
        """(distances, indices) for each query — cosine DISTANCE (1 - similarity), self excluded
        by the caller taking column 1."""
        q = _l2norm(np.atleast_2d(q))
        if self._faiss is not None:
            sim, idx = self._faiss.search(q, k)
            return 1.0 - sim, idx
        sims = q @ self.X.T
        idx = np.argsort(-sims, axis=1)[:, :k]
        dist = 1.0 - np.take_along_axis(sims, idx, axis=1)
        return dist.astype(np.float32), idx

    def nn_distances(self) -> np.ndarray:
        """Each row's nearest-OTHER cosine distance (0 = a duplicate exists)."""
        if len(self.X) < 2:
            return np.ones(len(self.X), np.float32)
        d, _ = self.search(self.X, k=2)
        return d[:, 1].astype(np.float32)


def _hdbscan_labels(X: np.ndarray, min_cluster_size: int) -> np.ndarray:
    """HDBSCAN labels on cosine distance; noise (-1) is left for the caller to singleton-ise."""
    try:                                                  # standalone package if present
        import hdbscan
        return hdbscan.HDBSCAN(min_cluster_size=min_cluster_size,
                               metric="euclidean").fit_predict(X)
    except Exception:                                     # noqa: BLE001
        pass
    from sklearn.cluster import HDBSCAN                    # sklearn ≥1.3
    return HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean").fit_predict(X)


@dataclass
class ClusterResult:
    cluster_id: np.ndarray                 # (N,) int, every frame assigned (no dropped noise)
    nn_distance: np.ndarray                # (N,) cosine distance to nearest other frame


def cluster_embeddings(embeddings: np.ndarray, min_cluster_size: int = 2) -> ClusterResult:
    """DINOv2 embeddings -> (cluster_id, nn_distance). L2-normalises first so euclidean HDBSCAN
    on the unit sphere is monotonic in cosine distance."""
    X = _l2norm(embeddings)
    n = len(X)
    if n == 0:
        return ClusterResult(np.zeros(0, int), np.zeros(0, np.float32))
    if n == 1:
        return ClusterResult(np.zeros(1, int), np.ones(1, np.float32))
    labels = _hdbscan_labels(X, max(2, min_cluster_size)).astype(int)
    # give each noise point its OWN cluster id (a lone frame is its own burst, never discarded)
    nxt = int(labels.max()) + 1 if labels.max() >= 0 else 0
    out = labels.copy()
    for i in np.where(labels < 0)[0]:
        out[i] = nxt
        nxt += 1
    return ClusterResult(out, NeighborIndex(X).nn_distances())


class BurstClusterer:
    """Stateful convenience over `cluster_embeddings` for a whole shoot (spec §6/§7 combined)."""

    def __init__(self, min_cluster_size: int = 2):
        self.min_cluster_size = min_cluster_size

    def fit(self, embeddings: np.ndarray) -> ClusterResult:
        return cluster_embeddings(embeddings, self.min_cluster_size)
