# app/culling/categorize/identity.py
"""Job-wide face identity, and which identities are the PRINCIPALS.

WHAT ALREADY EXISTED, AND WHAT THIS ADDS. `app/culling/identity.py` already clusters
InsightFace embeddings job-wide for coverage analysis, and `detectors.py` already stores a
512-d `normed_embedding` on every `FaceObs` — the spec's first root cause ("never persists
face embeddings") does not hold. This module does NOT re-detect, re-embed or re-cluster
from scratch: it delegates to that clusterer and adds the part that was genuinely missing —
deciding which two clusters are the principals, and which principal is the bride.

RANKING. A wedding's two principals are not merely the most-photographed faces; a
hard-working uncle can out-frame a groom in a single crowded hour. What separates a
principal is that they are present across the WHOLE job. So clusters are ranked on
coverage AND temporal spread together, and spread is measured against the job's own span.

BRIDE/GROOM. Assigned from attire and context cues scored on the frames where each
principal appears ALONE, never from face-based gender inference — which is both less
accurate on this material and a worse failure to hand a user. It can still land wrong, so
the assignment is one swappable field: `swap_principals()` relabels the whole job with no
re-inference.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

log = logging.getLogger("cullandedit.categorize.identity")

PRINCIPAL_A = "PRINCIPAL_A"
PRINCIPAL_B = "PRINCIPAL_B"

# A face smaller than this is a bystander in the background, not a subject whose
# identity should shape the job's labels.
MIN_FACE_AREA = 0.008
# Coverage and spread contribute to the principal score in this ratio. Spread is
# weighted slightly higher: being present all day is the rarer, more diagnostic signal.
COVERAGE_WEIGHT = 0.45
SPREAD_WEIGHT = 0.55


@dataclass
class Principal:
    """One ranked identity."""
    cluster_id: int
    role: Optional[str] = None            # PRINCIPAL_A | PRINCIPAL_B | None
    frame_indices: List[int] = field(default_factory=list)
    coverage: float = 0.0                 # share of face-bearing frames
    spread: float = 0.0                   # share of the job's time span
    score: float = 0.0
    solo_frame_indices: List[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"cluster_id": self.cluster_id, "role": self.role,
                "n_frames": len(self.frame_indices),
                "coverage": round(self.coverage, 4), "spread": round(self.spread, 4),
                "score": round(self.score, 4),
                "n_solo_frames": len(self.solo_frame_indices)}


@dataclass
class IdentityMap:
    """The job's identity picture. `bride_role` is the ONE swappable field."""
    principals: List[Principal] = field(default_factory=list)
    frame_to_clusters: Dict[int, List[int]] = field(default_factory=dict)
    bride_role: str = PRINCIPAL_A         # which role is the bride; swap flips it
    assignment_confidence: float = 0.0
    assignment_basis: str = "unassigned"

    @property
    def groom_role(self) -> str:
        return PRINCIPAL_B if self.bride_role == PRINCIPAL_A else PRINCIPAL_A

    def role_of(self, cluster_id: int) -> Optional[str]:
        for p in self.principals:
            if p.cluster_id == cluster_id:
                return p.role
        return None

    def clusters_in(self, frame_index: int) -> List[int]:
        return self.frame_to_clusters.get(frame_index, [])

    def principal_roles_in(self, frame_index: int) -> List[str]:
        """Roles of the principals visible in a frame, deduplicated and ordered."""
        roles = []
        for cid in self.clusters_in(frame_index):
            r = self.role_of(cid)
            if r and r not in roles:
                roles.append(r)
        return sorted(roles)

    def swap_principals(self) -> None:
        """Flip bride/groom. Relabelling is a pure re-read of this field, so a caller
        re-runs the label pass only — no clustering, no scoring, no model load."""
        self.bride_role = self.groom_role
        self.assignment_basis = "user_swap"

    def to_dict(self) -> dict:
        return {"principals": [p.to_dict() for p in self.principals],
                "bride_role": self.bride_role, "groom_role": self.groom_role,
                "assignment_confidence": round(float(self.assignment_confidence), 4),
                "assignment_basis": self.assignment_basis}


def _cluster_faces(signals, min_face_area: float = MIN_FACE_AREA):
    """Delegate to the existing job-wide clusterer; fall back to a local agglomerative
    pass only if it is unavailable. Returns {frame_index: [cluster_id, ...]}."""
    try:
        from ..identity import build_person_identities
        # It takes a DICT keyed by frame index and returns {identity_id: PersonIdentity},
        # not a list of either. Passing the signals list straight through raised
        # AttributeError and silently dropped us into the fallback on every job.
        as_dict = {i: sig for i, sig in enumerate(signals or []) if sig is not None}
        people = build_person_identities(as_dict, min_face_area=min_face_area)
        out: Dict[int, List[int]] = {}
        for pid, person in (people or {}).items():
            for fi in (getattr(person, "frame_indices", None) or ()):
                out.setdefault(int(fi), []).append(int(pid))
        if out:
            for v in out.values():
                v.sort()
            return out
    except Exception as e:                                  # pragma: no cover
        log.info("existing identity clusterer unavailable (%s) — local fallback", e)
    return _agglomerative_fallback(signals, min_face_area)


def _agglomerative_fallback(signals, min_face_area: float) -> Dict[int, List[int]]:
    """Cosine agglomerative clustering. Used only when the shared clusterer cannot run.

    sklearn is already a dependency; hdbscan is NOT installed on this machine, which is
    why the spec's "HDBSCAN or agglomerative" resolves to agglomerative here.
    """
    vecs: List[np.ndarray] = []
    owners: List[int] = []
    for fi, sig in enumerate(signals or []):
        for face in (getattr(sig, "faces", None) or []):
            emb = getattr(face, "embedding", None)
            if emb is None or float(getattr(face, "area_frac", 0.0)) < min_face_area:
                continue
            v = np.asarray(emb, dtype=np.float32).ravel()
            n = float(np.linalg.norm(v))
            if n <= 0 or not np.isfinite(n):
                continue
            vecs.append(v / n)
            owners.append(fi)
    if len(vecs) < 2:
        return {owners[0]: [0]} if vecs else {}
    try:
        from sklearn.cluster import AgglomerativeClustering
        labels = AgglomerativeClustering(
            n_clusters=None, distance_threshold=0.55,
            metric="cosine", linkage="average").fit_predict(np.stack(vecs))
    except Exception as e:                                  # pragma: no cover
        log.warning("agglomerative clustering failed (%s) — no identities", e)
        return {}
    out: Dict[int, List[int]] = {}
    for owner, lab in zip(owners, labels):
        out.setdefault(int(owner), [])
        if int(lab) not in out[int(owner)]:
            out[int(owner)].append(int(lab))
    return out


def build_identity_map(signals, frames, min_face_area: float = MIN_FACE_AREA) -> IdentityMap:
    """Cluster identities and rank the two principals. No bride/groom decision here —
    that needs image scoring and lives in `assign_bride_groom`."""
    frame_to_clusters = _cluster_faces(signals, min_face_area)
    imap = IdentityMap(frame_to_clusters=frame_to_clusters)
    if not frame_to_clusters:
        log.info("identity: no face clusters in this job")
        return imap

    epochs = {i: getattr(f, "capture_epoch", None) for i, f in enumerate(frames)}
    known = [e for e in epochs.values() if e is not None]
    span = (max(known) - min(known)) if len(known) >= 2 else 0.0
    n_face_frames = max(1, len(frame_to_clusters))

    by_cluster: Dict[int, List[int]] = {}
    for fi, cids in frame_to_clusters.items():
        for cid in cids:
            by_cluster.setdefault(cid, []).append(fi)

    ranked: List[Principal] = []
    for cid, idxs in by_cluster.items():
        ts = [epochs[i] for i in idxs if epochs.get(i) is not None]
        spread = ((max(ts) - min(ts)) / span) if (span > 0 and len(ts) >= 2) else 0.0
        coverage = len(idxs) / n_face_frames
        solo = [i for i in idxs if len(frame_to_clusters.get(i, [])) == 1]
        ranked.append(Principal(cluster_id=cid, frame_indices=sorted(idxs),
                                coverage=coverage, spread=spread,
                                score=COVERAGE_WEIGHT * coverage + SPREAD_WEIGHT * spread,
                                solo_frame_indices=sorted(solo)))

    ranked.sort(key=lambda p: (-p.score, p.cluster_id))
    for rank, p in enumerate(ranked[:2]):
        p.role = PRINCIPAL_A if rank == 0 else PRINCIPAL_B
    imap.principals = ranked
    log.info("identity: %d clusters, principals %s",
             len(ranked), [p.cluster_id for p in ranked[:2]])
    return imap


def assign_bride_groom(imap: IdentityMap, frames, scorer, taxonomy) -> IdentityMap:
    """Decide which principal is the bride, from attire/context cues on SOLO frames.

    `scorer` is any callable (paths, prompts) -> ndarray[n_paths, n_prompts]; passing it
    in keeps this module free of model loading and makes the decision unit-testable.
    Leaves the default assignment untouched when there is nothing to go on.
    """
    cues = (taxonomy.principal_cues or {})
    a_prompts, b_prompts = cues.get("A") or [], cues.get("B") or []
    principals = [p for p in imap.principals if p.role][:2]
    if not a_prompts or not b_prompts or len(principals) < 2 or scorer is None:
        imap.assignment_basis = "default_unscored"
        return imap

    prompts = list(a_prompts) + list(b_prompts)
    n_a = len(a_prompts)
    margins: Dict[str, float] = {}
    for p in principals:
        paths = [getattr(frames[i], "preview_path", None) for i in p.solo_frame_indices]
        paths = [x for x in paths if x][:24]          # a sample is plenty; keep it cheap
        if not paths:
            continue
        try:
            scores = np.asarray(scorer(paths, prompts), dtype=np.float32)
        except Exception as e:                          # pragma: no cover
            log.warning("principal cue scoring failed (%s)", e)
            continue
        if scores.ndim != 2 or scores.shape[1] != len(prompts):
            continue
        # Positive margin = this identity looks more like cue set A than cue set B.
        margins[p.role] = float(scores[:, :n_a].max(axis=1).mean()
                                - scores[:, n_a:].max(axis=1).mean())

    if len(margins) < 2:
        imap.assignment_basis = "default_no_solo_frames"
        return imap

    ma, mb = margins.get(PRINCIPAL_A, 0.0), margins.get(PRINCIPAL_B, 0.0)
    imap.bride_role = PRINCIPAL_A if ma >= mb else PRINCIPAL_B
    imap.assignment_confidence = abs(ma - mb)
    imap.assignment_basis = "attire_cues"
    log.info("identity: bride=%s (margin A %.3f vs B %.3f)", imap.bride_role, ma, mb)
    return imap
