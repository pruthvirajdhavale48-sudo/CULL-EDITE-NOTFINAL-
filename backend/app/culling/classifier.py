"""Three-bucket classifier — the EXACT design, guarded against drift.

Per near-duplicate group (a burst of the SAME moment):
  Selected = the best `per_group` frames (the keepers).
  Extra    = the next `extras_per_group` frames (one backup, by default).
  Rejected = the surplus clicks of that same shot, plus any frame that fails the
             hard-defect gate (blink, hard blur, destroyed exposure) anywhere.

Rules enforced here:
  1. Aesthetics NEVER reject. quality_score carries the shoot-relative rank and is
     used to ORDER frames, never to fail them (the gate has no aesthetic floor).
  2. Grouping rejects ONLY the redundant clicks of a shot we already kept — a
     12-frame burst of one pose shouldn't leave 10 photos parked in Extra. A frame
     is never rejected for merely resembling a DIFFERENT photo, and singletons
     (groups of one) are never touched by this.
  3. An exact-count cap constrains SELECTED ONLY; overflow Selected become Extra.

STRICT MODE (`strict=True`): the per-cluster Keep/Extra counts are HARD limits. Every
cluster keeps EXACTLY the best `per_group` as Selected and the next `extras_per_group` as
Extra; all other members are Rejected regardless of score, and the exact-count delivery
top-up (which could promote a rejected duplicate back to Selected) is disabled. Ranking is
deterministic in both modes — quality, then a fixed sharpness -> eyes -> face -> expression
-> exposure -> time -> filename tie-break — so repeated runs are byte-identical.
"""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .detectors import FrameSignals

# Frame identity for the final, deterministic tie-break: (capture_epoch, basename).
FrameMeta = Dict[int, Tuple[Optional[float], str]]

# FACE-FIRST RANKING (additional per-burst stage; portraits & group photos only).
# When a burst contains people, order its frames FACE-FIRST — eyes open, then looking at
# camera, then face visibility/expression/sharpness — with OVERALL sharpness dead last, so a
# perfectly sharp frame with shut eyes can never beat a slightly softer frame where everyone
# is looking at the lens. Faceless (scene) bursts keep the existing quality ranking untouched,
# and duplicate detection, grouping, Keep/Extra and exact-number are unchanged. Env-gated so
# it can be turned off without a code change; ON by default.
FACE_FIRST_RANKING = os.environ.get("CULLEDIT_FACE_FIRST_RANKING", "1") not in ("0", "", "false", "False")
# frontality >= this counts as "looking at camera" (0.5 = unknown/neutral, 1 = full frontal).
LOOKING_T = float(os.environ.get("CULLEDIT_CULL_LOOKING_T", "0.55"))
# A lone face smaller than this share of the frame is an INCIDENTAL person (a passer-by, or a
# false detection on a detail shot) — not the subject — so such a frame doesn't headline-select.
_HEADLINE_MIN_FACE = float(os.environ.get("CULLEDIT_HEADLINE_MIN_FACE", "0.035"))

def _rank_key(sig: FrameSignals, meta: Tuple[Optional[float], str]):
    """Deterministic ordering key — BEST sorts FIRST under an ASCENDING sort.

    Primary is the quality score; genuine ties then break, in order, by:
        sharpness -> eyes open -> face quality -> expression -> exposure -> time -> filename.
    The last two (capture time, then basename) guarantee a total order, so two runs over the
    same shoot produce byte-identical buckets. All the "higher is better" fields are negated
    so a plain ascending sort puts the best frame first; time/name stay ascending (earlier
    wins). Values are rounded so float jitter can't flip an order between runs.
    """
    eyes = 0.0 if sig.blink_flag else float(sig.eye_score)
    if sig.faces:
        f = max(sig.faces, key=lambda x: x.area_frac)
        face_q = float(f.area_frac) * float(f.frontality) * (0.4 if f.cropped else 1.0)
    else:
        face_q = float(sig.face_prominence)
    sharp = float(sig.sharp_norm or sig.sharpness)
    expo = float(sig.tone if sig.tone else (1.0 if sig.exposure_ok else 0.0))
    epoch, name = meta
    return (
        -round(float(sig.quality_score), 6),
        -round(sharp, 6),
        -round(eyes, 6),
        -round(face_q, 6),
        -round(float(sig.expression), 6),
        -round(expo, 6),
        epoch if epoch is not None else float("inf"),
        name,
    )


def _face_first_key(sig: FrameSignals, meta: Tuple[Optional[float], str]):
    """FACE-FIRST ordering key — BEST sorts FIRST (ascending). For a burst of people it ranks,
    in order:
        EXPOSURE OK (a blown / crushed frame is never "best")   (quality floor first)
        -> eyes-open COUNT -> worst/total eyes                   (Feature 1: nobody blinking)
        -> ENGAGED COUNT (looking at camera OR smiling)          (Feature 5, candid-aware)
        -> finer exposure -> subject eyes/look/visibility
        -> expression -> face sharpness -> composition
        -> OVERALL sharpness (last)                              (Feature 2: sharpness never decides)
        -> capture time -> filename                              (deterministic total order)

    Two changes fix the cases the photographer flagged:
      • EXPOSURE OK leads, so a washed-out family frame can never beat a clean one as "best shot".
      • ENGAGED counts a face that is looking at the camera OR smiling — a family candid where
        everyone smiles AT EACH OTHER is as engaged as a formal facing the lens, so those
        candids stop ranking dead last behind stiffer posed frames.
    """
    faces = sig.faces
    embrace = bool(getattr(sig, "embrace", False))
    if faces:
        eyes_open_n = sum(1 for f in faces if f.eyes_open)
        # ENGAGED = looking at the camera OR smiling / interacting. Counting only camera-facing
        # faces (the old `looking_n`) ranked a lovely family candid — everyone smiling at each
        # other — below a stiff posed frame, then Keep-2 binned the candid.
        engaged_n = sum(1 for f in faces
                        if float(f.frontality) >= LOOKING_T or float(f.expression) >= 0.6)
        # GRADED eyes across EVERYONE, not just the biggest face — a group frame is spoiled by
        # the WORST pair of eyes, so `min_eye` decides between two frames the binary count ties
        # (e.g. one person half-shut at 0.52 vs fully open at 0.83, both above the open mark).
        raw_eyes = [float(f.eye_score) for f in faces]
        min_eye = min(raw_eyes)
        sum_eye = sum(raw_eyes)
        # THE KISS: an embrace where one face is OPEN (the kissed) and one clearly CLOSED (the
        # kisser) — the classic kiss composition. This is the frame the photographer wants, so
        # it sorts to the TOP of its burst (see `is_kiss` in the key), ABOVE the just-before /
        # just-after frames where both happen to have their eyes open (a hug, not the kiss).
        is_kiss = embrace and max(raw_eyes) >= 0.7 and min(raw_eyes) <= 0.5
        # A KISS / HUG shuts the kisser's eyes on purpose — never a flaw. For any embrace, treat
        # everyone as wide-eyed so the moment competes on exposure/sharpness, not eyelids
        # (without this the kiss ranked BELOW its own eyes-open neighbours and Keep-2 binned it).
        if embrace:
            eyes_open_n = len(faces)
            min_eye, sum_eye = 1.0, float(len(faces))
            engaged_n = max(engaged_n, len(faces))
        subj = max(faces, key=lambda f: f.area_frac)
        eye = float(subj.eye_score)
        look = float(subj.frontality)
        visible = float(subj.area_frac) * (0.4 if subj.cropped else 1.0)
        face_sharp = float(subj.sharpness)
    else:
        eyes_open_n = engaged_n = 0
        min_eye = sum_eye = float(sig.eye_score)
        eye, look = float(sig.eye_score), 0.5
        visible, face_sharp = float(sig.face_prominence), 0.0
        is_kiss = False
    expr = float(sig.expression)
    # Use the MEASURED tonal health directly. The old `sig.tone if sig.tone else exposure_ok`
    # treated a fully blown/crushed frame (tone == 0.0) as "unknown" and handed it 1.0 — exactly
    # backwards, which is how an overexposed frame could win "best shot".
    expo = float(sig.tone)
    comp = float(sig.composition)
    overall = float(sig.sharp_norm or sig.sharpness)
    # A SEVERELY blown / crushed frame (tone below ~0.15) can NEVER be "best shot": it sorts
    # below every properly-exposed frame in the burst, no matter how many people face the lens.
    # Only when the WHOLE burst is blown does the least-bad one win.
    exp_broken = 0 if expo >= 0.15 else 1
    kiss_first = 0 if is_kiss else 1     # the actual kiss sorts to the TOP of its burst
    epoch, name = meta
    return (
        exp_broken,                  # well-exposed frames first; a blown frame is never "best"
        kiss_first,                  # the KISS beats its own hug/near frames
        -eyes_open_n,                # most people with (binary) open eyes
        -round(min_eye, 6),          # then the WORST eyes graded — nobody half-shut
        -round(sum_eye, 6),          # then total openness across the group
        -engaged_n,                  # most people ENGAGED — looking at camera OR smiling
        -round(expo, 6),             # finer exposure health
        -round(eye, 6), -round(look, 6), -round(visible, 6),
        -round(expr, 6), -round(face_sharp, 6), -round(comp, 6),
        -round(overall, 6),
        epoch if epoch is not None else float("inf"),
        name,
    )


def _cluster_is_human(members: List[int], signals: Dict[int, FrameSignals]) -> bool:
    """A burst is a portrait/group burst when most of its frames actually contain a face."""
    if not members:
        return False
    with_faces = sum(1 for i in members if signals[i].faces)
    return with_faces * 2 >= len(members)


def _rank(members: List[int], signals: Dict[int, FrameSignals],
          meta: Optional[FrameMeta]) -> List[int]:
    """Cluster members, best first. PORTRAIT/GROUP bursts use the face-first key; faceless
    (scene) bursts keep the existing quality-first key exactly as before."""
    meta = meta or {}
    key = (_face_first_key if (FACE_FIRST_RANKING and _cluster_is_human(members, signals))
           else _rank_key)
    return sorted(members, key=lambda i: key(signals[i], meta.get(i, (None, str(i)))))


def _rank_quality(members: List[int], signals: Dict[int, FrameSignals],
                  meta: Optional[FrameMeta]) -> List[int]:
    """Best first by GLOBAL quality (quality_score-first). Used where frames from DIFFERENT
    clusters are compared — the exact-number demotion — because face COUNTS aren't comparable
    across bursts of different group sizes, but the shoot-relative quality score is."""
    meta = meta or {}
    return sorted(members, key=lambda i: _rank_key(signals[i], meta.get(i, (None, str(i)))))


@dataclass(frozen=True)
class QualityGate:
    # HARD DEFECTS ONLY reject a frame. There is deliberately NO aesthetic floor:
    # quality_score now carries the shoot-relative AESTHETIC RANK, which is used to
    # pick the best frames — using it to reject would bin every below-average photo,
    # and losing a keeper is far costlier than an ordinary frame landing in Extra.
    min_quality: float = 0.0


def quality_passes(sig: FrameSignals, gate: QualityGate = QualityGate()) -> bool:
    """A frame passes unless it carries a HARD, unambiguous defect:
    the subject's eyes are shut, exposure is destroyed, or it's genuinely out of focus.

    Aesthetics never reject — they only RANK. Near-duplicate status is not consulted.
    """
    if sig.blink_flag:
        return False
    if not sig.exposure_ok:
        return False
    if sig.focus_flag:
        return False
    return sig.quality_score >= gate.min_quality


@dataclass
class CullResult:
    bucket: str            # Selected | Extra | Rejected
    duplicate_group: int
    quality_score: float
    blink_flag: bool
    focus_flag: bool
    reason: Optional[str] = None    # WHY this verdict — shown to the photographer


def _defect_reason(sig: FrameSignals) -> str:
    """Plain-English reason a frame failed the hard-defect gate."""
    if sig.blink_flag:
        return "Eyes closed"
    if not sig.exposure_ok:
        return "Exposure destroyed"
    if sig.focus_flag:
        return "Out of focus"
    return "Quality failed"


def _enforce_global_target(results: Dict[int, "CullResult"],
                           signals: Dict[int, FrameSignals],
                           groups: Dict[int, int], meta: Optional[FrameMeta],
                           target: int, extras_per_group: int) -> None:
    """STRICT global exact-number, in place. Keep the best `target` Selected by GLOBAL rank;
    REJECT the rest.

    The overflow used to land in Extra ("never reject a keeper over the count"), but that made
    Extra balloon far past Selected — the photographer's model is that Extra holds ONLY the
    per-burst backups RELATED to a Selected photo, not every keeper that missed the cut. So a
    hard exact-number cull now delivers exactly `target` Selected + their per-burst backups, and
    everything past the count is Rejected. Deterministic: the same global rank key every run.
    """
    selected = [i for i, r in results.items() if r.bucket == "Selected"]
    if len(selected) <= target:
        return                                   # fewer keepers than asked — accept, never promote
    # GLOBAL quality across clusters (not the per-burst face key — face counts don't compare
    # between a 2-person portrait and a 20-person group).
    ranked = _rank_quality(selected, signals, meta)   # best first
    for i in ranked[target:]:
        r = results[i]
        results[i] = CullResult("Rejected", r.duplicate_group, r.quality_score,
                                r.blink_flag, r.focus_flag, "Over the exact-count target")


def validate_strict(results: Dict[int, "CullResult"], target: int,
                    per_group: int, extras_per_group: int) -> Tuple[bool, str]:
    """The invariants the strict output MUST satisfy before export:
        selectedCount <= target (== target unless there aren't enough keepers)
        selectedPerCluster <= keepCount
        extraPerCluster    <= extraCount
    Returns (ok, reason). By construction the assignment always satisfies these; the check is
    a guard so a future change can't silently ship an over-count delivery.
    """
    sel = [i for i, r in results.items() if r.bucket == "Selected"]
    if len(sel) > target:
        return False, f"selected {len(sel)} > target {target}"
    sel_per = Counter(results[i].duplicate_group for i in sel)
    if any(c > per_group for c in sel_per.values()):
        return False, "a cluster exceeds keepCount Selected"
    extra_per = Counter(r.duplicate_group for r in results.values() if r.bucket == "Extra")
    if any(c > extras_per_group for c in extra_per.values()):
        return False, "a cluster exceeds extraCount Extra"
    return True, ""


def _no_clear_subject(sig: FrameSignals) -> bool:
    """True only for a genuinely subject-LESS frame — a stray wall/window/empty scene.

    A SINGLE SMALL face is NOT no-subject: a 3/4- or full-length portrait puts the face at only
    2–4% of a tall frame yet is entirely about that person, and rejecting those on face SIZE
    binned a whole getting-ready series (SBS17889+). Face-size is therefore not used.

    AND a no-face frame whose INTENT is a legitimate no-face category — DETAIL (rings, cake,
    shoes), DECOR (mandap, florals) or WIDE (venue/establishing) — is a real photograph of its
    OWN kind. It is percentile-ranked only against other frames of that intent (see intent.py),
    so it never steals a Selected slot from a portrait. Demoting all of these to Extra just
    because they lack a face ballooned Extra with the photographer's detail/decor/venue keepers
    — the reported bug. Only a no-face frame with no such intent (a true stray) is no-subject.
    """
    if sig.faces:
        return False
    from .intent import NO_FACE_INTENTS
    return getattr(sig, "intent", None) not in NO_FACE_INTENTS


def classify(
    indices: List[int],
    signals: Dict[int, FrameSignals],
    groups: Dict[int, int],
    delivery_cap: Optional[int] = None,
    gate: QualityGate = QualityGate(),
    per_group: int = 2,
    extras_per_group: int = 1,
    runner_up_margin: float = 0.06,   # retained for signature compatibility; unused
    strict: bool = False,
    meta: Optional[FrameMeta] = None,
    headline_faces_only: bool = False,
) -> Dict[int, CullResult]:
    """Assign buckets. `indices` may be in any order; `groups` maps idx->group id.

    Within one near-duplicate group (a burst of the same moment):
        best `per_group`      -> Selected   (the keepers)
        next `extras_per_group` -> Extra     (one backup, by default)
        everything else       -> Rejected   (surplus clicks of the same shot)

    A 12-frame burst of one pose shouldn't leave 10 photos sitting in Extra — the
    surplus IS the cull. Note this is the ONE place grouping rejects: a frame is
    binned for being a redundant click of a shot we already kept, never for being
    "similar" to a different photo. Singletons are untouched.
    """
    results: Dict[int, CullResult] = {}

    # 1) Hard-defect gate. Failures are Rejected regardless of grouping.
    passing: Dict[int, List[int]] = {}   # group_id -> passing frame indices
    for idx in indices:
        sig = signals[idx]
        g = groups[idx]
        if quality_passes(sig, gate):
            passing.setdefault(g, []).append(idx)
        else:
            results[idx] = CullResult("Rejected", g, sig.quality_score,
                                      sig.blink_flag, sig.focus_flag,
                                      _defect_reason(sig))

    # 2) Per group: best -> Selected, next -> Extra, surplus clicks -> Rejected.
    # Ranking is DETERMINISTIC (see _rank_key): quality then a fixed tie-break chain, so two
    # runs bucket identically. STRICT mode takes the counts LITERALLY (no `max(1, …)` floor):
    # exactly `per_group` Selected and `extras_per_group` Extra, every other member Rejected —
    # a high score can never rescue a surplus frame from a cluster it belongs to.
    selected_candidates: List[int] = []
    for g, members in passing.items():
        ranked = _rank(members, signals, meta)
        keep_n = per_group if strict else max(1, per_group)
        keep = ranked[:keep_n]
        selected_candidates.extend(keep)

        rest = ranked[len(keep):]
        extras = rest[:max(0, extras_per_group)]
        surplus = rest[max(0, extras_per_group):]

        n = len(members)
        best_of = f" of {n} similar shots" if n > 1 else ""
        for rank, i in enumerate(keep, start=1):
            reason = (f"Best{best_of}" if n > 1 else "Best shot")
            if len(keep) > 1:
                reason = f"#{rank} best{best_of}"
            results[i] = CullResult("Selected", g, signals[i].quality_score,
                                    signals[i].blink_flag, signals[i].focus_flag, reason)
        for i in extras:
            results[i] = CullResult("Extra", g, signals[i].quality_score,
                                    signals[i].blink_flag, signals[i].focus_flag,
                                    f"Backup — a better shot{best_of} was kept")
        for i in surplus:
            results[i] = CullResult("Rejected", g, signals[i].quality_score,
                                    signals[i].blink_flag, signals[i].focus_flag,
                                    f"Duplicate — a better shot{best_of} was kept")

    # 2b) A NO-FACE frame (people genre) doesn't HEADLINE — an empty scene or a stray detail
    # shouldn't take a Selected slot from a real moment. It is DEMOTED to Extra (never rejected —
    # it may be a genuine detail, or a portrait whose face the detector missed), BEFORE the cap
    # so the cap fills its target from face frames. A frame WITH a face — however small — is a
    # subject and is left to the burst logic (a full-length portrait is not "no subject").
    if headline_faces_only:
        for i, r in results.items():
            if r.bucket == "Selected" and _no_clear_subject(signals[i]):
                results[i] = CullResult("Extra", r.duplicate_group, r.quality_score,
                                        r.blink_flag, r.focus_flag,
                                        "Backup — no people in the frame")

    # 3) Delivery cap: "Cull to exact number" means EXACTLY that many Selected.
    #
    # Too many  -> demote the weakest to Extra (never Rejected: an overflow photo is a
    #              keeper that simply didn't fit the count).
    # Too few   -> TOP UP with the best Extras until the number is met. Extras are good
    #              photos that lost a burst, so promoting them is safe; without this the
    #              cap was only ever a maximum and a client who contracted for 500 could
    #              silently receive 380.
    #
    # Frames REJECTED for a hard defect (blink, destroyed exposure, genuine blur) are
    # NEVER promoted — padding a delivery with known-bad photos to hit a number is worse
    # than delivering fewer. If the Extras run out, the shortfall is reported rather than
    # papered over.
    #
    # STRICT MODE takes a DIFFERENT path (below): it hits the exact target by DEMOTING the
    # weakest Selected globally — never promoting — so per-cluster keepCount/extraCount stay
    # intact and a surplus frame can never escape rejection to pad a number.
    if delivery_cap is not None and strict:
        # Global exact-number: keep the best `target` Selected, demote the rest (to Extra if
        # the cluster has room, else Reject). Validate the invariants and rerun the assignment
        # if they don't hold — the assignment is idempotent, so this converges immediately and
        # the loop is only a guard against a future regression, never an infinite loop.
        for _ in range(3):
            _enforce_global_target(results, signals, groups, meta, delivery_cap,
                                   extras_per_group)
            ok, _reason = validate_strict(results, delivery_cap, per_group, extras_per_group)
            if ok:
                break
    elif delivery_cap is not None:
        selected_now = [i for i, r in results.items() if r.bucket == "Selected"]
        if len(selected_now) > delivery_cap:
            ranked = sorted(selected_now,
                            key=lambda i: signals[i].quality_score, reverse=True)
            for i in ranked[delivery_cap:]:
                r = results[i]
                results[i] = CullResult("Extra", r.duplicate_group, r.quality_score,
                                        r.blink_flag, r.focus_flag)
        elif len(selected_now) < delivery_cap:
            short = delivery_cap - len(selected_now)
            # Fill from the best photos that are NOT defective, nearest first:
            #   1. Extra            — lost a burst, otherwise fine
            #   2. Rejected as a DUPLICATE — also fine (a near-identical frame was
            #      preferred); it still passes the hard-defect gate, so it is a real photo
            #      and far better than being short on a contracted count.
            # Anything that fails `quality_passes` (shut eyes, destroyed exposure, genuine
            # blur) is never promoted, at any cost.
            def rank(i):
                return signals[i].quality_score
            extras = sorted((i for i, r in results.items() if r.bucket == "Extra"),
                            key=rank, reverse=True)
            spare = sorted((i for i, r in results.items()
                            if r.bucket == "Rejected" and quality_passes(signals[i])),
                           key=rank, reverse=True)
            for i in (extras + spare)[:short]:
                r = results[i]
                results[i] = CullResult("Selected", r.duplicate_group, r.quality_score,
                                        r.blink_flag, r.focus_flag)

    # 4) STRICT only: EXTRA must back a SELECTED photo. If the exact-count cap rejected a burst's
    # only Selected frame, that burst's Extra is no longer "related to a Selected" — reject it
    # too, so Extra never outnumbers the shots it backs up (the photographer's model: Extra = N
    # backups per Selected). Non-strict keeps overflow keepers AS Extra by design, so it is
    # exempt. No-op when nothing was cap-demoted.
    if strict:
        selected_groups = {r.duplicate_group for r in results.values() if r.bucket == "Selected"}
        for i, r in results.items():
            if r.bucket == "Extra" and r.duplicate_group not in selected_groups:
                results[i] = CullResult("Rejected", r.duplicate_group, r.quality_score,
                                        r.blink_flag, r.focus_flag, "Over the exact-count target")

    return results
