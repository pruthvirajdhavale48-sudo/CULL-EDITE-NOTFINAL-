"""The blink-reject must not bin obvious keepers — but the burst COUNTS still rule.

Two real failures the photographer reported were WRONG hard-rejects on the eyes-closed gate:
  1. A KISS / cheek-to-cheek hug (7F6A0053) — the kissing subject's eyes are shut ON PURPOSE.
  2. A walking TODDLER smiling at the camera (7F6A0212), Rejected "Eyes closed" because the
     mother bending over him reads "eyes down" on the 5-point landmarks.

Both are fixed at the DEFECT GATE (they should never be rejected for a blink), NOT by
overriding the burst counts: with Keep=2 / Extra=1 / strict the engine still keeps exactly
the best 2 + 1 of each burst and REJECTS the rest, exactly as the settings say. This file
pins both halves so a future change can't reintroduce either failure.
"""
from __future__ import annotations

import numpy as np

from app.culling.classifier import classify
from app.culling.detectors import FaceObs, FrameSignals, _faces_embrace


def face(eyes_open=True, eye=0.9, front=0.9, area=0.1, sharp=0.8, expr=0.7,
         cropped=False, box=(0, 0, 100, 100), pitch=0.0, yaw=0.0):
    return FaceObs(box=box, sharpness=sharp, eyes_open=eyes_open, expression=expr,
                   eye_score=eye, area_frac=area, cropped=cropped, frontality=front,
                   pitch=pitch, yaw=yaw)


def sig(q=0.9, faces=None, sharp=0.5, exposure_ok=True, blink=False, focus=False,
        embrace=False, tone=0.6):
    return FrameSignals(
        quality_score=q, blink_flag=blink, focus_flag=focus, exposure_ok=exposure_ok,
        embedding=np.ones(64, dtype=np.float32), sharp_norm=sharp, tone=tone,
        faces=faces or [], n_faces=len(faces or []), embrace=embrace,
    )


# --------------------------------------------------------------------------- #
# blink gate replicated from analyze_frame — the exact condition that fires "Eyes closed".
# --------------------------------------------------------------------------- #
def _would_blink_reject(faces, eye_shut_t=0.22):
    from app.culling.detectors import MIN_SUBJECT_AREA
    embrace = _faces_embrace(faces)
    if not faces:
        return False
    biggest = max(f.area_frac for f in faces)
    subjects = [f for f in faces if f.area_frac >= max(biggest * 0.5, MIN_SUBJECT_AREA)]
    if not subjects:
        return False
    group_moment = len(faces) >= 3
    subject = max(subjects, key=lambda f: f.area_frac)
    facing = abs(subject.pitch) <= 22.0 and abs(subject.yaw) <= 32.0
    subject_shut = ((not group_moment) and facing
                    and subject.eyes_open is False and subject.eye_score < eye_shut_t)
    if subject_shut:
        rival = any(f is not subject and f.eyes_open
                    and f.area_frac >= 0.8 * subject.area_frac
                    and f.frontality >= subject.frontality + 0.20
                    for f in subjects)
        subject_shut = not rival
    return (not embrace) and subject_shut


# --------------------------------------------------------------------------- #
# 1) the kiss must not blink-reject (embrace)
# --------------------------------------------------------------------------- #
def test_embrace_geometry():
    kissed = face(area=0.12, box=(500, 600, 300, 300))
    kisser = face(area=0.11, box=(720, 560, 300, 300))          # overlaps -> embrace
    assert _faces_embrace([kissed, kisser]) is True
    apart = [face(area=0.06, box=(x, 400, 200, 200)) for x in (100, 500, 900, 1300)]
    assert _faces_embrace(apart) is False                       # a crowd is not an embrace


def test_kiss_is_not_blink_rejected():
    kissed = face(eyes_open=True, eye=0.9, area=0.12, box=(500, 600, 300, 300))
    kisser = face(eyes_open=False, eye=0.03, area=0.11, box=(720, 560, 300, 300))  # shut
    assert _would_blink_reject([kissed, kisser]) is False       # embrace protects it


# --------------------------------------------------------------------------- #
# 2) the toddler must not blink-reject (hero suppresses a "looking down" bystander)
# --------------------------------------------------------------------------- #
def test_toddler_foreground_subject_is_not_blink_rejected():
    # 7F6A0212: the walking child is the SUBJECT (foreground -> largest face) and is open; the
    # mother leaning in behind reads "eyes down". The subject-based rule keeps it.
    toddler = face(eyes_open=True, eye=0.85, front=0.9, area=0.14, box=(700, 900, 340, 340))
    mother = face(eyes_open=False, eye=0.10, front=0.45, area=0.11, box=(400, 150, 300, 300))
    assert _would_blink_reject([toddler, mother]) is False


def test_adult_looking_down_over_child_is_rescued():
    # Even when the leaning adult is the LARGER face, a comparably-large, much-more-frontal open
    # child is the real subject -> rescued, not a blink.
    adult = face(eyes_open=False, eye=0.08, front=0.5, area=0.15, box=(400, 150, 350, 350))
    child = face(eyes_open=True, eye=0.9, front=0.9, area=0.13, box=(700, 900, 330, 330))
    assert _would_blink_reject([adult, child]) is False


def test_group_moment_is_not_blink_rejected():
    # 7F6A0244: a champagne pop — several people, the man looking DOWN at the bottle reads
    # "eyes shut". A 3+ person moment must never be binned for eyes.
    pourer = face(eyes_open=False, eye=0.06, front=0.6, area=0.13, box=(800, 400, 320, 320))
    receiver = face(eyes_open=False, eye=0.10, front=0.5, area=0.11, box=(1300, 450, 280, 280))
    watcher = face(eyes_open=True, eye=0.9, front=0.8, area=0.05, box=(200, 500, 150, 150))
    assert _would_blink_reject([pourer, receiver, watcher]) is False


def test_lone_shut_subject_still_blink_rejects():
    # A single person with eyes convincingly shut IS a real blink defect.
    assert _would_blink_reject([face(eyes_open=False, eye=0.05, front=0.9, area=0.2)]) is True


def test_shut_subject_with_an_open_neighbour_still_rejects():
    # THE REGRESSION FIX: the largest face is shut; a friend beside them is open at the SAME
    # frontality (no big margin) -> NOT a rescue -> the closed-eyes frame is still Rejected.
    # (The old over-broad rule wrongly kept this because *someone* was open + frontal.)
    subject = face(eyes_open=False, eye=0.06, front=0.9, area=0.15, box=(300, 400, 350, 350))
    friend = face(eyes_open=True, eye=0.9, front=0.9, area=0.14, box=(900, 400, 340, 340))
    assert _would_blink_reject([subject, friend]) is True


# --------------------------------------------------------------------------- #
# 3) the burst COUNTS are followed exactly — surplus is Rejected, not parked in Extra.
#    (This is the regression the photographer caught: multi-person bursts had been dumping
#     their surplus into Extra instead of rejecting it.)
# --------------------------------------------------------------------------- #
def _two_people_open():
    return [face(eyes_open=True, eye=0.9, area=0.08, box=(200, 400, 260, 260)),
            face(eyes_open=True, eye=0.9, area=0.08, box=(900, 400, 260, 260))]


def test_couple_burst_keeps_2_extra_1_rejects_the_rest():
    # 10 near-identical couple portraits, everyone's eyes open. Keep 2 / Extra 1 (strict):
    # exactly 2 Selected, 1 Extra, and the OTHER 7 REJECTED — not all shoved into Extra.
    frames = {i: sig(q=0.70 + i * 0.01, faces=_two_people_open()) for i in range(10)}
    res = classify(list(frames), frames, {i: 1 for i in frames},
                   per_group=2, extras_per_group=1, strict=True)
    buckets = [r.bucket for r in res.values()]
    assert buckets.count("Selected") == 2
    assert buckets.count("Extra") == 1
    assert buckets.count("Rejected") == 7


def test_couple_over_the_cap_is_rejected_in_strict():
    # Strict + a tight delivery cap on COUPLE bursts (2 faces -> below the hero-group threshold,
    # so the count rules apply): the exact-count rule REJECTS the overflow once a cluster's
    # Extra slot is full — following the "great shot over the count is still rejected" setting.
    frames, groups = {}, {}
    idx = 0
    for g in range(5):                                    # 5 couple moments, 2 frames each
        for _ in range(2):
            frames[idx] = sig(q=0.70 + idx * 0.001, faces=_two_people_open())
            groups[idx] = g
            idx += 1
    res = classify(list(frames), frames, groups, delivery_cap=3, strict=True,
                   per_group=1, extras_per_group=1)
    buckets = [r.bucket for r in res.values()]
    assert buckets.count("Selected") == 3                 # exact count honoured
    assert "Rejected" in buckets                          # overflow IS rejected in strict


# --------------------------------------------------------------------------- #
# 4) hero GROUP / FAMILY portraits are ALWAYS Selected — never a duplicate/over-count casualty.
# --------------------------------------------------------------------------- #
def _group_open(n=4, looking=True):
    # n people, all eyes open. `looking=False` => a candid where they face each other.
    return [face(eyes_open=True, eye=0.9, front=(0.9 if looking else 0.3),
                 area=0.06, box=(100 + i * 180, 400, 150, 150)) for i in range(n)]


def test_group_burst_is_strict_keep_2_reject_the_rest():
    # THE RULE THE PHOTOGRAPHER WANTS: a burst of 20 near-identical family portraits obeys Strict
    # Keep 2 / Extra 1 EXACTLY — 2 Selected, 1 Extra, 17 Rejected. Group photos are NOT exempt;
    # there is no "keep every group portrait" override any more.
    frames = {i: sig(q=0.50 + i * 0.01, faces=_group_open(4)) for i in range(20)}
    res = classify(list(frames), frames, {i: 1 for i in frames},
                   per_group=2, extras_per_group=1, strict=True)
    buckets = [r.bucket for r in res.values()]
    assert buckets.count("Selected") == 2
    assert buckets.count("Extra") == 1
    assert buckets.count("Rejected") == 17


def test_faceless_frame_does_not_headline_but_is_not_rejected():
    # 7F6A0231: an empty window/curtain, no people. In a people genre it must not headline —
    # it drops to Extra (never Rejected: it may be a genuine detail or a missed-face portrait).
    scene = sig(q=0.95, faces=[])
    res = classify([0], {0: scene}, {0: 0}, per_group=2, extras_per_group=1,
                   headline_faces_only=True)
    assert res[0].bucket == "Extra"
    # ...but in a faceless GENRE (landscape/macro/product) it can still headline.
    res2 = classify([0], {0: scene}, {0: 0}, per_group=2, extras_per_group=1,
                    headline_faces_only=False)
    assert res2[0].bucket == "Selected"


def test_blown_out_frame_does_not_win_best_shot():
    # 7F6A0251: two frames of the same group, EQUAL eyes/looking. One is well exposed, the other
    # blown out (tone == 0). Keep 1 -> the well-exposed frame must be Selected, the blown one not.
    good = sig(q=0.8, faces=_group_open(3, looking=False), tone=0.75)
    blown = sig(q=0.8, faces=_group_open(3, looking=False), tone=0.0)   # highlights destroyed
    res = classify([0, 1], {0: blown, 1: good}, {0: 1, 1: 1}, per_group=1, extras_per_group=1)
    assert res[1].bucket == "Selected"        # the clean exposure wins
    assert res[0].bucket != "Selected"        # the blown frame is not "best shot"




def test_non_strict_cap_demotes_to_extra_not_rejected():
    # Without strict, the exact-number cap demotes overflow keepers to Extra (never Rejected) —
    # the documented behaviour of "Cull to an exact number".
    frames = {i: sig(q=0.5 + i * 0.02, faces=_two_people_open()) for i in range(8)}
    res = classify(list(frames), frames, {i: i for i in frames},   # singletons
                   delivery_cap=3, per_group=2, extras_per_group=1)
    buckets = [r.bucket for r in res.values()]
    assert buckets.count("Selected") == 3
    assert buckets.count("Rejected") == 0                 # cap never rejects in non-strict


def test_looking_down_subject_is_not_blink_rejected():
    # 7F6A0216 / 0212: a lone subject looking DOWN (pitch -29) with eyes reading shut is a
    # candid, not a blink — pose overrides the eye model.
    down = face(eyes_open=False, eye=0.11, front=0.7, area=0.2, pitch=-29.0, yaw=-23.0)
    assert _would_blink_reject([down]) is False


def test_facing_camera_blink_still_rejects():
    # 7F6A0093: facing the lens (pitch 0, yaw 0) with eyes shut IS a real blink.
    facing = face(eyes_open=False, eye=0.08, front=0.9, area=0.2, pitch=0.0, yaw=0.0)
    assert _would_blink_reject([facing]) is True


def test_the_kiss_frame_wins_its_burst():
    # 7F6A0053: an airport cheek-kiss burst. The KISS frame (one face open @0.99, the kisser
    # closed @0.31) must be Selected over the just-before/after HUG frames where both eyes are
    # open. Embrace is detected by proximity; the kiss composition sorts it first.
    def kiss(box_gap, eyes):  # two cheek-to-cheek faces
        return [face(eyes_open=eyes[0] >= 0.4, eye=eyes[0], area=0.10, box=(600, 700, 230, 320)),
                face(eyes_open=eyes[1] >= 0.4, eye=eyes[1], area=0.09, box=(600 + box_gap, 680, 180, 290))]
    frames = {
        0: sig(q=0.8, tone=0.85, faces=kiss(215, (0.99, 0.66))),   # approach
        1: sig(q=0.8, tone=0.82, faces=kiss(215, (0.99, 0.31))),   # THE KISS
        2: sig(q=0.8, tone=0.87, faces=kiss(215, (1.0, 1.0))),     # hug, both open
    }
    # embrace is computed inside analyze_frame; set it as the detector would (proximity):
    from app.culling.detectors import _faces_embrace
    for s in frames.values():
        s.embrace = _faces_embrace(s.faces)
    res = classify(list(frames), frames, {i: 1 for i in frames},
                   per_group=1, extras_per_group=1, strict=True)
    assert res[1].bucket == "Selected"        # the actual kiss wins


# --------------------------------------------------------------------------- #
# 5) a frame with NO CLEAR SUBJECT never headlines (people genre) — SAJ52735 regression.
# --------------------------------------------------------------------------- #
def test_single_small_face_is_a_subject_not_rejected():
    # SBS17889+: a 3/4-body portrait puts the face at ~2-4% of a tall frame but is entirely about
    # that person. A single small face must NOT be treated as "no subject" — rejecting a whole
    # getting-ready series on face SIZE was a regression. It stays Selected (best of its group).
    portrait = sig(q=0.95, faces=[face(area=0.031, box=(900, 900, 90, 90))])
    res = classify([0], {0: portrait}, {0: 0}, per_group=2, extras_per_group=1,
                   headline_faces_only=True)
    assert res[0].bucket == "Selected"


def test_a_couple_however_small_still_headlines():
    # SAJ68597-type: two SMALL faces (a couple far on the beach) are the shot — never demoted
    # by the no-clear-subject rule, no matter how small.
    couple = sig(q=0.9, faces=[face(area=0.017, box=(100, 400, 60, 60)),
                               face(area=0.025, box=(300, 400, 70, 70))])
    res = classify([0], {0: couple}, {0: 0}, per_group=2, extras_per_group=1,
                   headline_faces_only=True)
    assert res[0].bucket == "Selected"


def test_faceless_genre_never_demotes_a_lone_small_face():
    # A faceless genre (landscape/macro/product) passes headline_faces_only=False, so a lone
    # small face is left alone — this rule is people-genre only.
    feet = sig(q=0.95, faces=[face(area=0.031, box=(900, 900, 90, 90))])
    res = classify([0], {0: feet}, {0: 0}, per_group=2, extras_per_group=1,
                   headline_faces_only=False)
    assert res[0].bucket == "Selected"


# --------------------------------------------------------------------------- #
# 6) EXTRA holds ONLY per-burst backups — the exact-count overflow is Rejected, not Extra.
#    (SAJ.. Kyle & Abbhi: Extra 1213 > Selected 737 because overflow + no-subject piled into
#     Extra. The photographer's model: Extra = N backups RELATED to a Selected photo.)
# --------------------------------------------------------------------------- #
def test_exact_count_overflow_is_rejected_not_extra():
    # 20 SINGLETON couple keepers, cap=5, Keep1/Extra1 strict. Exactly 5 Selected; the other 15
    # (no per-burst backup — they're singletons) are REJECTED, NOT parked in Extra.
    frames = {i: sig(q=0.5 + i * 0.02, faces=_two_people_open()) for i in range(20)}
    res = classify(list(frames), frames, {i: i for i in frames},   # each its own group
                   delivery_cap=5, per_group=1, extras_per_group=1, strict=True)
    b = [r.bucket for r in res.values()]
    assert b.count("Selected") == 5
    assert b.count("Extra") == 0          # singletons have no backup -> nothing in Extra
    assert b.count("Rejected") == 15      # overflow rejected, never dumped into Extra


def test_extra_is_only_per_burst_backups_under_cap():
    # 5 bursts of 3 couple frames each, cap=3, Keep1/Extra1 strict. 3 Selected (cap), and Extra
    # holds AT MOST one backup per SELECTED burst — never the over-count overflow.
    frames, groups = {}, {}
    idx = 0
    for g in range(5):
        for _ in range(3):
            frames[idx] = sig(q=0.5 + idx * 0.01, faces=_two_people_open())
            groups[idx] = g
            idx += 1
    res = classify(list(frames), frames, groups, delivery_cap=3,
                   per_group=1, extras_per_group=1, strict=True)
    b = [r.bucket for r in res.values()]
    assert b.count("Selected") == 3
    assert b.count("Extra") <= 3          # at most 1 backup per selected burst, never more
