"""Stage 1 scene classifier + Stage 3 ranking heads — the modular culling backbone.

These pin the two properties that make the architecture honest and extensible:
  1. classification is COARSE and never guesses a fine split it can't see (bride vs groom);
  2. a head scores only on real signals — a 'pending' component omits cleanly and the
     remaining weights re-normalise, so a head never invents a number for dress/skin/etc.
"""
from __future__ import annotations

from app.culling.detectors import FaceObs, FrameSignals
from app.culling.ranking_heads import head_for, score_in_category, _GENERAL, RankingHead
from app.culling.scene import SceneCategory, classify_scene


def _sig(**kw) -> FrameSignals:
    base = dict(quality_score=0.6, blink_flag=False, focus_flag=False)
    base.update(kw)
    return FrameSignals(**base)


def _face(area, sharp=0.7, eyes_open=True, eye_score=0.9, expr=0.7):
    return FaceObs(box=(0, 0, 10, 10), sharpness=sharp, eyes_open=eyes_open,
                   expression=expr, eye_score=eye_score, area_frac=area)


# --- Stage 1: classification ----------------------------------------------------
def test_no_faces_detail_vs_venue():
    assert classify_scene(_sig(n_faces=0, subject_sharpness=0.8, face_prominence=0.0)) \
        == SceneCategory.DETAIL_SHOT
    assert classify_scene(_sig(n_faces=0, subject_sharpness=0.0, face_prominence=0.0)) \
        == SceneCategory.VENUE_WIDE


def test_single_prominent_face_is_a_portrait_proxy():
    s = _sig(n_faces=1, face_prominence=0.2, faces=[_face(0.2)])
    # Un-gendered: it maps to the single-subject portrait proxy, never a fake groom guess.
    assert classify_scene(s) in (SceneCategory.BRIDE_PORTRAIT, SceneCategory.GROOM_PORTRAIT)
    # ...and its head is the single-subject head regardless of which proxy label.
    assert head_for(classify_scene(s)).name in ("bride_portrait", "groom_portrait")


def test_small_single_face_is_candid_not_portrait():
    assert classify_scene(_sig(n_faces=1, face_prominence=0.01, faces=[_face(0.01)])) \
        == SceneCategory.CANDID


def test_two_prominent_faces_is_couple():
    assert classify_scene(_sig(n_faces=2, face_prominence=0.08,
                               faces=[_face(0.08), _face(0.07)])) == SceneCategory.COUPLE_PORTRAIT


def test_group_sizes():
    assert classify_scene(_sig(n_faces=4, face_prominence=0.05)) == SceneCategory.FAMILY_GROUP
    assert classify_scene(_sig(n_faces=12, face_prominence=0.05)) == SceneCategory.LARGE_GROUP


def test_dark_motion_is_creative_not_rejected_as_soft():
    """The reception failure mode: a dark blurry dance frame must route to creative-motion,
    whose head ignores blur — not to a portrait head that would sink it."""
    s = _sig(n_faces=1, tone=0.2, intent="motion", face_prominence=0.2, faces=[_face(0.2)])
    assert classify_scene(s) == SceneCategory.CREATIVE_MOTION
    s3 = _sig(n_faces=5, tone=0.2, intent="dance", face_prominence=0.1)
    assert classify_scene(s3) == SceneCategory.DANCE_FLOOR


def test_never_raises_on_empty():
    assert classify_scene(_sig()) in list(SceneCategory)


# --- Stage 3: ranking heads -----------------------------------------------------
def test_every_category_has_a_head():
    for cat in SceneCategory:
        assert head_for(cat) is not None


def test_reception_head_ignores_sharpness():
    """Two reception frames identical but for sharpness must score the SAME — blur is not
    penalised. (Sharpness isn't a component of the reception head.)"""
    cat = SceneCategory.RECEPTION
    sharp = _sig(sharpness=0.9, subject_sharpness=0.9, tone=0.5, composition=0.5, expression=0.6)
    blurry = _sig(sharpness=0.05, subject_sharpness=0.05, tone=0.5, composition=0.5, expression=0.6)
    assert abs(score_in_category(sharp, cat) - score_in_category(blurry, cat)) < 1e-9


def test_family_head_punishes_a_blink():
    cat = SceneCategory.FAMILY_GROUP
    ok = _sig(n_faces=3, faces=[_face(0.05), _face(0.05), _face(0.05)], composition=0.6, tone=0.6)
    blink = _sig(n_faces=3, blink_flag=True,
                 faces=[_face(0.05), _face(0.05, eyes_open=False, eye_score=0.05)],
                 composition=0.6, tone=0.6)
    assert score_in_category(ok, cat) > score_in_category(blink, cat)


def test_pending_components_renormalise_not_fake():
    """A head that lists a component with no function must omit it, not score it as 0 — so
    the reserved-weight 'pending' signals never drag a real score down."""
    h = RankingHead(name="t", weights={"a": 0.5, "pending": 0.5},
                    components={"a": lambda s: 1.0})       # 'pending' has no function
    # Only 'a' contributes; score is 1.0, not 0.5 (which is what a fake-0 pending would give).
    assert abs(h.score(_sig()) - 1.0) < 1e-9


def test_head_score_is_bounded():
    for cat in SceneCategory:
        v = score_in_category(_sig(n_faces=2, faces=[_face(0.1), _face(0.1)]), cat)
        assert 0.0 <= v <= 1.0


# --- no-cropped-faces (family/group head polish) --------------------------------
def test_cropped_subject_lowers_family_score():
    """A cut-off subject face must lower the family-group score; a cropped background guest
    must not."""
    from app.culling.ranking_heads import _not_cropped

    def face(area, cropped):
        f = _face(area)
        f.cropped = cropped
        return f

    clean = _sig(n_faces=3, faces=[face(0.05, False), face(0.05, False), face(0.05, False)])
    one_cut = _sig(n_faces=3, faces=[face(0.05, True), face(0.05, False), face(0.05, False)])
    bg_guest_cut = _sig(n_faces=3, faces=[face(0.05, False), face(0.05, False), face(0.005, True)])

    assert _not_cropped(clean) == 1.0
    assert _not_cropped(one_cut) < 1.0                 # a subject is cut off
    assert _not_cropped(bg_guest_cut) == 1.0           # only a tiny background face is cut

    from app.culling.ranking_heads import score_in_category
    from app.culling.scene import SceneCategory
    assert score_in_category(one_cut, SceneCategory.FAMILY_GROUP) < \
           score_in_category(clean, SceneCategory.FAMILY_GROUP)


def test_frontal_face_beats_profile_in_portrait():
    """A frontal subject scores higher than a turned-away one in a portrait — lightly, since
    a profile is a valid portrait, not a defect."""
    from app.culling.ranking_heads import score_in_category
    from app.culling.scene import SceneCategory
    front = _face(0.2); front.frontality = 1.0
    prof = _face(0.2); prof.frontality = 0.1
    sf = _sig(n_faces=1, face_prominence=0.2, faces=[front])
    sp = _sig(n_faces=1, face_prominence=0.2, faces=[prof])
    a = score_in_category(sf, SceneCategory.BRIDE_PORTRAIT)
    b = score_in_category(sp, SceneCategory.BRIDE_PORTRAIT)
    assert a > b and (a - b) < 0.15   # higher, but only a light nudge


def test_overlapping_faces_lower_group_spacing():
    """Faces stacked in front of each other (occlusion) score worse on spacing than a clean
    spread — the family/large-group head's last real signal."""
    from app.culling.ranking_heads import _good_spacing

    def at(x, y, w=10, h=10):
        f = _face(0.05)
        f.box = (x, y, w, h)
        return f
    spread = _sig(n_faces=3, faces=[at(0, 0), at(30, 0), at(60, 0)])   # no overlap
    clumped = _sig(n_faces=3, faces=[at(0, 0), at(3, 0), at(6, 0)])    # heavy overlap
    assert _good_spacing(spread) == 1.0
    assert _good_spacing(clumped) < 1.0


def test_gender_splits_bride_and_groom_portrait():
    """A single prominent MALE face -> groom portrait, FEMALE -> bride, unknown -> proxy."""
    def portrait(gender):
        f = _face(0.2); f.gender = gender
        return _sig(n_faces=1, face_prominence=0.2, faces=[f])
    assert classify_scene(portrait("M")) == SceneCategory.GROOM_PORTRAIT
    assert classify_scene(portrait("F")) == SceneCategory.BRIDE_PORTRAIT
    # unknown gender still classifies (to the proxy), never crashes
    assert classify_scene(portrait(None)) in (SceneCategory.BRIDE_PORTRAIT,
                                              SceneCategory.GROOM_PORTRAIT)
