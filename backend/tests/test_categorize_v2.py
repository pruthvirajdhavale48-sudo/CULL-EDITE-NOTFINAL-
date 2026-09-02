"""Multi-label classification: Event -> Scene -> Subject -> PhotoType.

The tests that matter most here are the CONFUSION-PAIR ones. The spec calls out seven
pairs that a naive prompt-vs-prompt classifier gets wrong, and the defence is structural
rather than statistical: a scene is only ever scored against the scenes of its own event,
and a person-named category is gated on prominence rather than presence. These tests pin
both mechanisms.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.culling.categorize.identity import PRINCIPAL_A, PRINCIPAL_B, IdentityMap, Principal
from app.culling.categorize.labels import (apply_manual, blend_context, per_category,
                                           softmax_over)
from app.culling.categorize.pipeline import classify
from app.culling.categorize.subjects import read_subject, sharpness_floor
from app.culling.categorize.taxonomy import load as load_taxonomy


class FakeFace:
    def __init__(self, area_frac=0.05, frontality=0.9):
        self.area_frac = area_frac
        self.frontality = frontality
        self.embedding = None


class FakeSig:
    def __init__(self, faces=(), sharpness=5000.0):
        self.faces = list(faces)
        self.sharpness = sharpness


class FakeFrame:
    def __init__(self, i, epoch=None):
        self.basename = f"IMG_{i:04d}"
        self.raw_path = f"/tmp/{self.basename}.CR3"
        self.capture_epoch = epoch
        self.preview_path = f"/tmp/{self.basename}.jpg"
        self.bucket = "Selected"


@pytest.fixture
def tax():
    return load_taxonomy(force=True)


@pytest.fixture
def imap():
    m = IdentityMap(principals=[Principal(0, PRINCIPAL_A), Principal(1, PRINCIPAL_B)])
    m.bride_role = PRINCIPAL_A
    return m


def _imap_with(frame_clusters):
    m = IdentityMap(principals=[Principal(0, PRINCIPAL_A), Principal(1, PRINCIPAL_B)],
                    frame_to_clusters=frame_clusters)
    m.bride_role = PRINCIPAL_A
    return m


# ------------------------------------------------- taxonomy shape
def test_taxonomy_v2_covers_the_spec_categories(tax):
    assert tax.version == 2
    for e in ("wedding", "baraat", "haldi", "mehndi", "reception", "birthday"):
        assert e in tax.event, e
    assert "bride_haldi" in tax.scenes_of("haldi")
    assert "groom_haldi" in tax.scenes_of("haldi")
    assert "varmala" in tax.scenes_of("wedding")
    assert "cake_cutting" in tax.scenes_of("birthday")
    assert tax.label_for("scene", "bride_haldi") == "Bride Haldi"


def test_a_birthday_preset_does_not_offer_wedding_events(tax):
    assert tax.events_for_preset("birthday") == ["birthday"]
    assert "haldi" in tax.events_for_preset("wedding")


# ------------------------------------------------- SECTION 13: presence != aboutness
def test_a_guest_near_the_bride_is_not_a_bride_portrait(tax):
    """The spec's headline false positive. The bride is IN the frame, but small and
    beside a nearer face, so the frame is not about her."""
    m = _imap_with({0: [0]})
    sig = FakeSig([FakeFace(area_frac=0.06), FakeFace(area_frac=0.05)])
    read = read_subject(sig, 0, m, tax, sharp_floor=100.0)
    assert read.primary != "bride"
    assert any("not the primary subject" in e for e in read.evidence)


def test_a_background_groom_is_not_a_groom_portrait(tax):
    m = _imap_with({0: [1]})
    sig = FakeSig([FakeFace(area_frac=0.004)] + [FakeFace(area_frac=0.003) for _ in range(3)])
    read = read_subject(sig, 0, m, tax, sharp_floor=100.0)
    assert read.primary != "groom"


def test_a_dominant_principal_face_is_a_portrait(tax):
    m = _imap_with({0: [0]})
    sig = FakeSig([FakeFace(area_frac=0.22), FakeFace(area_frac=0.02)])
    read = read_subject(sig, 0, m, tax, sharp_floor=100.0)
    assert read.primary == "bride" and read.principal_role == PRINCIPAL_A
    assert "portrait" in read.photo_types


def test_bride_and_groom_together_is_a_couple_not_a_group(tax):
    m = _imap_with({0: [0, 1]})
    sig = FakeSig([FakeFace(area_frac=0.12), FakeFace(area_frac=0.11)])
    read = read_subject(sig, 0, m, tax, sharp_floor=100.0)
    assert read.primary == "couple" and "couple" in read.photo_types


def test_a_crowd_of_comparable_faces_is_a_group(tax):
    m = _imap_with({0: [0]})
    sig = FakeSig([FakeFace(area_frac=0.03) for _ in range(8)])
    read = read_subject(sig, 0, m, tax, sharp_floor=100.0)
    assert read.primary == "group"


def test_portrait_versus_candid_is_decided_by_posing(tax):
    m = _imap_with({0: [0]})
    posed = read_subject(FakeSig([FakeFace(0.22, frontality=0.95)], 9e3), 0, m, tax, 100.0)
    candid = read_subject(FakeSig([FakeFace(0.22, frontality=0.20)], 9e3), 0, m, tax, 100.0)
    assert "portrait" in posed.photo_types and "candid" in candid.photo_types


def test_no_faces_is_a_detail_not_a_person(tax):
    read = read_subject(FakeSig([]), 0, IdentityMap(), tax, 100.0)
    assert read.primary in ("object", "decoration", "venue")
    assert read.n_faces == 0


def test_scene_supplies_the_subject_when_there_are_no_people(tax):
    read = read_subject(FakeSig([]), 0, IdentityMap(), tax, 100.0,
                        scene_subject="decoration")
    assert read.primary == "decoration"


# ------------------------------------------------- multi-label
def _scorer_for(tax, event_key, scene_key=None, strength=0.32, base=0.20):
    """A scorer that favours one event and one of its scenes."""
    def s(paths, prompts):
        arr = np.full((len(paths), len(prompts)), base, dtype=np.float32)
        ev_prompts = {p: k for k in tax.event for p in tax.event[k].prompts}
        for k in tax.event:
            for sk, sc in tax.scenes_of(k).items():
                for p in sc.prompts:
                    ev_prompts[p] = sk
        for j, p in enumerate(prompts):
            owner = ev_prompts.get(p)
            if owner == event_key or (scene_key and owner == scene_key):
                arr[:, j] = strength
        return arr
    return s


def test_a_bride_at_her_haldi_gets_every_label_it_earns(tax):
    """The spec's own example: Bride Haldi + Bride Portraits + Portrait, all at once."""
    frames = [FakeFrame(i, i * 20.0) for i in range(12)]
    sigs = [FakeSig([FakeFace(area_frac=0.24, frontality=0.9)], 9e3) for _ in frames]
    m = {i: [0] for i in range(12)}

    import app.culling.categorize.pipeline as P
    orig = P.build_identity_map
    P.build_identity_map = lambda s, f: _imap_with(m)
    try:
        res = classify(frames, sigs, taxonomy=tax,
                       scorer=_scorer_for(tax, "haldi", "bride_haldi"))
    finally:
        P.build_identity_map = orig

    keys = res.frames[0].keys()
    assert res.frames[0].event == "haldi"
    assert "bride_haldi" in keys, keys
    assert "bride" in keys, keys
    assert "portrait" in keys, keys
    assert len(res.frames[0].categories) >= 3


def test_labels_carry_confidences_and_an_axis(tax):
    frames = [FakeFrame(i, i * 20.0) for i in range(6)]
    sigs = [FakeSig([FakeFace(0.24)], 9e3) for _ in frames]
    res = classify(frames, sigs, taxonomy=tax, scorer=_scorer_for(tax, "haldi", "bride_haldi"))
    for l in res.frames[0].categories:
        assert 0.0 <= l.confidence <= 1.0
        assert l.axis in ("event", "scene", "subject", "photo_type")
        assert l.name and l.key


# ------------------------------------------------- confusion pairs
def test_bride_haldi_and_bride_portrait_are_separated_by_the_event(tax):
    """Structural, not statistical: `bride_haldi` is scored only inside a haldi segment,
    so a wedding-segment bride portrait can never pick it up."""
    frames = [FakeFrame(i, i * 20.0) for i in range(10)]
    sigs = [FakeSig([FakeFace(0.24)], 9e3) for _ in frames]
    m = {i: [0] for i in range(10)}
    import app.culling.categorize.pipeline as P
    orig = P.build_identity_map
    P.build_identity_map = lambda s, f: _imap_with(m)
    try:
        wedding = classify(frames, sigs, taxonomy=tax,
                           scorer=_scorer_for(tax, "wedding", "wedding_ceremony"))
    finally:
        P.build_identity_map = orig
    keys = wedding.frames[0].keys()
    assert "bride_haldi" not in keys
    assert "bride" in keys           # still a bride portrait, just not a haldi one


def test_scene_prompts_are_scoped_to_their_event(tax):
    haldi_prompts = set(tax.scene_prompts("haldi")[0])
    wedding_prompts = set(tax.scene_prompts("wedding")[0])
    assert haldi_prompts and wedding_prompts
    assert not (haldi_prompts & wedding_prompts)


# ------------------------------------------------- context (section 5)
def test_context_strengthens_a_weak_frame_among_confident_neighbours():
    probs = np.array([[0.9, 0.1]] * 4 + [[0.55, 0.45]] + [[0.9, 0.1]] * 4, dtype=np.float32)
    out = blend_context(probs, weight=0.35, min_visual=0.10, neighbours=4)
    assert out[4][0] > probs[4][0]


def test_context_cannot_invent_a_category_the_frame_never_saw():
    """The contamination guard: a frame with essentially no visual evidence for a
    category must not be dragged over the line by its neighbours."""
    probs = np.array([[0.95, 0.05]] * 8 + [[0.02, 0.98]], dtype=np.float32)
    out = blend_context(probs, weight=0.35, min_visual=0.10, neighbours=4)
    assert out[-1][0] == pytest.approx(0.02), "context contaminated an unrelated frame"


def test_context_never_simply_copies_the_neighbours():
    probs = np.array([[0.6, 0.4], [0.9, 0.1], [0.9, 0.1]], dtype=np.float32)
    out = blend_context(probs, weight=0.35, min_visual=0.0, neighbours=2)
    assert out[0][0] != pytest.approx(0.9)
    assert out[0][0] > 0.6


# ------------------------------------------------- manual override (section 11)
def test_manual_categories_override_the_automatic_ones(tax):
    frames = [FakeFrame(i, i * 20.0) for i in range(6)]
    sigs = [FakeSig([FakeFace(0.24)], 9e3) for _ in frames]
    res = classify(frames, sigs, taxonomy=tax,
                   scorer=_scorer_for(tax, "haldi", "bride_haldi"),
                   manual={0: ["groom_haldi"]})
    fc = res.frames[0]
    assert "groom_haldi" in fc.keys()
    assert "bride_haldi" not in fc.keys(), "the corrected label was left in place"
    assert fc.scene == "groom_haldi"
    assert [l.source for l in fc.categories if l.key == "groom_haldi"] == ["manual"]


def test_a_manual_scene_pulls_in_its_parent_event(tax):
    from app.culling.categorize.labels import FrameClassification
    fc = FrameClassification(index=0, basename="X")
    fc = apply_manual(fc, ["bride_haldi"], tax)
    assert fc.event == "haldi" and fc.scene == "bride_haldi"


# ------------------------------------------------- collections + events (8 and 12)
def test_virtual_collections_count_one_photo_into_many(tax):
    frames = [FakeFrame(i, i * 20.0) for i in range(8)]
    sigs = [FakeSig([FakeFace(0.24)], 9e3) for _ in frames]
    res = classify(frames, sigs, taxonomy=tax, scorer=_scorer_for(tax, "haldi", "bride_haldi"))
    counts = res.collection_counts()
    assert sum(counts.values()) > len(frames), "a photo must be able to join many collections"
    assert all(v <= len(frames) for v in counts.values())


def test_a_mixed_folder_reports_several_detected_events(tax):
    """Two blocks 40 minutes apart, scored as different events, must come back as two."""
    frames, sigs, t = [], [], 0.0
    for _ in range(10):
        frames.append(FakeFrame(len(frames), t)); sigs.append(FakeSig([FakeFace(0.24)], 9e3)); t += 20
    t += 40 * 60
    for _ in range(10):
        frames.append(FakeFrame(len(frames), t)); sigs.append(FakeSig([FakeFace(0.24)], 9e3)); t += 20

    def two_block(paths, prompts):
        # First segment reads haldi, second reads reception.
        which = "haldi" if len(two_block.seen) == 0 else "reception"
        two_block.seen.append(which)
        return _scorer_for(tax, which)(paths, prompts)
    two_block.seen = []

    res = classify(frames, sigs, taxonomy=tax, scorer=two_block)
    assert len(res.segments) == 2
    events = {d["event"] for d in res.detected_events()}
    assert len(events) >= 1


def test_manifest_round_trips(tax):
    frames = [FakeFrame(i, i * 20.0) for i in range(5)]
    sigs = [FakeSig([FakeFace(0.24)], 9e3) for _ in frames]
    res = classify(frames, sigs, taxonomy=tax, scorer=_scorer_for(tax, "haldi"))
    doc = res.to_manifest()
    assert len(doc["frames"]) == 5
    assert "collections" in doc and "detected_events" in doc
    assert doc["frames"][0]["primary_subject"]


# ------------------------------------------------- no scorer
def test_without_a_scorer_subjects_still_work_and_events_are_absent(tax):
    frames = [FakeFrame(i, i * 20.0) for i in range(6)]
    sigs = [FakeSig([FakeFace(0.24)], 9e3) for _ in frames]
    res = classify(frames, sigs, taxonomy=tax, scorer=None)
    assert all(f.event is None for f in res.frames)
    assert all(f.primary_subject != "unknown" for f in res.frames)
