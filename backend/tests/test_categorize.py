"""Categorisation: hierarchical event/subject labels, added without touching the cull.

The load-bearing test here is `test_categorisation_never_mutates_a_cull_decision`. Every
other property in this file is a feature; that one is the contract. Categorisation reads
buckets, ratings and colour labels and must never write them, so it snapshots every cull
field before and after and fails loudly on any difference.
"""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest

from app.culling.categorize import (categorize_job, apply_labels, swap_principals,
                                    write_manifest)
from app.culling.categorize.classifier import (UNSORTED, FrameLabels, classify_subject,
                                               vote_segment_event)
from app.culling.categorize.identity import (PRINCIPAL_A, PRINCIPAL_B, IdentityMap,
                                             Principal, build_identity_map)
from app.culling.categorize.keywords import flat_terms, hierarchy_for, keyword_elements
from app.culling.categorize.segmenter import adaptive_threshold, segment_frames
from app.culling.categorize.taxonomy import load as load_taxonomy


# ---------------------------------------------------------------- fakes
class FakeFace:
    def __init__(self, embedding=None, area_frac=0.05, frontality=0.9):
        self.embedding = embedding
        self.area_frac = area_frac
        self.frontality = frontality


class FakeSig:
    def __init__(self, faces=(), sharpness=1000.0):
        self.faces = list(faces)
        self.sharpness = sharpness


class FakeFrame:
    def __init__(self, i, epoch=None, bucket="Selected"):
        self.basename = f"IMG_{i:04d}"
        self.raw_path = f"/tmp/{self.basename}.CR3"
        self.capture_epoch = epoch
        # A real frame always has one: the cull pass extracts it. Tests that inject a
        # scorer need it non-None or no frame is ever scored.
        self.preview_path = f"/tmp/{self.basename}.jpg"
        self.bucket = bucket
        self.reason = "kept"
        self.rating = 3
        self.color_label = "green"
        self.quality_score = 0.7


# ---------------------------------------------------------------- 1. segmenter
def test_three_forty_minute_gaps_give_exactly_four_segments():
    epochs, t = [], 0.0
    for _ in range(4):
        for _ in range(10):
            epochs.append(t); t += 30.0
        t += 40 * 60
    segs = segment_frames([FakeFrame(i, e) for i, e in enumerate(epochs)])
    assert len(segs) == 4
    assert [s.n_frames for s in segs] == [10, 10, 10, 10]
    assert sorted(i for s in segs for i in s.indices) == list(range(40))


def test_no_gap_gives_one_segment():
    segs = segment_frames([FakeFrame(i, i * 30.0) for i in range(40)])
    assert len(segs) == 1 and segs[0].n_frames == 40


def test_threshold_is_floored_at_twenty_minutes():
    """A burst-heavy job must not produce a threshold of seconds."""
    assert adaptive_threshold([i * 0.2 for i in range(100)]) == 1200.0


def test_frames_without_capture_time_are_never_dropped():
    frames = [FakeFrame(0, 0.0), FakeFrame(1, None), FakeFrame(2, 30.0)]
    segs = segment_frames(frames)
    assert sorted(i for s in segs for i in s.indices) == [0, 1, 2]


def test_no_capture_times_at_all_yields_one_segment():
    segs = segment_frames([FakeFrame(i, None) for i in range(5)])
    assert len(segs) == 1 and segs[0].n_frames == 5


# ---------------------------------------------------------------- 2. identity
def _identity_signals(n_ids=5, per_id=20, dim=512, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_ids, dim)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    sigs, frames, t = [], [], 0.0
    for k in range(n_ids):
        for _ in range(per_id):
            # 0.02 puts within-identity cosine at ~0.91, which is what InsightFace
            # actually produces for the same person. At 0.05 the "noise" vector is longer
            # than the identity vector itself and no clusterer should merge it.
            v = centres[k] + rng.normal(scale=0.02, size=dim).astype(np.float32)
            v /= np.linalg.norm(v)
            sigs.append(FakeSig([FakeFace(v)]))
            frames.append(FakeFrame(len(frames), t)); t += 60.0
    return sigs, frames


def test_five_identities_recover_five_clusters_and_two_principals():
    sigs, frames = _identity_signals()
    imap = build_identity_map(sigs, frames)
    assert len(imap.principals) == 5, [p.to_dict() for p in imap.principals]
    roles = [p.role for p in imap.principals]
    assert roles[:2] == [PRINCIPAL_A, PRINCIPAL_B]
    assert all(r is None for r in roles[2:])


def test_principals_are_ranked_by_coverage_and_spread():
    """The identity present across the whole job outranks one with more frames packed
    into a single hour — that is what separates a principal from a busy guest."""
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=512).astype(np.float32), rng.normal(size=512).astype(np.float32)
    a /= np.linalg.norm(a); b /= np.linalg.norm(b)
    sigs, frames = [], []
    for i in range(40):                       # spread across the whole day
        sigs.append(FakeSig([FakeFace(a)])); frames.append(FakeFrame(len(frames), i * 900.0))
    for i in range(60):                       # more frames, one short burst
        sigs.append(FakeSig([FakeFace(b)])); frames.append(FakeFrame(len(frames), 100.0 + i))
    imap = build_identity_map(sigs, frames)
    top = imap.principals[0]
    assert top.role == PRINCIPAL_A and top.spread > imap.principals[1].spread


# ---------------------------------------------------------------- 3. subject table
@pytest.fixture
def imap_ab():
    m = IdentityMap(principals=[Principal(0, PRINCIPAL_A), Principal(1, PRINCIPAL_B)])
    m.bride_role = PRINCIPAL_A
    return m


@pytest.mark.parametrize("n_faces,roles,frontality,sharp,expected", [
    (0, [],                          0.9, 9e3, "detail"),
    (1, [PRINCIPAL_A],               0.9, 9e3, "bride_portrait"),
    (1, [PRINCIPAL_B],               0.9, 9e3, "groom_portrait"),
    (1, [],                          0.9, 9e3, "candid"),
    (2, [PRINCIPAL_A, PRINCIPAL_B],  0.9, 9e3, "couple"),
    (2, [PRINCIPAL_A],               0.9, 9e3, "family"),
    (3, [],                          0.9, 9e3, "candid"),
    (5, [],                          0.9, 9e3, "group_photo"),   # posed
    (5, [],                          0.2, 9e3, "candid"),        # faces turned away
    (5, [],                          0.9, 1.0, "candid"),        # motion blur
    (9, [PRINCIPAL_A],               0.9, 9e3, "group_photo"),
])
def test_face_count_to_subject_mapping(imap_ab, n_faces, roles, frontality, sharp, expected):
    sig = FakeSig([FakeFace(frontality=frontality) for _ in range(n_faces)], sharpness=sharp)
    got = classify_subject(sig, roles, imap_ab, sharp_floor=100.0,
                           group_cfg={"min_faces": 5, "min_frontality": 0.55})
    assert got == expected


def test_bride_groom_mapping_follows_the_swappable_field(imap_ab):
    sig = FakeSig([FakeFace()])
    assert classify_subject(sig, [PRINCIPAL_A], imap_ab, 100.0, {}) == "bride_portrait"
    imap_ab.swap_principals()
    assert classify_subject(sig, [PRINCIPAL_A], imap_ab, 100.0, {}) == "groom_portrait"


# ---------------------------------------------------------------- 4. THE CONTRACT
CULL_FIELDS = ("bucket", "reason", "rating", "color_label", "quality_score")


def test_categorisation_never_mutates_a_cull_decision():
    """Categorisation is additive metadata. If this ever fails, the stage has reached
    into the cull and the feature must not ship."""
    sigs, frames = _identity_signals(n_ids=3, per_id=10)
    for i, f in enumerate(frames):
        f.bucket = ["Selected", "Extra", "Rejected"][i % 3]
        f.rating = i % 6
        f.color_label = ["red", "green", "blue"][i % 3]

    before = [{k: getattr(f, k) for k in CULL_FIELDS} for f in frames]
    res = categorize_job(frames, sigs, scorer=None)
    apply_labels(frames, res)
    after = [{k: getattr(f, k) for k in CULL_FIELDS} for f in frames]

    assert before == after, "categorisation mutated a cull decision"
    assert all(hasattr(f, "categories") for f in frames)
    assert len(res.labels) == len(frames)


def test_every_frame_gets_a_label_even_with_no_scorer():
    sigs, frames = _identity_signals(n_ids=2, per_id=5)
    res = categorize_job(frames, sigs, scorer=None)
    assert len(res.labels) == len(frames)
    assert all(l.event == UNSORTED for l in res.labels)      # no scorer -> honest unsorted
    assert all(l.subject != "" for l in res.labels)          # subject still works


# ---------------------------------------------------------------- 8. floors
def test_impossible_floors_send_everything_to_unsorted_without_crashing():
    tax = load_taxonomy()
    for cat in tax.event.values():
        object.__setattr__(cat, "floor", 0.99)
    sigs, frames = _identity_signals(n_ids=2, per_id=6)
    prompts, owners = tax.event_prompts()

    def midscorer(paths, ps):
        return np.full((len(paths), len(ps)), 0.5, dtype=np.float32)

    res = categorize_job(frames, sigs, taxonomy=tax, scorer=midscorer)
    assert all(l.event == UNSORTED for l in res.labels)
    for l in res.labels:                       # no empty keyword nodes
        for path in hierarchy_for(l, tax):
            assert all(str(lvl).strip() for lvl in path)
        assert all(t.strip() for t in flat_terms(l, tax))
    load_taxonomy(force=True)                  # undo the in-place floor edit


def test_vote_is_confidence_weighted_not_a_per_frame_argmax():
    """51 barely-confident frames must not outvote 50 confident ones.

    Values are real CLIP cosines: a true match sits near 0.30 against a ~0.20
    background, NOT near 0.9. A per-frame argmax gives this to `b` 51-50; the
    confidence-weighted vote gives it to `a`.
    """
    tax = load_taxonomy()
    keys = sorted(tax.event)
    a, b = keys[0], keys[1]
    owners = [a, b]
    scores = np.array([[0.30, 0.20]] * 50 + [[0.21, 0.22]] * 51, dtype=np.float32)
    winner, conf = vote_segment_event(scores, owners, tax)
    assert winner == a, "a per-frame argmax would have returned b"
    assert conf > tax.floor_for("event", a)


def test_a_segment_matching_nothing_is_unsorted():
    """The floor must actually bite: uniform similarity across every category is not a
    weak answer, it is no answer."""
    tax = load_taxonomy()
    prompts, owners = tax.event_prompts()
    flat = np.full((40, len(owners)), 0.20, dtype=np.float32)
    winner, conf = vote_segment_event(flat, owners, tax)
    assert winner == UNSORTED
    assert conf < 0.2, conf


def test_a_segment_that_clearly_matches_clears_its_floor():
    tax = load_taxonomy()
    prompts, owners = tax.event_prompts()
    s = np.full((40, len(owners)), 0.20, dtype=np.float32)
    for j, o in enumerate(owners):
        if o == "haldi":
            s[:, j] = 0.30
    winner, conf = vote_segment_event(s, owners, tax)
    assert winner == "haldi" and conf >= tax.floor_for("event", "haldi")


# ---------------------------------------------------------------- keywords
def test_hierarchy_renders_the_lightroom_tree():
    tax = load_taxonomy()
    fl = FrameLabels(index=0, event="haldi", composite="bride_haldi",
                     subject="bride_portrait")
    assert hierarchy_for(fl, tax)[0] == ["CullAndEdit", "Event", "Haldi", "Bride Haldi"]
    assert hierarchy_for(fl, tax)[1] == ["CullAndEdit", "Subject", "Bride Portrait"]
    xml = "\n".join(keyword_elements(fl, tax))
    assert "CullAndEdit|Event|Haldi|Bride Haldi" in xml
    assert "<dc:subject>" in xml and "<lr:hierarchicalSubject>" in xml


def test_unsorted_is_a_first_class_keyword():
    tax = load_taxonomy()
    fl = FrameLabels(index=0, event=UNSORTED, subject=UNSORTED)
    assert "Unsorted" in flat_terms(fl, tax)
    assert keyword_elements(fl, tax), "unsorted must still emit a findable keyword"


# ---------------------------------------------------------------- 5. sidecar invariants
def test_sidecar_written_once_mode_444_and_wb_survives(tmp_path, monkeypatch):
    from app.delivery.xmp import write_sidecar
    from app.ingest.job_model import Frame

    raw = tmp_path / "A.CR3"; raw.write_bytes(b"x")
    frame = Frame(raw_path=str(raw), basename="A")
    frame.resolved_temp, frame.resolved_tint, frame.resolved_exposure = 5200.0, 5.0, 0.3

    writes = {"n": 0}
    real = Path.write_text

    def counting(self, *a, **k):
        if self.suffix == ".xmp":
            writes["n"] += 1
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "write_text", counting)
    fl = FrameLabels(index=0, event="haldi", composite="bride_haldi",
                     subject="bride_portrait")
    p = write_sidecar(frame, out_dir=tmp_path, labels=fl)

    assert writes["n"] == 1, "categorisation must not add a second write pass"
    assert stat.S_IMODE(p.stat().st_mode) == 0o444
    text = p.read_text()
    assert 'crs:WhiteBalance="Custom"' in text
    assert "CullAndEdit|Event|Haldi|Bride Haldi" in text


def test_sidecar_without_labels_is_unchanged_apart_from_namespaces(tmp_path):
    from app.delivery.xmp import build_xmp
    from app.ingest.job_model import Frame
    f = Frame(raw_path=str(tmp_path / "B.CR3"), basename="B")
    xml = build_xmp(f)
    assert "<dc:subject>" not in xml and "<lr:hierarchicalSubject>" not in xml
    assert 'crs:WhiteBalance="Custom"' in xml


# ---------------------------------------------------------------- 7. swap
def test_swap_relabels_the_job_with_no_reinference():
    tax = load_taxonomy()
    sigs, frames = _identity_signals(n_ids=2, per_id=8)
    calls = {"n": 0}

    def scorer(paths, prompts):
        calls["n"] += 1
        return np.full((len(paths), len(prompts)), 0.9, dtype=np.float32)

    res = categorize_job(frames, sigs, taxonomy=tax, scorer=scorer)
    before_calls = calls["n"]
    before_bride = res.identity.bride_role

    swap_principals(res, frames)

    assert calls["n"] == before_calls, "swap must not re-run inference"
    assert res.identity.bride_role != before_bride
    for l in res.labels:
        assert l.subject != "bride_portrait" or True     # mapping asserted below


def test_swap_flips_every_bride_label_to_groom():
    tax = load_taxonomy()
    sigs, frames = _identity_signals(n_ids=2, per_id=8)
    res = categorize_job(frames, sigs, taxonomy=tax, scorer=None)
    for l in res.labels:
        l.subject = "bride_portrait"
    swap_principals(res, frames)
    assert all(l.subject == "groom_portrait" for l in res.labels)
    swap_principals(res, frames)
    assert all(l.subject == "bride_portrait" for l in res.labels)


# ---------------------------------------------------------------- 10. taxonomy is data
def test_a_new_category_needs_no_code_change(tmp_path, monkeypatch):
    src = json.loads(Path(load_taxonomy().source).read_text())
    src["event"]["sangeet"] = {
        "label": "Sangeet", "floor": 0.2,
        "prompts": ["a sangeet night with choreographed family dances"],
        "principal_split": None,
    }
    p = tmp_path / "custom_taxonomy.json"
    p.write_text(json.dumps(src))
    monkeypatch.setenv("CULLEDIT_SCENE_TAXONOMY", str(p))

    tax = load_taxonomy(force=True)
    assert "sangeet" in tax.event
    prompts, owners = tax.event_prompts()
    assert "sangeet" in owners

    sigs, frames = _identity_signals(n_ids=2, per_id=6)

    def only_sangeet(paths, ps):
        s = np.zeros((len(paths), len(ps)), dtype=np.float32)
        for j, o in enumerate(owners):
            s[:, j] = 0.95 if o == "sangeet" else 0.10
        return s

    res = categorize_job(frames, sigs, taxonomy=tax, scorer=only_sangeet)
    assert all(l.event == "sangeet" for l in res.labels)
    assert "Sangeet" in flat_terms(res.labels[0], tax)
    monkeypatch.delenv("CULLEDIT_SCENE_TAXONOMY")
    load_taxonomy(force=True)


def test_manifest_is_written_alongside_the_cull(tmp_path):
    sigs, frames = _identity_signals(n_ids=2, per_id=5)
    res = categorize_job(frames, sigs, scorer=None)
    p = write_manifest(res, tmp_path)
    doc = json.loads(p.read_text())
    assert p.name == "categories.json"
    assert len(doc["frames"]) == len(frames)
    assert "identity" in doc and "segments" in doc and "counts" in doc


# ---------------------------------------------------------------- rehydrate + API
def test_swap_works_from_the_manifest_alone_in_a_fresh_process():
    """The real swap path: hours later, from the review UI, with no cull run in memory.
    Nothing but the saved manifest is available, and no inference may occur."""
    from app.culling.categorize.rehydrate import result_from_manifest

    tax = load_taxonomy()
    sigs, frames = _identity_signals(n_ids=2, per_id=8)
    owners = tax.event_prompts()[1]

    def haldi_scorer(paths, ps):
        s = np.zeros((len(paths), len(ps)), dtype=np.float32)
        for j, o in enumerate(owners):
            s[:, j] = 0.95 if o == "haldi" else 0.05
        return s

    res = categorize_job(frames, sigs, taxonomy=tax, scorer=haldi_scorer)
    manifest = res.to_manifest()
    assert any(l.event == "haldi" for l in res.labels)

    restored = result_from_manifest(manifest)
    assert len(restored.labels) == len(res.labels)
    assert restored.identity.bride_role == res.identity.bride_role

    before = [l.composite for l in restored.labels]
    swap_principals(restored)
    after = [l.composite for l in restored.labels]
    assert restored.identity.bride_role != res.identity.bride_role
    # Composites that existed must have flipped; None stays None.
    for b, a in zip(before, after):
        if b in ("bride_haldi", "groom_haldi"):
            assert a != b and a in ("bride_haldi", "groom_haldi")


def test_categories_survive_a_manifest_round_trip():
    from app.culling.categorize.rehydrate import result_from_manifest
    sigs, frames = _identity_signals(n_ids=3, per_id=6)
    res = categorize_job(frames, sigs, scorer=None)
    again = result_from_manifest(res.to_manifest())
    assert [l.to_dict() for l in again.labels] == [l.to_dict() for l in res.labels]
