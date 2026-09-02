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
    assert len(res.frames) == len(frames)



# ---------------------------------------------------------------- 8. floors

# ---------------------------------------------------------------- keywords


# ---------------------------------------------------------------- 5. sidecar invariants

def test_sidecar_without_labels_is_unchanged_apart_from_namespaces(tmp_path):
    from app.delivery.xmp import build_xmp
    from app.ingest.job_model import Frame
    f = Frame(raw_path=str(tmp_path / "B.CR3"), basename="B")
    xml = build_xmp(f)
    assert "<dc:subject>" not in xml and "<lr:hierarchicalSubject>" not in xml
    assert 'crs:WhiteBalance="Custom"' in xml


# ---------------------------------------------------------------- 7. swap

# ---------------------------------------------------------------- 10. taxonomy is data


# ---------------------------------------------------------------- rehydrate + API




# ---------------------------------------------------------------- v2 sidecar + manifest
def test_sidecar_written_once_mode_444_and_wb_survives(tmp_path, monkeypatch):
    """The delivery contract, unchanged by multi-label keywords."""
    from app.culling.categorize.labels import FrameClassification, Label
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
    fc = FrameClassification(index=0, basename="A", event="haldi", scene="bride_haldi",
                             primary_subject="bride")
    fc.categories = [Label("haldi", "Haldi", 0.9, "event"),
                     Label("bride_haldi", "Bride Haldi", 0.95, "scene"),
                     Label("bride", "Bride Portraits", 0.9, "subject"),
                     Label("portrait", "Portrait", 0.9, "photo_type")]
    p = write_sidecar(frame, out_dir=tmp_path, labels=fc)

    assert writes["n"] == 1, "categorisation must not add a second write pass"
    assert stat.S_IMODE(p.stat().st_mode) == 0o444
    text = p.read_text()
    assert 'crs:WhiteBalance="Custom"' in text
    assert "CullAndEdit|Event|Haldi|Bride Haldi" in text
    assert "CullAndEdit|Subject|Bride Portraits" in text     # multi-label, all of them
    assert "CullAndEdit|Subject|Portrait" in text


def test_manifest_is_written_alongside_the_cull(tmp_path):
    sigs, frames = _identity_signals(n_ids=2, per_id=5)
    res = categorize_job(frames, sigs, scorer=None)
    p = write_manifest(res, tmp_path)
    doc = json.loads(p.read_text())
    assert p.name == "categories.json"
    assert len(doc["frames"]) == len(frames)
    assert "collections" in doc and "detected_events" in doc and "identity" in doc


def test_swap_works_from_the_manifest_alone_with_no_reinference():
    """The real path: hours later, from the review UI, with nothing in memory."""
    from app.culling.categorize.labels import Label
    from app.culling.categorize.manifest_io import result_from_manifest
    from app.culling.categorize.taxonomy import load

    tax = load()
    sigs, frames = _identity_signals(n_ids=2, per_id=6)
    res = categorize_job(frames, sigs, scorer=None)
    for fc in res.frames:                       # stand in for a scored run
        fc.scene = "bride_haldi"
        fc.primary_subject = "bride"
        fc.categories = [Label("bride_haldi", "Bride Haldi", 0.9, "scene"),
                         Label("bride", "Bride Portraits", 0.9, "subject")]

    restored = result_from_manifest(res.to_manifest(), tax)
    swap_principals(restored)
    for fc in restored.frames:
        assert fc.scene == "groom_haldi"
        assert fc.primary_subject == "groom"
        assert {l.key for l in fc.categories} == {"groom_haldi", "groom"}


def test_a_manual_label_is_never_swapped():
    """A user's correction outranks the model, so flipping the principals must leave it
    exactly where they put it."""
    from app.culling.categorize.labels import Label
    sigs, frames = _identity_signals(n_ids=2, per_id=4)
    res = categorize_job(frames, sigs, scorer=None)
    res.frames[0].categories = [Label("bride_haldi", "Bride Haldi", 1.0, "scene",
                                      source="manual")]
    swap_principals(res)
    assert res.frames[0].categories[0].key == "bride_haldi"


def test_a_new_category_needs_no_code_change(tmp_path, monkeypatch):
    from app.culling.categorize.taxonomy import load
    src = json.loads(Path(load().source).read_text())
    src["events"]["sangeet"] = {
        "label": "Sangeet", "floor": 0.2,
        "prompts": ["a sangeet night with choreographed family dances"],
        "scenes": {"sangeet_dance": {"label": "Sangeet Dance", "floor": 0.2,
                                     "prompts": ["a choreographed dance performance at a sangeet"]}},
    }
    src["presets"]["wedding"]["events"].append("sangeet")
    p = tmp_path / "custom_taxonomy.json"
    p.write_text(json.dumps(src))
    monkeypatch.setenv("CULLEDIT_SCENE_TAXONOMY", str(p))

    tax = load(force=True)
    assert "sangeet" in tax.event
    assert "sangeet_dance" in tax.scenes_of("sangeet")
    assert "sangeet" in tax.events_for_preset("wedding")

    sigs, frames = _identity_signals(n_ids=2, per_id=6)
    owners = [k for k in tax.events_for_preset("wedding") for _ in tax.event[k].prompts]

    def only_sangeet(paths, prompts):
        s = np.full((len(paths), len(prompts)), 0.20, dtype=np.float32)
        if len(prompts) == len(owners):
            for j, o in enumerate(owners):
                if o == "sangeet":
                    s[:, j] = 0.34
        return s

    res = categorize_job(frames, sigs, taxonomy=tax, scorer=only_sangeet)
    assert all(f.event == "sangeet" for f in res.frames), [f.event for f in res.frames[:3]]
    monkeypatch.delenv("CULLEDIT_SCENE_TAXONOMY")
    load(force=True)
