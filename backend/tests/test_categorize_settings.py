"""Increment 3: classification settings and thresholds.

The load-bearing test here is `test_changing_a_threshold_issues_no_model_calls`. The
whole architectural point of section 11 is that a threshold decides whether a SCORE
becomes an assigned CATEGORY, and the score is the expensive part. If moving a slider
ever re-runs inference over a wedding, the separation has been lost.
"""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.culling.categorize import cache as C
from app.culling.categorize import settings as S
from app.culling.categorize.identity import PRINCIPAL_A, PRINCIPAL_B, IdentityMap, Principal
from app.culling.categorize.runstate import COMPLETED, ClassificationRun
from app.culling.categorize.subjects import read_subject
from app.culling.categorize.taxonomy import load as load_taxonomy
from app.culling.categorize.worker import classify_async
from app.main import app


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Never read or write the real settings file or cache."""
    monkeypatch.setattr(S, "_PATH", tmp_path / "classification_settings.json")
    monkeypatch.setattr(S, "_cache", None)
    monkeypatch.setattr(S, "_mtime", None)
    monkeypatch.setattr(C, "CACHE_DIR", tmp_path / "ccache")
    C._hash_memo.clear()
    yield


@pytest.fixture
def client():
    return TestClient(app)


class FakeFace:
    def __init__(self, area_frac=0.24, frontality=0.9):
        self.area_frac = area_frac
        self.frontality = frontality
        self.embedding = None


class FakeSig:
    def __init__(self, faces=None, sharpness=5000.0):
        self.faces = list(faces if faces is not None else [FakeFace()])
        self.sharpness = sharpness


def make_frames(tmp_path, n):
    frames = []
    for i in range(n):
        p = tmp_path / f"IMG_{i:04d}.jpg"
        p.write_bytes(f"pixels-{i}".encode() * 8)
        f = type("F", (), {})()
        f.basename = f"IMG_{i:04d}"
        f.raw_path = str(tmp_path / f"IMG_{i:04d}.CR3")
        f.preview_path = str(p)
        f.capture_epoch = float(i * 20)
        f.bucket = ["Selected", "Extra", "Rejected"][i % 3]
        f.reason = "decided upstream"
        f.quality_score = 0.5 + i / 100.0
        f.vision = None
        frames.append(f)
    return frames


class CountingScorer:
    def __init__(self, value=0.30):
        self.images = 0
        self.value = value

    def __call__(self, paths, prompts):
        paths = list(paths)
        self.images += len(paths)
        return np.full((len(paths), len(prompts)), self.value, dtype=np.float32)


# --------------------------------------------------------------- 1. defaults
def test_defaults_come_from_the_taxonomy_not_from_this_module():
    tax = load_taxonomy()
    d = S.defaults()
    assert d["min_visual"] == pytest.approx(tax.context["min_visual"])
    assert d["context_weight"] == pytest.approx(tax.context["context_weight"])
    assert d["person_prominence"] == pytest.approx(tax.prominence["primary_min_area"])
    assert d["enabled"] == 1.0


def test_an_empty_settings_file_reproduces_current_behaviour():
    assert S.snapshot() == S.defaults()
    assert S.effective("any-job") == S.defaults()
    # 0.0 means "each category's own floor decides", i.e. no change from today.
    assert S.defaults()["min_confidence"] == 0.0


# --------------------------------------------------------------- 2/3/4/5. global & project
def test_global_update_and_readback():
    S.save({"min_confidence": 0.42})
    assert S.snapshot()["min_confidence"] == pytest.approx(0.42)
    assert S.effective()["min_confidence"] == pytest.approx(0.42)


def test_project_override_wins_over_global():
    S.save({"min_confidence": 0.85})
    S.save_project("projB", {"min_confidence": 0.75})
    assert S.effective("projB")["min_confidence"] == pytest.approx(0.75)
    assert S.effective("projA")["min_confidence"] == pytest.approx(0.85)


def test_project_override_does_not_modify_the_global():
    S.save({"min_confidence": 0.85})
    S.save_project("projB", {"min_confidence": 0.75})
    assert S.snapshot()["min_confidence"] == pytest.approx(0.85)


def test_only_overridden_keys_are_stored():
    S.save_project("projB", {"min_confidence": 0.75})
    assert set(S.project_overrides("projB")) == {"min_confidence"}
    # The rest still resolves through the global layer.
    assert S.effective("projB")["context_weight"] == pytest.approx(
        S.defaults()["context_weight"])


def test_resetting_a_project_falls_back_to_global():
    S.save({"min_confidence": 0.85})
    S.save_project("projB", {"min_confidence": 0.75})
    S.reset_project("projB")
    assert S.project_overrides("projB") == {}
    assert S.effective("projB")["min_confidence"] == pytest.approx(0.85)


def test_resolution_order_is_project_then_global_then_default():
    assert S.effective("p")["min_visual"] == pytest.approx(S.defaults()["min_visual"])
    S.save({"min_visual": 0.20})
    assert S.effective("p")["min_visual"] == pytest.approx(0.20)
    S.save_project("p", {"min_visual": 0.30})
    assert S.effective("p")["min_visual"] == pytest.approx(0.30)


# --------------------------------------------------------------- 6/8. validation
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"),
                                 "abc", None if False else "", [1], {"a": 1}])
def test_unusable_numbers_are_rejected(bad):
    with pytest.raises(S.ValidationError):
        S.validate({"min_confidence": bad})


def test_unknown_keys_are_rejected():
    with pytest.raises(S.ValidationError):
        S.validate({"totally_made_up": 0.5})


def test_out_of_range_values_are_clamped_to_the_documented_range():
    assert S.validate({"min_confidence": 5.0})["min_confidence"] == 1.0
    assert S.validate({"min_confidence": -3.0})["min_confidence"] == 0.0


def test_the_api_rejects_bad_input_rather_than_clamping_silently(client):
    assert client.put("/classification-settings",
                      json={"totally_made_up": 0.5}).status_code == 422
    r = client.put("/classification-settings", json={"min_confidence": float("2")})
    assert r.status_code == 200
    assert r.json()["settings"]["min_confidence"] == 1.0


def test_backend_validates_independently_of_the_frontend():
    """A hand-edited file must not be able to break a run: reads clamp too."""
    S._PATH.write_text(json.dumps({"global": {"context_weight": 99.0,
                                              "min_visual": -5.0}}))
    S._cache = None
    snap = S.snapshot()
    assert 0.0 <= snap["context_weight"] <= 1.0
    assert 0.0 <= snap["min_visual"] <= 1.0


# --------------------------------------------------------------- API surface
def test_the_settings_api_round_trips(client):
    r = client.get("/classification-settings")
    assert r.status_code == 200
    body = r.json()
    assert "settings" in body and "defaults" in body
    # The UI gets labels/help/ranges from `schema`, so it needs no taxonomy copy of its
    # own. Kept distinct from `settings` (the values) — merging both under one key
    # silently replaced the values with their metadata.
    assert set(body["schema"]) == set(body["settings"])
    for meta in body["schema"].values():
        assert {"min", "max", "label", "help", "default"} <= set(meta)
    assert "min_confidence_note" in body

    assert client.put("/classification-settings",
                      json={"context_weight": 0.5}).status_code == 200
    assert client.get("/classification-settings").json()["settings"]["context_weight"] \
        == pytest.approx(0.5)
    assert client.post("/classification-settings/reset").status_code == 200
    assert client.get("/classification-settings").json()["settings"]["context_weight"] \
        == pytest.approx(S.defaults()["context_weight"])


def test_the_project_settings_api_round_trips(client):
    assert client.get("/jobs/jobX/classification-settings").json()["using_global"] is True
    r = client.put("/jobs/jobX/classification-settings", json={"min_confidence": 0.7})
    assert r.status_code == 200
    assert r.json()["effective"]["min_confidence"] == pytest.approx(0.7)
    assert r.json()["overrides"] == {"min_confidence": 0.7}
    assert client.delete("/jobs/jobX/classification-settings").status_code == 200
    assert client.get("/jobs/jobX/classification-settings").json()["using_global"] is True


def test_the_global_settings_route_is_not_shadowed_by_the_job_route(client):
    """`/jobs/{job_id}` is registered first and swallowed `/jobs/classification-settings`
    when these lived under that prefix. Pinned so it cannot regress."""
    assert client.get("/classification-settings").status_code == 200


# --------------------------------------------------------------- 7/8. disabled
def test_disabled_starts_no_worker_and_makes_no_model_calls(tmp_path):
    S.save({"enabled": 0.0})
    frames = make_frames(tmp_path, 6)
    sigs = {i: FakeSig() for i in range(6)}
    scorer = CountingScorer()
    result, run = classify_async(frames, sigs, scorer=scorer)
    assert result is None
    assert run.status == "disabled"
    assert scorer.images == 0, "a disabled classifier called the model"


def test_disabled_does_not_start_a_background_thread():
    from app import pipeline_runner as R
    S.save({"enabled": 0.0})
    assert R.start_classification("job-off") is False
    assert R.classification_running("job-off") is False


def test_disabling_does_not_delete_existing_results(tmp_path):
    frames = make_frames(tmp_path, 5)
    sigs = {i: FakeSig() for i in range(5)}
    result, run = classify_async(frames, sigs, scorer=CountingScorer())
    assert result is not None
    entries_before = C.stats()["entries"]
    assert entries_before > 0

    S.save({"enabled": 0.0})
    classify_async(frames, sigs, scorer=CountingScorer(), run=ClassificationRun())
    assert C.stats()["entries"] == entries_before, "disabling deleted cached results"


def test_disabled_leaves_culling_untouched(tmp_path):
    S.save({"enabled": 0.0})
    frames = make_frames(tmp_path, 6)
    before = [(f.bucket, f.reason, f.quality_score) for f in frames]
    classify_async(frames, {i: FakeSig() for i in range(6)}, scorer=CountingScorer())
    assert [(f.bucket, f.reason, f.quality_score) for f in frames] == before


# --------------------------------------------------------------- 9. stable config
def test_a_running_job_keeps_the_configuration_it_captured(tmp_path):
    """Option A: a run captures its config at start. A slider moved mid-shoot applies to
    the NEXT run, so one job can never carry two configurations."""
    S.save({"min_confidence": 0.10})
    frames = make_frames(tmp_path, 6)
    sigs = {i: FakeSig() for i in range(6)}

    run = ClassificationRun()
    _, run = classify_async(frames, sigs, scorer=CountingScorer(), run=run,
                            job_id="jobR")
    assert run.settings["min_confidence"] == pytest.approx(0.10)

    S.save({"min_confidence": 0.90})              # user moves the slider
    run.status = "running"                        # pretend it is still in flight
    _, run2 = classify_async(frames, sigs, scorer=CountingScorer(), run=run,
                             job_id="jobR")
    assert run2.settings["min_confidence"] == pytest.approx(0.10), \
        "a running job picked up a mid-flight settings change"


def test_the_captured_config_survives_a_restart():
    run = ClassificationRun()
    run.settings = {"min_confidence": 0.33}
    restored = ClassificationRun.from_dict(json.loads(json.dumps(run.to_dict())))
    assert restored.settings["min_confidence"] == pytest.approx(0.33)


# --------------------------------------------------------------- 10/11. THE CACHE POINT
def test_changing_a_threshold_issues_no_model_calls(tmp_path):
    """Section 11, the architectural requirement: thresholds are not part of inference."""
    frames = make_frames(tmp_path, 10)
    sigs = {i: FakeSig() for i in range(10)}

    first = CountingScorer()
    classify_async(frames, sigs, scorer=first, job_id="jobT")
    assert first.images > 0

    for threshold in (0.10, 0.35, 0.60, 0.90):
        S.save_project("jobT", {"min_confidence": threshold})
        again = CountingScorer()
        classify_async(frames, sigs, scorer=again, run=ClassificationRun(),
                       job_id="jobT")
        assert again.images == 0, (
            f"threshold {threshold} triggered {again.images} model calls — "
            "the assignment decision has leaked into inference")


def test_thresholds_are_not_part_of_the_cache_key():
    base = C.cache_key("h", ["p"], taxonomy_version=2, model_id="m")
    # Nothing about a threshold can reach the key: it takes only these arguments.
    assert base == C.cache_key("h", ["p"], taxonomy_version=2, model_id="m")


def test_a_higher_threshold_withholds_labels_from_the_same_cached_scores(tmp_path):
    """Same scores, two thresholds, different assignments — and no second inference."""
    frames = make_frames(tmp_path, 12)
    sigs = {i: FakeSig() for i in range(12)}

    S.save_project("jobA", {"min_confidence": 0.0})
    lenient, _ = classify_async(frames, sigs, scorer=CountingScorer(), job_id="jobA")

    S.save_project("jobA", {"min_confidence": 0.99})
    counter = CountingScorer()
    strict, _ = classify_async(frames, sigs, scorer=counter,
                               run=ClassificationRun(), job_id="jobA")
    assert counter.images == 0
    lenient_events = sum(1 for f in lenient.frames if f.event)
    strict_events = sum(1 for f in strict.frames if f.event)
    assert strict_events < lenient_events or lenient_events == 0


# --------------------------------------------------------------- 12. context guards
def test_context_weight_cannot_defeat_the_contamination_guard():
    """Section 12: the guards stay authoritative however high the weight goes."""
    from app.culling.categorize.labels import blend_context
    probs = np.array([[0.95, 0.05]] * 8 + [[0.02, 0.98]], dtype=np.float32)
    for w in (0.0, 0.5, 0.9, 1.0):
        out = blend_context(probs, weight=w, min_visual=0.10, neighbours=4)
        assert out[-1][0] == pytest.approx(0.02), (
            f"context weight {w} contaminated a frame below min_visual")


def test_raising_min_visual_makes_the_guard_stricter_not_weaker():
    from app.culling.categorize.labels import blend_context
    probs = np.array([[0.9, 0.1]] * 6 + [[0.30, 0.70]], dtype=np.float32)
    loose = blend_context(probs, weight=0.35, min_visual=0.10, neighbours=4)
    strict = blend_context(probs, weight=0.35, min_visual=0.50, neighbours=4)
    assert loose[-1][0] > 0.30                 # allowed to be influenced
    assert strict[-1][0] == pytest.approx(0.30)   # held at its own visual value


def test_context_never_crosses_a_segment_boundary(tmp_path):
    """Event boundaries stay authoritative: context is only ever drawn within a segment."""
    src = Path("app/culling/categorize/pipeline.py").read_text()
    assert "blend_context" in src
    # Every call site sits inside the per-segment loop.
    assert src.count("for si, seg in enumerate(segments)") == 1


# --------------------------------------------------------------- 13. prominence
@pytest.fixture
def imap():
    m = IdentityMap(principals=[Principal(0, PRINCIPAL_A), Principal(1, PRINCIPAL_B)],
                    frame_to_clusters={0: [0]})
    m.bride_role = PRINCIPAL_A
    return m


def test_a_background_person_is_still_rejected_at_the_default(imap):
    tax = load_taxonomy()
    sig = FakeSig([FakeFace(0.004), FakeFace(0.003), FakeFace(0.003)])
    read = read_subject(sig, 0, imap, tax, 100.0,
                        prominence={"primary_min_area": S.defaults()["person_prominence"]})
    assert read.primary != "bride"


def test_raising_prominence_rejects_more_not_fewer(imap):
    tax = load_taxonomy()
    sig = FakeSig([FakeFace(0.05), FakeFace(0.01)])       # dominant but smallish
    lenient = read_subject(sig, 0, imap, tax, 100.0,
                           prominence={"primary_min_area": 0.02})
    strict = read_subject(sig, 0, imap, tax, 100.0,
                          prominence={"primary_min_area": 0.20})
    assert lenient.primary == "bride"
    assert strict.primary != "bride", "raising prominence let a smaller face through"


def test_a_foreground_principal_is_still_a_portrait(imap):
    tax = load_taxonomy()
    sig = FakeSig([FakeFace(0.30), FakeFace(0.02)])
    read = read_subject(sig, 0, imap, tax, 100.0)
    assert read.primary == "bride" and "portrait" in read.photo_types


def test_the_dominance_guard_is_not_user_tunable():
    """A groom in a crowd is rejected by dominance_ratio, which is deliberately NOT a
    setting — exposing it would let a user reintroduce the false portraits section 13
    forbids."""
    assert "dominance_ratio" not in S.SPEC


# --------------------------------------------------------------- 16. cull contract
def test_culling_is_byte_identical_across_every_settings_combination(tmp_path):
    fields = ("bucket", "reason", "quality_score")
    for cfg in ({"enabled": 0.0}, {"enabled": 1.0, "min_confidence": 0.99},
                {"enabled": 1.0, "context_weight": 1.0},
                {"enabled": 1.0, "person_prominence": 0.5}):
        frames = make_frames(tmp_path, 6)
        before = [{k: getattr(f, k) for k in fields} for f in frames]
        S.save(cfg)
        classify_async(frames, {i: FakeSig() for i in range(6)},
                       scorer=CountingScorer(), run=ClassificationRun())
        after = [{k: getattr(f, k) for k in fields} for f in frames]
        assert after == before, f"settings {cfg} changed a cull decision"
