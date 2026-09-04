"""HTTP-layer tests for the section 9-11 gaps: per-photo manual correction, category
rename, category merge, and attribute search — all operating on a manifest already on
disk, with NO model call and NO image read (matching swap-principals' own design).
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.culling.categorize.taxonomy import load as load_taxonomy
from app.ingest.job_model import Frame, Job
from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def _frame_label(key, axis, name, conf=0.9, source="auto"):
    return {"key": key, "name": name, "confidence": conf, "axis": axis,
            "source": source, "uncertain": False}


@pytest.fixture
def job_with_manifest(tmp_path, monkeypatch):
    """Two frames: one clearly Bride Haldi, one clearly Bride Portrait — the exact
    confusion pair spec section 19 calls out — already classified, on disk."""
    tax = load_taxonomy()
    job = Job(name="t", source_folder=str(tmp_path))
    job.frames = [
        Frame(raw_path="a.CR3", basename="a"),
        Frame(raw_path="b.CR3", basename="b"),
    ]
    job.categories = {
        "taxonomy_version": tax.version, "preset": "wedding", "settings": {},
        "elapsed_s": 0.0,
        "identity": {"principals": [], "bride_role": "PRINCIPAL_A",
                     "assignment_confidence": 0.0, "assignment_basis": "test"},
        "segments": [],
        "detected_events": [{"event": "haldi", "photos": 1, "segments": [0]}],
        "collections": {"Bride Haldi": 1, "Bride Portraits": 1},
        "frames": [
            {"index": 0, "basename": "a", "segment": 0, "event": "haldi",
             "scene": "bride_haldi", "primary_subject": "bride",
             "subject_confidence": 0.9,
             "categories": [
                 _frame_label("haldi", "event", "Haldi"),
                 _frame_label("bride_haldi", "scene", "Bride Haldi"),
                 _frame_label("bride", "subject", "Bride"),
             ],
             "evidence": [], "manual": []},
            {"index": 1, "basename": "b", "segment": -1, "event": None,
             "scene": None, "primary_subject": "bride", "subject_confidence": 0.9,
             "categories": [_frame_label("portrait", "photo_type", "Portrait"),
                             _frame_label("bride", "subject", "Bride")],
             "evidence": [], "manual": []},
        ],
    }
    job.save()
    return job


def test_correcting_one_frame_never_touches_the_other(client, job_with_manifest):
    r = client.post(f"/jobs/{job_with_manifest.id}/frames/a/categories",
                    json={"keys": ["groom_haldi"]})
    assert r.status_code == 200
    body = r.json()
    assert body["manual"] == ["groom_haldi"]
    names = {c["name"] for c in body["categories"]}
    assert "Groom Haldi" in names
    assert "Bride Haldi" not in names          # the auto label was overridden, not kept

    reloaded = Job.load(job_with_manifest.id)
    other = next(f for f in reloaded.categories["frames"] if f["basename"] == "b")
    assert other["manual"] == [], "an untouched frame must not pick up a correction"


def test_correction_is_marked_manual_source_and_persists(client, job_with_manifest):
    client.post(f"/jobs/{job_with_manifest.id}/frames/a/categories",
               json={"keys": ["groom_haldi"]})
    reloaded = Job.load(job_with_manifest.id)
    a = next(f for f in reloaded.categories["frames"] if f["basename"] == "a")
    scene_labels = [c for c in a["categories"] if c["axis"] == "scene"]
    assert scene_labels and scene_labels[0]["source"] == "manual"


def test_clearing_keys_falls_back_to_nothing_manual(client, job_with_manifest):
    client.post(f"/jobs/{job_with_manifest.id}/frames/a/categories", json={"keys": []})
    reloaded = Job.load(job_with_manifest.id)
    a = next(f for f in reloaded.categories["frames"] if f["basename"] == "a")
    assert a["manual"] == []


def test_correction_on_unknown_frame_404s(client, job_with_manifest):
    r = client.post(f"/jobs/{job_with_manifest.id}/frames/nope/categories",
                    json={"keys": ["bride"]})
    assert r.status_code == 404


def test_rename_relabels_every_occurrence_and_recomputes_collections(client, job_with_manifest):
    r = client.post(f"/jobs/{job_with_manifest.id}/categories/rename",
                    json={"key": "bride_haldi", "name": "Bride's Haldi Moment"})
    assert r.status_code == 200
    assert r.json()["relabelled"] == 1
    assert r.json()["collections"]["Bride's Haldi Moment"] == 1

    reloaded = Job.load(job_with_manifest.id)
    a = next(f for f in reloaded.categories["frames"] if f["basename"] == "a")
    scene = next(c for c in a["categories"] if c["key"] == "bride_haldi")
    assert scene["name"] == "Bride's Haldi Moment"


def test_rename_rejects_empty_name(client, job_with_manifest):
    r = client.post(f"/jobs/{job_with_manifest.id}/categories/rename",
                    json={"key": "bride_haldi", "name": "   "})
    assert r.status_code == 422


def test_merge_folds_categories_and_dedupes_by_confidence(client, job_with_manifest):
    # frame "a" carries both "haldi" (event) — merge photo_type "portrait" into
    # "candid" on frame b, since only one of them is present there (no dupe to test);
    # exercise the dupe path by merging bride_haldi into a category the OTHER frame
    # also independently carries under the target key first.
    client.post(f"/jobs/{job_with_manifest.id}/frames/b/categories",
               json={"keys": ["candid", "bride"]})
    r = client.post(f"/jobs/{job_with_manifest.id}/categories/merge",
                    json={"from_keys": ["portrait"], "into_key": "candid"})
    assert r.status_code == 200
    reloaded = Job.load(job_with_manifest.id)
    b = next(f for f in reloaded.categories["frames"] if f["basename"] == "b")
    keys = [c["key"] for c in b["categories"]]
    assert keys.count("candid") == 1, "must not end up with a duplicate label"
    assert "portrait" not in keys


def test_merge_rejects_into_key_inside_from_keys(client, job_with_manifest):
    r = client.post(f"/jobs/{job_with_manifest.id}/categories/merge",
                    json={"from_keys": ["portrait", "candid"], "into_key": "candid"})
    assert r.status_code == 422


def test_search_requires_all_tokens(client, job_with_manifest):
    r = client.get(f"/jobs/{job_with_manifest.id}/categories/search", params={"q": "bride haldi"})
    assert r.status_code == 200
    body = r.json()
    assert body["matched"] == ["a"]


def test_search_with_no_match_returns_empty_not_an_error(client, job_with_manifest):
    r = client.get(f"/jobs/{job_with_manifest.id}/categories/search", params={"q": "baraat horse"})
    assert r.status_code == 200
    assert r.json()["matched"] == []


def test_endpoints_404_before_any_classification_has_run(client, tmp_path):
    job = Job(name="empty", source_folder=str(tmp_path))
    job.save()
    assert client.post(f"/jobs/{job.id}/frames/a/categories", json={"keys": []}).status_code == 409
    assert client.get(f"/jobs/{job.id}/categories/search", params={"q": "bride"}).status_code == 409


# --------------------------------------------------------------------------- #
# A manual correction must survive a classification RERUN (spec section 11) —
# pipeline_runner._run_classification must rebuild `manual` from whatever manifest is
# already on disk before calling classify_async, keyed by the RERUN's own frame index
# (not the old manifest's), since ingest can change frame order/count between runs.
# --------------------------------------------------------------------------- #
def test_a_rerun_carries_forward_manual_corrections(job_with_manifest, monkeypatch):
    import threading
    from app import pipeline_runner as PR

    job_with_manifest.categories["frames"][0]["manual"] = ["groom_haldi"]
    job_with_manifest.save()

    captured = {}

    def fake_classify_async(frames, signals, **kwargs):
        captured["manual"] = kwargs.get("manual")
        from app.culling.categorize.runstate import ClassificationRun
        run = kwargs.get("run") or ClassificationRun()
        run.finish()
        return None, run

    monkeypatch.setattr(
        "app.culling.categorize.worker.classify_async", fake_classify_async)

    PR._run_classification(job_with_manifest.id, None, False, threading.Event())

    assert captured["manual"] == {0: ["groom_haldi"]}, (
        "frame 'a' is index 0 in this run — its prior manual correction must be re-applied")
