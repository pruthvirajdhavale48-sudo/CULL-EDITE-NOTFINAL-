"""Module 3 tests — read-only catalog reader, split-by-cluster, train beats baseline."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from app.training.dataset import split_by_cluster
from app.training.lrcat import read_catalog
from app.training.predict import StylePredictor
from app.training.train import NUMPY_MODEL, train
from tests.synth import make_fake_lrcat, synth_style_samples


def test_lrcat_readonly_parses_develop_settings(tmp_path: Path):
    cat = make_fake_lrcat(tmp_path / "smith.lrcat")
    recs = read_catalog(str(cat))
    assert len(recs) == 1
    r = recs[0]
    assert r.basename == "TJSD6246"
    assert r.folder_key == "Weddings/Smith"
    assert r.temperature == 5200.0 and r.tint == 8.0
    assert abs(r.exposure - 0.35) < 1e-6
    assert r.crop is not None and r.crop["top"] == 0.05


def test_lrcat_is_opened_readonly(tmp_path: Path):
    # Opening immutable/ro must forbid writes to the catalog (never write .lrcat).
    import sqlite3
    cat = make_fake_lrcat(tmp_path / "ro.lrcat")
    uri = f"file:{cat.as_posix()}?immutable=1&mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        raised = False
        try:
            con.execute("UPDATE Adobe_imageDevelopSettings SET text='x'")
        except sqlite3.OperationalError:
            raised = True
        assert raised, "read-only catalog connection must reject writes"
    finally:
        con.close()


def test_split_is_by_cluster_no_leakage():
    samples = synth_style_samples(n_clusters=10, per_cluster=25)
    split = split_by_cluster(samples, val_frac=0.2, seed=1)
    train_keys = {s.cluster_key for s in split.train}
    val_keys = {s.cluster_key for s in split.val}
    assert train_keys.isdisjoint(val_keys), "cluster leaked across the split"
    assert len(val_keys) >= 1


def test_train_beats_asshot_baseline_240_catalog():
    samples = synth_style_samples(n_clusters=12, per_cluster=22)  # 264 photos
    assert len(samples) >= 240
    stats = train(samples, val_frac=0.25)
    assert stats["beats_baseline"] is True, stats
    # WB temp delta and exposure must improve meaningfully over baseline.
    imp = stats["improvement_pct"]
    assert imp[0] > 5.0, f"temp_delta improvement too small: {imp}"
    assert imp[2] > 5.0, f"exposure improvement too small: {imp}"


def test_predictor_loads_and_predicts():
    assert Path(NUMPY_MODEL).exists(), "train() must have persisted the model"
    p = StylePredictor()
    assert p.ready
    feats = synth_style_samples(n_clusters=1, per_cluster=1)[0].features
    pred = p.predict_from_features(feats)
    assert pred.source == "ridge"
    assert np.isfinite(pred.temp_delta) and 0.0 <= pred.confidence <= 1.0
