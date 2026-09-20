from pathlib import Path
from app.ingest.job_model import Frame, Job, WBAsShot
from app.ingest import smart_preview_source, catalog_exif, preview_decode
from app.wb.resolver import _ensure_wb_tags


def test_existing_offline_job_recovers_camera_and_replaces_stale_anchor(monkeypatch, tmp_path):
    catalog = tmp_path / 'test.lrcat'
    catalog.touch()
    raw = str(tmp_path / 'offline' / 'photo.ARW')
    frame = Frame(raw_path=raw, basename='photo.ARW', wb=WBAsShot(temp_from_raw=3000))
    job = Job(name='old job', frames=[frame], catalog_path=str(catalog))
    monkeypatch.setattr(smart_preview_source, 'list_folder_previews', lambda *a: [
        {'uuid': 'camera-key', 'raw_path': raw, 'sp_path': 'preview.dng'}])
    monkeypatch.setattr(catalog_exif, 'exif_by_uuid', lambda *a: {
        'camera-key': {'camera': 'ILCE-7M4', 'iso': 800, 'aperture': 2.8}})
    monkeypatch.setattr(preview_decode, 'as_shot_temp_tint', lambda *a: (5504., 18.4))
    _ensure_wb_tags(job)
    assert frame.camera == 'ILCE-7M4'
    assert frame.iso == 800
    assert frame.wb.temp_from_raw == 5504
    assert frame.wb.tint_from_raw == 18.4
