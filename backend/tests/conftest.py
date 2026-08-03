"""Keep the test suite out of the photographer's real data.

Without this, every test run that created a Job wrote it into the app's live jobs folder —
so the History tab filled up with hundreds of rows named "wb", "deliv", "e2e" pointing at
`/private/var/.../pytest-of-.../`. 273 of 790 real job files were test debris.

`app.config` reads these two variables at import, so they must be set BEFORE anything
imports it — hence an autouse session fixture is too late, and this runs at module import.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="cullandedit-tests-"))
os.environ.setdefault("CULLEDIT_DATA_DIR", str(_TMP))
os.environ.setdefault("CULLEDIT_JOBS_DIR", str(_TMP / "jobs"))


# The REAL trained style model must survive the test suite. `train()` saves to
# models/style/style_ridge.npz (derived from MODELS_DIR, which the tests do NOT sandbox
# because they need the real detector weights), and a couple of tests call train() with
# SYNTHETIC samples — which silently overwrote the photographer's model with a fake one.
# That is how a 5-hour rebuild got clobbered. Back the style artefacts up before any test
# runs and restore them after, so a training test can never destroy the installed model.
_STYLE_BACKUPS: dict = {}


def pytest_configure(config):
    import shutil
    from app.training.train import STYLE_DIR
    for name in ("style_ridge.npz", "style_model.json", "style_stats.json"):
        src = Path(STYLE_DIR) / name
        if src.is_file():
            dst = _TMP / f"style_backup__{name}"
            shutil.copy2(src, dst)
            _STYLE_BACKUPS[str(src)] = dst


def pytest_unconfigure(config):
    import shutil
    for src, dst in _STYLE_BACKUPS.items():
        if Path(dst).is_file():
            shutil.copy2(dst, src)      # restore the real model no matter what the tests did
