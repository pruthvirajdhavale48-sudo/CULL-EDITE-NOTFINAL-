"""Local visual spot-check — V2 vs V4 white balance on real photos.

Writes a self-contained LOCAL html file (thumbnails embedded as data URIs) so the WB numbers
can be eyeballed on actual frames. It is deliberately NOT published anywhere: these are
private client photos, so the report stays on disk for the photographer to open.

For a sample of frames it shows, per photo: the preview thumbnail, the as-shot temperature,
the photographer's actual temperature (ground truth), and what V2 vs V4 predict — with the
|error| of each and a small colour swatch of each temperature's white point, so a wild
prediction is obvious at a glance.

Run:  python tools/wb_v4_spotcheck.py [n] [catalog.lrcat ...]
Output: data/wb_v4/spotcheck.html
"""
from __future__ import annotations

import base64
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BASE = "/Volumes/Work/aftershoot training catalog/kishor"
DEFAULT_CATS = [f"{BASE}/kishor test 3/kishor test 3.lrcat"]
OUT_HTML = Path(__file__).resolve().parents[1] / "data" / "wb_v4" / "spotcheck.html"


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def kelvin_to_rgb(k: float) -> tuple[int, int, int]:
    """Tanner-Helland Kelvin->sRGB approximation, for the white-point swatch only."""
    t = max(1000.0, min(40000.0, k)) / 100.0
    if t <= 66:
        r = 255.0
        g = 99.4708025861 * np.log(t) - 161.1195681661
    else:
        r = 329.698727446 * ((t - 60) ** -0.1332047592)
        g = 288.1221695283 * ((t - 60) ** -0.0755148492)
    if t >= 66:
        b = 255.0
    elif t <= 19:
        b = 0.0
    else:
        b = 138.5177312231 * np.log(t - 10) - 305.0447927307
    return tuple(int(np.clip(v, 0, 255)) for v in (r, g, b))


def _swatch(k: float) -> str:
    r, g, b = kelvin_to_rgb(k)
    return f'<span class="sw" style="background:rgb({r},{g},{b})" title="{k:.0f}K"></span>'


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    cats = sys.argv[2:] if len(sys.argv) > 2 else DEFAULT_CATS

    import cv2
    from app.ingest.smart_preview_source import decode_to_jpeg
    from app.training.camera import CameraMetadata
    from app.wb.v4.dataset import _as_shot_anchor, _gather_jobs, _subsample

    # V2 predictor (force V2) and V4 predictor (force V4) — same class, env decides the path.
    os.environ["CULLEDIT_WB_V4"] = "0"
    import importlib
    import app.training.predict as P
    importlib.reload(P)
    v2_pred = P.StylePredictor()
    os.environ["CULLEDIT_WB_V4"] = "1"
    importlib.reload(P)
    v4_pred = P.StylePredictor()
    if v4_pred._v4 is None:
        _log("no V4 checkpoint at models/wb_v4/model.pt — train it first (cli train … --out models/wb_v4)")
        return 1

    jobs = _subsample(_gather_jobs(cats), n, seed=3)
    _log(f"spot-checking {len(jobs)} frames…")
    rows = []
    from tempfile import TemporaryDirectory
    for rec, sp in jobs:
        if rec.temperature is None:
            continue
        with TemporaryDirectory() as td:
            jpg = Path(td) / f"{rec.basename}.jpg"
            if not decode_to_jpeg(sp, jpg, max_px=512):
                continue
            bgr = cv2.imread(str(jpg))
            if bgr is None:
                continue
            thumb = cv2.resize(bgr, (160, int(160 * bgr.shape[0] / bgr.shape[1])))
            ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 70])
            data_uri = "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else ""

            as_shot = rec.as_shot_temp
            if as_shot is None:
                a = _as_shot_anchor(sp)
                as_shot = a[0] if a else 5500.0
            meta = CameraMetadata(model=rec.camera, lens=rec.lens, iso=rec.iso,
                                  aperture=rec.aperture, focal=rec.focal)
            p2 = v2_pred.predict_from_preview(str(jpg), as_shot, 0.0, meta)
            p4 = v4_pred.predict_from_preview(str(jpg), as_shot, 0.0, meta)
        truth = float(rec.temperature)
        v2_temp = as_shot + p2.temp_delta
        v4_temp = as_shot + p4.temp_delta
        rows.append(dict(name=rec.basename, cam=rec.camera or "?", thumb=data_uri,
                         as_shot=as_shot, truth=truth, v2=v2_temp, v4=v4_temp,
                         v2_err=abs(v2_temp - truth), v4_err=abs(v4_temp - truth)))

    if not rows:
        _log("no frames decoded")
        return 1
    # Sort so the most interesting (largest V4-vs-V2 swing) float to the top.
    rows.sort(key=lambda r: (r["v2_err"] - r["v4_err"]), reverse=True)
    v2_med = float(np.median([r["v2_err"] for r in rows]))
    v4_med = float(np.median([r["v4_err"] for r in rows]))
    v4_wins = sum(1 for r in rows if r["v4_err"] < r["v2_err"])

    def cell(r):
        better = "v4win" if r["v4_err"] < r["v2_err"] else ("v2win" if r["v2_err"] < r["v4_err"] else "")
        return f"""<tr class="{better}">
          <td><img src="{r['thumb']}"></td>
          <td class="nm">{r['name']}<br><small>{r['cam']}</small></td>
          <td>{_swatch(r['as_shot'])}{r['as_shot']:.0f}K</td>
          <td>{_swatch(r['truth'])}<b>{r['truth']:.0f}K</b></td>
          <td>{_swatch(r['v2'])}{r['v2']:.0f}K<br><small>|err| {r['v2_err']:.0f}</small></td>
          <td>{_swatch(r['v4'])}{r['v4']:.0f}K<br><small>|err| {r['v4_err']:.0f}</small></td>
        </tr>"""

    html = f"""<!doctype html><meta charset="utf-8"><title>WB V2 vs V4 spot-check</title>
<style>
 body{{font:14px system-ui;margin:24px;color:#222}}
 h1{{font-size:20px}} .sum{{margin:8px 0 18px;padding:10px 14px;background:#f4f6f8;border-radius:8px}}
 table{{border-collapse:collapse;width:100%}} td,th{{padding:6px 10px;border-bottom:1px solid #eee;text-align:left;vertical-align:middle}}
 img{{border-radius:4px;display:block}} .nm{{font-size:12px}} small{{color:#888}}
 .sw{{display:inline-block;width:14px;height:14px;border-radius:3px;margin-right:6px;border:1px solid #ccc;vertical-align:middle}}
 tr.v4win{{background:#eefbf0}} tr.v2win{{background:#fdf0f0}}
 th{{position:sticky;top:0;background:#fff;border-bottom:2px solid #ddd}}
</style>
<h1>White balance — V2 (shipping) vs V4 · spot-check</h1>
<div class="sum">
 <b>{len(rows)}</b> frames · median |err| <b>V2 {v2_med:.0f}K</b> → <b>V4 {v4_med:.0f}K</b>
 · V4 closer on <b>{v4_wins}/{len(rows)}</b>.
 Green row = V4 closer to the photographer; red = V2 closer. Swatch = each temperature's white point.
 <br><small>Raw model temperature (as-shot + predicted delta), before scene-prior clamp. Approximate white-point swatch for eyeballing only. Local file — not published.</small>
</div>
<table>
 <tr><th>preview</th><th>frame</th><th>as-shot</th><th>photographer</th><th>V2</th><th>V4</th></tr>
 {''.join(cell(r) for r in rows)}
</table>"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html)
    _log(f"median |err| V2 {v2_med:.0f}K -> V4 {v4_med:.0f}K · V4 closer {v4_wins}/{len(rows)}")
    _log(f"wrote {OUT_HTML}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
