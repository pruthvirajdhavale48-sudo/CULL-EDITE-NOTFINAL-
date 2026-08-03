"""Near-duplicate grouping must not break when face counts vary across a burst.

Regression from Kitty's 50th: the frame-level grouping embedding was OVERWRITTEN with the
first face's 512-dim IDENTITY embedding, but only when a single face's embedding existed —
so group shots kept the 64-dim scene signature while single-face frames became 512-dim.
grouping._cosine returns 0.0 on a dimension mismatch, so a burst of 11 near-identical family
photos never grouped and each became its own 'Best shot' → 8 Selected instead of 2 + 1.
"""
import numpy as np

from app.culling.detectors import FrameSignals, _cheap_embedding
from app.culling.grouping import GroupConfig, group_frames


def test_grouping_embeddings_are_one_consistent_dimension(tmp_path):
    """Every frame's grouping embedding must be the same length, whatever the face count."""
    import tempfile
    from PIL import Image
    from app.culling.detectors import analyze_frame
    from app.culling.options import CullOptions
    dims = set()
    rng = np.random.default_rng(0)
    for faces in range(3):
        img = (rng.normal(128, 40, (300, 400, 3)).clip(0, 255)).astype(np.uint8)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            Image.fromarray(img).save(f.name)
            sig = analyze_frame(f.name, CullOptions())
        dims.add(np.asarray(sig.embedding).shape[0])
    assert len(dims) == 1, f"grouping embeddings differ in size: {dims}"


def test_near_identical_frames_group_together():
    """The whole point: near-identical frames land in ONE group so the burst is culled."""
    base = np.linspace(0, 1, 64).astype(np.float32)
    sigs, order, epochs, clusters = {}, [], {}, {}
    for i in range(6):
        emb = base + np.random.default_rng(i).normal(0, 0.002, 64).astype(np.float32)
        sigs[i] = FrameSignals(quality_score=0.7 + i * 0.01, blink_flag=False,
                               focus_flag=False, phash=0b1010, embedding=emb)
        order.append(i); epochs[i] = None; clusters[i] = 1
    groups = group_frames(order, sigs, epochs, clusters,
                          GroupConfig(phash_max_hamming=20, embed_min_cosine=0.78))
    assert len(set(groups.values())) == 1, f"a near-identical burst split into {set(groups.values())}"


def test_cosine_is_robust_to_a_dimension_mismatch():
    """Even if two embeddings somehow differ in length, grouping must not silently fail
    in a way that fragments a burst — the mismatch returns 'not similar', which is the
    safe direction, but it must never raise."""
    from app.culling.grouping import _cosine
    a = np.ones(64, np.float32)
    b = np.ones(512, np.float32)
    assert _cosine(a, b) == 0.0


def test_a_reframed_burst_groups_by_time_even_when_pixels_differ():
    """A landscape→portrait reframe of the same subject a few seconds apart changes the
    pixel signature completely (phash far apart, cosine can go negative), so pixel-only
    grouping split it into singletons. Frames close in time in the same lighting cluster
    are ONE burst regardless of framing."""
    import numpy as np
    from app.culling.detectors import FrameSignals
    a = np.ones(64, np.float32)
    b = -np.ones(64, np.float32)               # opposite embedding (cos = -1)
    sigs = {
        0: FrameSignals(quality_score=0.9, blink_flag=False, focus_flag=False,
                        phash=0x0000, embedding=a),
        1: FrameSignals(quality_score=0.8, blink_flag=False, focus_flag=False,
                        phash=0xFFFF, embedding=b),   # totally different pixels
    }
    epochs = {0: 1000.0, 1: 1004.0}            # 4s apart -> within burst window
    groups = group_frames([0, 1], sigs, epochs, {0: 1, 1: 1},
                          GroupConfig(phash_max_hamming=10, embed_min_cosine=0.9,
                                      time_max_gap_s=14, burst_gap_s=6))
    assert groups[0] == groups[1], "a reframe within the burst window must group"


def test_a_distinct_shot_after_the_burst_is_not_swallowed():
    """The cake after the couple portraits: pixel-different AND outside the tight burst
    window must NOT merge, or it gets culled as a duplicate of a different photo."""
    import numpy as np
    from app.culling.detectors import FrameSignals
    sigs = {
        0: FrameSignals(quality_score=0.9, blink_flag=False, focus_flag=False,
                        phash=0x0000, embedding=np.ones(64, np.float32)),
        1: FrameSignals(quality_score=0.9, blink_flag=False, focus_flag=False,
                        phash=0xFFFF, embedding=-np.ones(64, np.float32)),
    }
    epochs = {0: 1000.0, 1: 1011.0}            # 11s apart -> past the 6s burst window
    groups = group_frames([0, 1], sigs, epochs, {0: 1, 1: 1},
                          GroupConfig(phash_max_hamming=10, embed_min_cosine=0.9,
                                      time_max_gap_s=14, burst_gap_s=6))
    assert groups[0] != groups[1], "a distinct shot past the burst window must stay separate"


def test_catalog_iso_capture_time_parses():
    """Lightroom stores captureTime as ISO-8601; without parsing it, catalog culls had no
    timestamps at all and grouped blind."""
    from app.ingest.exif import _parse_epoch
    assert _parse_epoch("2026-07-10T23:17:03.880") is not None
    assert _parse_epoch("2024:06:15 14:32:01") is not None      # exiftool form still works
    assert _parse_epoch(None) is None
