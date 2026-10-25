"""CDnet evaluation follows the official rules (labels, temporal ROI, category means)."""
import math
import os

import numpy as np
import pytest

from abksvd.eval import cdnet


def test_confusion_follows_label_semantics():
    gt = np.array([[255, 255, 0, 50, 85, 170, 0, 50]], np.uint8)
    out = np.array([[255, 0, 255, 255, 255, 255, 0, 0]], np.uint8)
    tp, fp, fn, tn, se = cdnet.confusion(out, gt)
    assert (tp, fn) == (1, 1)                  # motion pixels
    assert fp == 2 and tn == 2                 # static + shadow are negatives; 85/170 ignored
    assert se == 1                             # shadow marked as motion


def test_grey_output_levels_are_ignored_and_booleans_mapped():
    gt = np.array([[255, 0, 255, 0]], np.uint8)
    grey = np.array([[128, 128, 255, 0]], np.uint8)
    assert cdnet.confusion(grey, gt).tolist() == [1, 0, 0, 1, 0]
    assert cdnet.confusion(np.array([[True, False, True, True]]), gt).tolist() == [2, 1, 0, 1, 0]
    assert cdnet.confusion(np.array([[1, 0, 1, 1]], np.uint8), gt).tolist() == [2, 1, 0, 1, 0]


def test_metrics_match_official_formulas():
    m = cdnet.metrics(np.array([30, 10, 20, 940, 0]))
    assert m["recall"] == pytest.approx(0.6)
    assert m["precision"] == pytest.approx(0.75)
    assert m["fmeasure"] == pytest.approx(2 * 0.6 * 0.75 / 1.35)
    assert m["pwc"] == pytest.approx(3.0)
    assert m["specificity"] == pytest.approx(940 / 950)
    assert math.isnan(cdnet.metrics(np.array([0, 0, 0, 10, 0]))["recall"])


def test_category_is_mean_of_videos_and_overall_mean_of_categories():
    cms = {("a", "v1"): np.array([10, 0, 0, 90, 0]), ("a", "v2"): np.array([0, 0, 10, 90, 0]),
           ("b", "v3"): np.array([5, 5, 5, 85, 0])}
    s = cdnet.summarise(cms)
    assert s["categories"]["a"]["recall"] == pytest.approx(0.5)      # mean of 1.0 and 0.0, not pooled
    assert s["overall"]["recall"] == pytest.approx((0.5 + 0.5) / 2)


def test_temporal_roi_and_video_listing(tmp_path):
    v = tmp_path / "intermittentObjectMotion" / "toy"
    for sub in ("input", "groundtruth"):
        (v / sub).mkdir(parents=True)
    (v / "ROI.bmp").write_bytes(b"")
    (v / "temporalROI.txt").write_text("3 5\n")
    vids = cdnet.list_videos(str(tmp_path))
    assert len(vids) == 1 and (vids[0].first, vids[0].last) == (3, 5)
    frames = {f"bin{i:06d}.png": np.full((2, 2), 255, np.uint8) for i in range(1, 7)}
    gts = {f"gt{i:06d}.png": np.array([[255, 0], [85, 255]], np.uint8) for i in range(1, 7)}
    store = {**{str(tmp_path / "out" / k): a for k, a in frames.items()},
             **{str(v / "groundtruth" / k): a for k, a in gts.items()}}
    cm = cdnet.evaluate_video(vids[0], str(tmp_path / "out"), read=lambda p: store[str(p)])
    assert cm.tolist() == [6, 3, 0, 0, 0]       # frames 3..5 only, 2 TP + 1 FP each


def test_upsample_covers_border():
    up = cdnet.upsample_mask(np.array([[1, 0], [0, 1]], bool), 3, (7, 8))
    assert up.shape == (7, 8)
    assert up[6, 7] and up[0, 0] and not up[0, 5]


def test_age_profile_bins_recall_by_foreground_age_and_ghosts_by_time_since_departure():
    # One pixel: motion for frames 1-4 (scored 2-6), then static. The detector keeps it for
    # two frames only (absorption), then marks it for one frame after departure (a ghost).
    v = cdnet.Video("c", "v", "/v", 2, 6)
    gt = {1: 255, 2: 255, 3: 255, 4: 255, 5: 0, 6: 0}
    out = {2: 255, 3: 0, 4: 0, 5: 255, 6: 0}
    norm = os.path.normpath
    store = {**{norm(v.gt_file(i)): np.array([[g]], np.uint8) for i, g in gt.items()},
             **{norm(os.path.join("/b", f"bin{i:06d}.png")): np.array([[o]], np.uint8) for i, o in out.items()}}
    prof = cdnet.age_profile(v, "/b", fps=1.0, bins_s=(0, 2, 3, 10), read=lambda p: store[norm(p)])
    assert prof["tp"].tolist() == [0, 1, 0]          # age 2 (frame 2) detected
    assert prof["fn"].tolist() == [0, 0, 2]          # ages 3 and 4 (bin [3, 10) s) missed: absorbed
    assert prof["fp"].tolist() == [1, 0, 0]          # one frame after departure: ghost
    assert prof["tn"].tolist() == [0, 1, 0]          # two frames after departure: clean
