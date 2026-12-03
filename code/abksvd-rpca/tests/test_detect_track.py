"""Detection statistics and tracking behaviour."""
import math

import numpy as np

from abksvd.detect import DetectorConfig, MotionDetector, blob_stats, ca_cfar, dilate, label
from abksvd.detect.components import _label_numpy
from abksvd.track import Tracker, TrackerConfig, assign, iou_matrix
from abksvd.types import Detection, DetectionSource, TrackState


# --------------------------------------------------------------- detection

def test_threshold_detector_meets_its_false_alarm_rate():
    rng = np.random.default_rng(0)
    det = MotionDetector(DetectorConfig(pfa=1e-3, merge_radius=0))
    fired = sum(det.detect(rng.standard_normal((200, 200)), 1.0).mask.sum() for _ in range(10))
    expected = 1e-3 * 200 * 200 * 10
    assert 0.7 * expected < fired < 1.3 * expected


def test_ca_cfar_meets_its_false_alarm_rate_on_exponential_power():
    rng = np.random.default_rng(1)
    power = rng.exponential(1.0, (300, 300)) * np.linspace(1, 20, 300)[None, :]   # non-homogeneous floor
    hits, _ = ca_cfar(power, pfa=1e-3, guard=1, train=4)
    rate = hits.mean()
    assert 0.5e-3 < rate < 2e-3


def test_numpy_labelling_matches_scipy():
    rng = np.random.default_rng(2)
    mask = rng.random((60, 80)) < 0.35
    for conn in (4, 8):
        ours, n_ours = _label_numpy(mask, conn)
        ref, n_ref = label(mask, conn, use_scipy=True)
        assert n_ours == n_ref
        # Same partition up to label renaming.
        pairs = {(a, b) for a, b in zip(ours[mask], ref[mask])}
        assert len(pairs) == n_ref


def test_blob_statistics_are_exact():
    labels = np.zeros((10, 10), np.int32)
    labels[2:4, 3:6] = 1
    z = np.zeros((10, 10))
    z[2:4, 3:6] = [[1, 2, 1], [1, 2, 1]]
    b = blob_stats(labels, 1, z)
    assert (b.x0[0], b.y0[0], b.x1[0], b.y1[0]) == (3, 2, 6, 4)
    assert b.area[0] == 6 and b.peak[0] == 2
    assert math.isclose(b.cx[0], 4.0) and math.isclose(b.cy[0], 2.5)


def test_detector_scores_reflect_significance_and_scale_boxes():
    rng = np.random.default_rng(3)
    res = rng.standard_normal((100, 100)) * 0.1
    res[40:44, 50:56] += 1.2                      # 12 σ target
    out = MotionDetector().detect(res, 0.1, scale=(2.0, 2.0))
    strong = [d for d in out.detections if d.score > 0.99]
    assert len(strong) == 1
    x0, y0, x1, y1 = strong[0].bbox
    assert (x0, y0, x1, y1) == (100.0, 80.0, 112.0, 88.0)


def test_dilate_grows_by_radius():
    m = np.zeros((7, 7), bool)
    m[3, 3] = True
    assert dilate(m, 1).sum() == 9 and dilate(m, 2).sum() == 25


# ----------------------------------------------------------------- tracking

def det(x, y, s=10.0, score=0.9, source=DetectionSource.MOTION, label=None):
    return Detection((x - s / 2, y - s / 2, x + s / 2, y + s / 2), score, source, label=label,
                     cov=np.eye(2))


def test_assignment_respects_gate():
    cost = np.array([[0.1, 5.0], [5.0, 0.2]])
    pairs, ur, uc = assign(cost, max_cost=1.0)
    assert sorted(pairs) == [(0, 0), (1, 1)] and not ur and not uc
    pairs, ur, uc = assign(np.full((2, 2), 9.0), max_cost=1.0)
    assert not pairs and ur == [0, 1]


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[5, 5, 15, 15], [20, 20, 30, 30]], float)
    np.testing.assert_allclose(iou_matrix(a, b), [[25 / 175, 0.0]])


def test_crossing_targets_keep_their_identities():
    trk = Tracker(TrackerConfig(n_init=2))
    ids = None
    for k in range(60):
        t = k / 30
        dets = [det(20 + 120 * t, 50 + 20 * t), det(260 - 120 * t, 50 + 20 * t)]
        views = trk.update(dets, t)
        confirmed = sorted((v for v in views if v.state is TrackState.CONFIRMED), key=lambda v: v.bbox[0])
        if k == 5:
            ids = [v.id for v in confirmed]
    final = {v.id: v.bbox[0] for v in views}
    # Target A (started left) is now on the right, and kept its id.
    assert len(ids) == 2 and final[ids[0]] > final[ids[1]]


def test_tentative_tracks_die_fast_and_confirmed_ones_coast():
    trk = Tracker(TrackerConfig(n_init=3, max_coast_s=0.5))
    trk.update([det(50, 50)], 0.0)
    assert trk.update([], 0.04) == []                    # one miss kills a tentative track
    for k in range(5):
        trk.update([det(50 + k, 50)], 0.1 + k * 0.04)
    views = trk.update([], 0.4)
    assert views and views[0].state is TrackState.COASTING
    assert trk.update([], 1.2) == []                     # coasted past max_coast_s


def test_uncertain_coasting_track_does_not_steal_detections():
    trk = Tracker(TrackerConfig(n_init=1, max_coast_s=5.0))
    for k in range(10):                                  # a stable track at x = 100
        trk.update([det(100, 100)], k / 30)
    for k in range(10, 40):                              # a second one appears, the first coasts
        trk.update([det(200, 100)], k / 30)
    views = {v.id: v for v in trk.update([det(200, 100)], 40 / 30)}
    near = [v for v in views.values() if abs((v.bbox[0] + v.bbox[2]) / 2 - 200) < 5]
    assert len(near) == 1 and near[0].hits >= 20         # the detections stayed with their own track


def test_model_verdicts_reject_clutter_and_label_targets():
    trk = Tracker(TrackerConfig(n_init=1, reject_after=2))
    trk.update([det(50, 50), det(150, 50)], 0.0)
    a, b = sorted(trk.views(), key=lambda v: v.bbox[0])
    trk.verify(a.id, False)
    trk.verify(a.id, False)
    trk.verify(b.id, True, "vehicle", 0.9)
    views = {v.id: v for v in trk.update([det(50, 50), det(150, 50)], 0.04)}
    assert a.id not in views                             # rejected: kept internally, never reported
    assert views[b.id].label == "vehicle" and views[b.id].verified is True
    assert any(v.id == a.id for v in trk.views(include_rejected=True))


def test_verification_is_kept_by_default_and_revoked_after_consecutive_misses():
    # Verify-once (default): one confirming look keeps a track verified whatever later looks say.
    # Re-verifying (revoke_after = k): k consecutive empty looks revoke it; a later hit restores it.
    for revoke, expect in ((0, [True, True, True, True]), (2, [True, True, False, True])):
        trk = Tracker(TrackerConfig(n_init=1, reject_after=2, revoke_after=revoke))
        (v,) = trk.update([det(50, 50)], 0.0)
        seen = []
        for t, found in ((0.04, True), (0.08, False), (0.12, False), (0.16, True)):
            trk.verify(v.id, found)
            (view,) = trk.update([det(50, 50)], t)
            seen.append(view.verified)
        assert seen == expect, (revoke, seen)
        assert view.state is TrackState.CONFIRMED          # revocation never rejects a confirmed object


def test_revocation_counts_only_consecutive_misses_and_sweep_hits_reset_it():
    trk = Tracker(TrackerConfig(n_init=1, revoke_after=2))
    (v,) = trk.update([det(50, 50)], 0.0)
    trk.verify(v.id, True)
    trk.verify(v.id, False)
    trk.update([det(50, 50, source=DetectionSource.AI)], 0.04)      # a sweep sees it again
    trk.verify(v.id, False)
    (view,) = trk.update([det(50, 50)], 0.08)
    assert view.verified is True                         # misses were not consecutive


def test_stillness_clock_ignores_jitter_but_restarts_on_travel():
    # A model error's blob jitters in place; its speed estimate spikes, but it goes nowhere.
    # The stillness clock (which ends unverified protection) must keep running for it, or
    # protection of the error never expires. Real travel must restart the clock.
    rng = np.random.default_rng(3)
    tr = Tracker(TrackerConfig(n_init=1))
    t = 0.0
    for _ in range(60):                                   # 2 s of ±3 px jitter on a 20 px blob
        x, y = 100 + rng.uniform(-3, 3), 80 + rng.uniform(-3, 3)
        tr.update([det(x, y, 20)], t)
        t += 1 / 30
    (view,) = tr.views()
    assert view.still_s > 1.9
    tid = view.id
    for k in range(45):                                   # now it drives off, accelerating
        tr.update([det(100 + 0.1 * (k + 1) ** 2, 80, 20)], t)
        t += 1 / 30
    view = next(v for v in tr.views() if v.id == tid)
    assert view.still_s < 0.5


def test_majority_filter_removes_specks_and_keeps_objects():
    from abksvd.detect import majority
    m = np.zeros((20, 20), bool)
    m[2, 2] = True                      # isolated noise pixel
    m[8:16, 8:16] = True                # an object …
    m[11, 11] = False                   # … with a pinhole
    out = majority(m, 3)
    assert not out[2, 2]
    assert out[11, 11]
    assert out[8:16, 8:16].sum() >= 60  # corners may erode, the body stays
    assert not majority(np.zeros((5, 5), bool), 5).any()
    det = MotionDetector(DetectorConfig(pfa=1e-3, median=3, merge_radius=0))
    rng = np.random.default_rng(0)
    noisy = rng.standard_normal((100, 100))
    assert det.detect(noisy, 1.0).mask.sum() < 0.1 * MotionDetector(
        DetectorConfig(pfa=1e-3, merge_radius=0)).detect(noisy, 1.0).mask.sum()
