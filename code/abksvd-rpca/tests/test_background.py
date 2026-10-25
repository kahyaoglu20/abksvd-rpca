"""The separation stage: bootstrap, self-repair, protection, resolution changes, stabilisation."""
import numpy as np

from abksvd.imaging import align_to, block_mean, phase_correlation, translate
from abksvd.pipeline.background import BackgroundConfig, BackgroundModel
from abksvd.types import Detection, DetectionSource


def scene(rng, h=96, w=128):
    yy, xx = np.mgrid[0:h, 0:w]
    base = 0.4 + 0.2 * np.sin(xx / 9.0) * np.cos(yy / 13.0)
    return base.astype(np.float32), lambda: (base + 0.01 * rng.standard_normal((h, w))).astype(np.float32)


def run(model, frames, protect=None):
    out = None
    for f in frames:
        out = model.step(f, protect=protect)
    return out


def test_bootstrap_then_tracking_with_clean_residual():
    rng = np.random.default_rng(0)
    base, sample = scene(rng)
    m = BackgroundModel(BackgroundConfig(max_pixels=20_000, bootstrap_frames=8, bootstrap_stride=1))
    phases = [m.step(sample()).phase for _ in range(12)]
    assert phases[0] == "bootstrap" and phases[-1] == "tracking"
    st = m.step(sample())
    assert abs(np.median(np.abs(st.residual)) - 0.01 * 0.674) < 0.003
    assert abs(st.sigma - 0.01) < 0.003


def test_scene_change_triggers_relearning():
    rng = np.random.default_rng(1)
    base, sample = scene(rng)
    m = BackgroundModel(BackgroundConfig(bootstrap_frames=6, bootstrap_stride=1, scene_change_frames=2))
    run(m, [sample() for _ in range(10)])
    events = []
    for _ in range(3):
        events += m.step(sample() + 0.3, foreground_fraction=0.9).events
    assert any(k == "scene_change" for k, _ in events)
    assert m.subspace is None or m.step(sample()).phase == "bootstrap"


def test_protected_object_stays_visible_while_unprotected_one_is_absorbed():
    rng = np.random.default_rng(2)
    base, sample = scene(rng)
    m = BackgroundModel(BackgroundConfig(bootstrap_frames=6, bootstrap_stride=1, release_frames=30,
                                         forgetting=0.9))
    run(m, [sample() for _ in range(10)])
    box = (20.0, 20.0, 40.0, 40.0)
    for _ in range(150):
        f = sample()
        f[20:40, 20:40] = 0.95                   # a stopped car, protected by its track
        f[60:80, 80:100] = 0.95                  # a parked car nobody tracks
        st = m.step(f, protect=[box])
    assert np.median(st.residual[22:38, 22:38]) > 0.3
    assert np.median(np.abs(st.residual[62:78, 82:98])) < 0.05


def test_ghost_is_recognised_and_healed():
    rng = np.random.default_rng(3)
    base, sample = scene(rng)
    m = BackgroundModel(BackgroundConfig(bootstrap_frames=6, bootstrap_stride=1))
    frames = []
    for _ in range(10):                          # an object present throughout the bootstrap …
        f = sample()
        f[30:50, 40:70] = 0.05
        frames.append(f)
    run(m, frames)
    st = m.step(sample())                        # … has left: the model still contains it
    assert np.median(np.abs(st.residual[32:48, 42:68])) > 0.2
    ghost = Detection((40.0, 30.0, 70.0, 50.0), 1.0, DetectionSource.MOTION, area=600.0)
    real, errors = m.screen([ghost])
    assert errors == [ghost] and not real
    for _ in range(80):
        st = m.step(sample())
    assert np.median(np.abs(st.residual[32:48, 42:68])) < 0.03


def test_grid_rescale_keeps_the_learned_model():
    rng = np.random.default_rng(4)
    base, sample = scene(rng, 96, 128)
    m = BackgroundModel(BackgroundConfig(max_pixels=20_000, bootstrap_frames=6, bootstrap_stride=1))
    run(m, [sample() for _ in range(10)])
    assert m.factor == 1
    m.set_grid_scale(2)
    st = m.step(sample())
    assert st.phase == "tracking" and st.grid == (48, 64)
    assert np.median(np.abs(st.residual)) < 0.02     # no re-learning needed


def test_phase_correlation_and_alignment_recover_subpixel_jitter():
    rng = np.random.default_rng(5)
    img = block_mean(rng.random((240, 320)).astype(np.float32), 1)
    img = translate(np.cumsum(np.cumsum(img, 0), 1) % 1.0, 0, 0)[0]   # textured, aperiodic
    shifted, _ = translate(img, 3.0, -2.0)
    dy, dx, sharp = phase_correlation(img, shifted, 6)
    assert abs(dy - 3.0) < 0.2 and abs(dx + 2.0) < 0.2 and sharp > 5
    ref = block_mean(img, 2)
    aligned, invalid, (gy, gx), _ = align_to(ref, translate(img, 1.0, 2.0)[0], 2, 3)
    assert abs(gy - 0.5) < 0.1 and abs(gx - 1.0) < 0.1
    inner = ~invalid
    inner[:3], inner[-3:], inner[:, :3], inner[:, -3:] = False, False, False, False
    assert np.abs(aligned - ref)[inner].mean() < 0.02
