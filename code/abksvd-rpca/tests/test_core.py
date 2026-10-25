"""Mathematical core: each test checks a property the theory guarantees."""
import numpy as np
import pytest

from abksvd.core import (
    BlockKrylovSVD, RobustSubspace, firm, gaussian_threshold, hard, norm_ppf, pcp, robust_sigma,
    scad, soft, svd_exact, svd_gram,
)


def low_rank_plus_sparse(m=400, n=60, rank=3, density=0.05, seed=0):
    rng = np.random.default_rng(seed)
    L = rng.standard_normal((m, rank)) @ rng.standard_normal((rank, n))
    S = np.zeros((m, n))
    mask = rng.random((m, n)) < density
    S[mask] = rng.choice([-1, 1], mask.sum()) * rng.uniform(5, 10, mask.sum())
    return L, S


# ---------------------------------------------------------------- proximal maps

@pytest.mark.parametrize("op, kw", [(soft, {}), (firm, {"gamma": 3.0}), (scad, {"a": 3.7}), (hard, {})])
def test_prox_is_a_minimiser(op, kw):
    """prox(x) must minimise ½(z−x)² + φ(z) over a dense grid of candidates z."""
    t = 0.7
    penalties = {
        soft: lambda z: t * np.abs(z),
        hard: lambda z: 0.5 * t * t * (z != 0),
        firm: lambda z: np.where(np.abs(z) <= 3 * t, t * np.abs(z) - z * z / 6, 1.5 * t * t),
        scad: lambda z: np.where(
            np.abs(z) <= t, t * np.abs(z),
            np.where(np.abs(z) <= 3.7 * t, (2 * 3.7 * t * np.abs(z) - z * z - t * t) / (2 * 2.7),
                     t * t * 4.7 / 2)),
    }
    phi = penalties[op]
    grid = np.linspace(-6, 6, 24001)
    for x in np.linspace(-5, 5, 41):
        z = float(op(np.array([x]), t, **kw)[0])
        best = np.min(0.5 * (grid - x) ** 2 + phi(grid))
        assert 0.5 * (z - x) ** 2 + float(phi(np.array([z]))[0]) <= best + 1e-6


def test_firm_is_unbiased_for_strong_entries():
    x = np.array([10.0, -10.0])
    np.testing.assert_allclose(firm(x, 1.0), x)
    np.testing.assert_allclose(soft(x, 1.0), [9.0, -9.0])


def test_complex_prox_preserves_phase():
    z = np.array([3 + 4j, 0.1 + 0.1j])
    out = soft(z, 1.0)
    assert out[1] == 0
    np.testing.assert_allclose(np.angle(out[0]), np.angle(z[0]))
    np.testing.assert_allclose(abs(out[0]), 4.0)


def test_weighted_threshold_broadcasts():
    x = np.ones((2, 3)) * 2.0
    t = np.array([[0.5, 1.0, 3.0], [0.0, 2.0, 1.5]])
    np.testing.assert_allclose(soft(x, t), np.maximum(2.0 - t, 0.0))


# ------------------------------------------------------------------- statistics

def test_robust_sigma_ignores_outliers():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(200_000) * 2.0
    x[:40_000] = 1e3                      # 20 % gross outliers
    assert np.std(x) > 300                # the classical estimate is destroyed …
    assert 1.5 < robust_sigma(x) < 3.0    # … the MAD shifts a little and never explodes
    assert abs(robust_sigma(rng.standard_normal(100_000) * 2.0) - 2.0) < 0.03


def test_norm_ppf_matches_known_quantiles():
    for p, z in [(0.5, 0.0), (0.975, 1.959963984540054), (1e-6, -4.753424308822899)]:
        assert abs(norm_ppf(p) - z) < 1e-9
    assert abs(gaussian_threshold(1e-4) - 3.890591886413095) < 1e-9


# ---------------------------------------------------------------- partial SVDs

@pytest.mark.parametrize("shape", [(500, 40), (40, 500)])
def test_gram_svd_matches_lapack(shape):
    rng = np.random.default_rng(2)
    A = rng.standard_normal(shape)
    ref, got = svd_exact(A, 5), svd_gram(A, 5)
    np.testing.assert_allclose(got.s, ref.s, rtol=1e-10)
    np.testing.assert_allclose((got.U * got.s) @ got.Vt, (ref.U * ref.s) @ ref.Vt, atol=1e-8)


def test_block_krylov_adapts_depth_to_the_spectrum():
    rng = np.random.default_rng(3)
    U, _ = np.linalg.qr(rng.standard_normal((800, 50)))
    V, _ = np.linalg.qr(rng.standard_normal((300, 50)))

    def matrix(decay):
        return (U * decay) @ V.T

    easy = matrix(np.r_[[100, 50, 25], np.full(47, 0.1)])
    hard_ = matrix(np.r_[[10, 9.8, 9.6], np.linspace(9.4, 0.1, 47)])
    solver = BlockKrylovSVD(oversample=4, depth_max=8, tol=1e-6)
    out_easy, out_hard = solver(easy, 3), solver(hard_, 3)
    np.testing.assert_allclose(out_easy.s, [100, 50, 25], rtol=1e-6)
    assert out_hard.passes > out_easy.passes
    np.testing.assert_allclose(out_hard.s, svd_exact(hard_, 3).s, rtol=1e-3)


def test_block_krylov_warm_start_converges_in_one_block():
    rng = np.random.default_rng(4)
    A = rng.standard_normal((600, 3)) @ rng.standard_normal((3, 200)) + 0.01 * rng.standard_normal((600, 200))
    solver = BlockKrylovSVD(oversample=2, depth_max=6, tol=1e-6)
    cold = solver(A, 3)
    warm = solver(A, 3, warm=cold.Vt.T)
    assert warm.passes <= cold.passes
    np.testing.assert_allclose(warm.s, cold.s, rtol=1e-6)


# ---------------------------------------------------------------------- PCP

@pytest.mark.parametrize("svd", ["gram", "krylov"])
def test_pcp_exact_recovery(svd):
    L0, S0 = low_rank_plus_sparse()
    res = pcp(L0 + S0, svd=svd, tol=1e-7, max_iter=200)
    assert res.converged
    assert res.rank == 3
    assert np.linalg.norm(res.L - L0) / np.linalg.norm(L0) < 1e-4
    assert np.linalg.norm(res.S - S0) / np.linalg.norm(S0) < 1e-4


def test_pcp_is_scale_equivariant():
    L0, S0 = low_rank_plus_sparse(seed=5)
    a = pcp(L0 + S0, tol=1e-6)
    b = pcp(1e-3 * (L0 + S0), tol=1e-6)
    np.testing.assert_allclose(b.L, 1e-3 * a.L, rtol=1e-6, atol=1e-9)


def test_pcp_budget_returns_anytime_iterate():
    L0, S0 = low_rank_plus_sparse(m=2000, n=100)
    res = pcp(L0 + S0, tol=1e-12, budget_s=0.0)
    assert res.iterations == 1 and not res.converged


# --------------------------------------------------------- online subspace

def test_online_subspace_separates_and_tracks_drift():
    """Bootstrap with PCP, then track: the background error stays below sensor noise."""
    rng = np.random.default_rng(6)
    d, T, noise = 3000, 400, 0.05
    base, _ = np.linalg.qr(rng.standard_normal((d, 2)))

    def sample(t):
        bg = base @ np.array([30.0 + 5 * np.sin(t / 15), 8.0 * np.cos(t / 40)])
        fg = np.zeros(d)
        fg[rng.choice(d, 60, replace=False)] = 3.0       # 2 % sparse foreground
        return bg, bg + noise * rng.standard_normal(d) + fg

    boot = np.column_stack([sample(t)[1] for t in range(30)])
    seed = pcp(boot)
    tracker = RobustSubspace(d, rank_max=4, forgetting=0.97, dtype=np.float64)
    tracker.seed(seed.U, seed.s, noise=robust_sigma(boot - seed.L))

    rms_err = []
    for t in range(30, T):
        bg, x = sample(t)
        proj = tracker.step(x)
        rms_err.append(np.linalg.norm(proj.background - bg) / np.sqrt(d))
    assert tracker.rank == 2
    # The subspace estimate is noise-limited (Davis–Kahan); what matters downstream
    # is that the background error is well below the per-pixel noise.
    assert np.median(rms_err) < 0.5 * noise
    assert abs(tracker.noise - noise) < 0.2 * noise
    assert tracker.orthogonality_error() < 1e-6
    assert 0.0 <= tracker.separability < 0.3


def test_protected_pixels_do_not_leak_into_background():
    rng = np.random.default_rng(7)
    d = 2000
    base = np.full(d, 1.0)
    tracker = RobustSubspace(d, rank_max=2, forgetting=0.9, dtype=np.float64)
    for _ in range(30):
        tracker.step(base + 0.01 * rng.standard_normal(d))
    protect = np.zeros(d, bool)
    protect[:400] = True                                  # a large stopped object
    for _ in range(200):
        x = base + 0.01 * rng.standard_normal(d)
        x[:400] = 5.0
        proj = tracker.step(x, protect=protect)
    # The object is still fully visible in the residual: it was never learned.
    assert np.median(proj.residual[:400]) > 3.5
    assert np.abs(np.median(proj.residual[400:])) < 0.05
