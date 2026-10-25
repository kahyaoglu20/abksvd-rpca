"""Mathematical core: pure NumPy, no I/O, no configuration objects.

Everything here takes arrays and plain arguments and returns arrays and
small dataclasses, so it can be tested, benchmarked and ported in isolation.
"""
from .noise import gaussian_threshold, noise_singular_edge, norm_ppf, robust_sigma
from .pcp import PCPResult, default_lambda, pcp
from .prox import firm, get_prox, hard, scad, soft
from .subspace import Projection, RobustSubspace
from .svd import BlockKrylovSVD, PartialSVD, PartialSVDSolver, svd_exact, svd_gram

__all__ = [
    "BlockKrylovSVD", "PCPResult", "PartialSVD", "PartialSVDSolver", "Projection", "RobustSubspace",
    "default_lambda", "firm", "gaussian_threshold", "get_prox", "hard", "noise_singular_edge",
    "norm_ppf", "pcp", "robust_sigma", "scad", "soft", "svd_exact", "svd_gram",
]
