# Algorithms

Notation: a frame on the work grid is a vector `x ∈ ℝᵈ`; the background
model is an orthonormal basis `U ∈ ℝᵈˣʳ` with singular values `σ₁ ≥ … ≥ σᵣ`.

## 1. Principal Component Pursuit (slow timescale)

    minimise ‖L‖_* + λ‖W ∘ S‖₁   subject to   L + S = M

solved by the inexact augmented Lagrangian method (Lin, Chen & Ma 2010):

    L ← SVT_{1/μ}(M − S + Y/μ)
    S ← prox_{λW/μ}(M − L + Y/μ)
    Y ← Y + μ(M − L − S),   μ ← min(ρμ, μ̄)

* `λ = 1/√max(m, n)` (Candès et al. 2011): dimensionless, so the problem is
  scale-equivariant. `W` optionally reweights the penalty per entry.
* `Y₀ = M / max(‖M‖₂, ‖M‖∞/λ)` is dual-feasible; `μ₀ = 1.25/‖M‖₂`, `ρ = 1.6`.
* The number of singular triplets requested is predicted from the last
  iteration (Lin et al.): `k ← r + 1` if fewer than requested survived the
  threshold, else `r + 5 % of n`.
* Stop at `‖M − L − S‖_F / ‖M‖_F < 10⁻⁴`, or when an optional time budget
  runs out (the result is flagged unconverged).

### Partial SVD backends

* **Gram (snapshot).** For `m ≫ n`, eigendecompose `G = MᴴM` (n×n, built in
  double precision); `σ = √λ(G)`, `U = MV/σ`. Exact for the singular values a
  threshold keeps (those above `√ε·σ₁`). Bootstrapping 16 frames of 19 200
  pixels costs one 19 200×16 product.
* **Block Krylov with adaptive depth.** Expand
  `span{AΩ, (AAᴴ)AΩ, …}` one block at a time; after each block a
  Rayleigh–Ritz step gives the top-k estimates; stop when they move by less
  than `tol` (relative). Convergence speed is governed by `σₖ/σₖ₊₁`, so easy
  spectra stop after one block and hard ones earn more. Each block is
  orthogonalised twice against the basis and **deflated**: directions whose
  surviving norm is at rounding level are dropped, otherwise QR would
  normalise noise into non-orthogonal vectors and the Ritz values would
  exceed the true singular values. The previous call's right singular vectors
  seed the next call (warm start).
* **Dispatch.** Gram when the short side ≤ 128, Krylov otherwise.

## 2. Online robust subspace (fast timescale)

Per frame, with protected pixel set `P` (confirmed tracks, invalid borders):

1. **Robust projection** — two alternations of

       v ← argmin ‖(x − s − Uᵣv)_Ω‖²,   Ω = complement of P
       s ← prox_{κσ̂}(x − Uᵣv),           σ̂ = 1.4826 · MAD(x − Uᵣv)

   With `U` orthonormal the masked normal matrix is `I − U_PᵀU_P`, so the cost
   scales with the protected area, not the frame.
2. **Foreground-aware update.** Build the cleaned column `c = x − s`; replace
   outliers (`|e| > κσ̂`), a one-cell halo around them, and `P` by the fit
   `Uᵣv`; but learn *stale* unprotected outliers raw (see §4). Then Brand's
   incremental SVD with energy forgetting `f`:

       p = Uᵀc,  q = c − Up,  ρ = ‖q‖
       K = [ √f·diag(σ)  p ; 0  ρ ]  = Ũ Σ̃ Ṽᵀ
       U ← [U  q/ρ] Ũ,  σ ← diag(Σ̃)   (truncated to r_max)

   Every 64 updates, `U` is re-orthonormalised (QR, then SVD of `R·diag(σ)`
   so the represented matrix is unchanged).
3. **Rank.** A component counts if
   `σᵢ > 1.5 · σ̂_noise · (√d + √n_eff)`, `n_eff = 1/(1 − f)` — the
   Marchenko–Pastur edge of a noise-only window.

Cost: `O(d·r²)` per frame. Accuracy is noise-limited by Davis–Kahan:
the subspace angle is of order `‖E‖ / (σᵣ − σᵣ₊₁)`, so weak background
components need longer memory (`f` closer to 1).

## 3. Detection

* **Evidence.** `z = |x − b| / s_p` (or one-sided), where `s_p` is the
  per-pixel noise scale: `s_p² = EMA(min(e_p², 64σ̂²))`, initialised from the
  per-pixel MAD of the bootstrap residual and never below the global `σ̂` or
  the modality's physical floor. Pixels under moving tracks are not
  updated, so traffic does not desensitise a road; stationary flicker raises
  its own threshold.
* **Threshold.** `κ = Φ⁻¹(1 − P_fa/2)` for two-sided Gaussian noise
  (one-sided and Rayleigh variants for polarised and complex data).
* **CA-CFAR** (radar): local mean of `z²` over a training ring around a guard
  band, via integral images; `α = N(P_fa^(−1/N) − 1)`, exact for exponential
  power, recomputed per cell from the actual `N` at borders.
* **Blobs.** Dilate by `merge_radius` to group fragments, label, and compute
  statistics on the *undilated* support with `bincount`/`reduceat`.
* **Score.** Matched-filter z `z* = max(peak, Σz/√area)`; score
  `1 − cells · P(|N| > z*)`, clipped to [0, 1]: the probability that no
  noise-only cell anywhere on the grid would reach it.
* **Centre covariance.** Spatial variance over collected evidence
  `Var/Σz²` plus grid quantisation `1/12`, scaled to sensor pixels.

## 4. Screening model errors

A blob is not an object, and its region is released for immediate
learning, if:

* **Ghost.** Contrast across the box outline (median just inside minus
  median just outside) is larger in the model `b` than in the frame `x`
  (`ratio > 1.8`). A departed object leaves its outline in the model only.
* **Illumination.** On textured ground, the normalised cross-correlation of
  `x` and `b` exceeds 0.9 (structure preserved, only brighter or darker); on
  plain ground, the residual is a smooth bump (`edge energy < 0.12 × mean |e|`).
* **Scene change.** The blob covers more than `max_object_fraction` of the view.
  If more than `scene_change_fraction` of the grid is foreground for
  `scene_change_frames` frames, the whole model re-bootstraps.

Unprotected pixels that remain outliers for `release_frames` are learned raw:
a car that parks becomes background.

## 5. Stabilisation

Coarse: Hann-windowed phase correlation on the grid, sub-pixel peak by
Foroosh's closed form `δ = c₁/(c₁ + c₀)` (a parabola is biased toward
integers). Fine: two Lucas–Kanade steps — linearise `x_aligned − ref ≈ ∇ref·δ`,
solve the 2×2 normal equations with pixels beyond 3 MAD trimmed (movers).
The correction is applied at **full resolution** (exact integer roll when
within 0.15 px of an integer, Fourier shift otherwise) and re-pooled: a
fractional shift of a box-filtered grid is aliased.

## 6. Tracking

* **Motion model.** Constant velocity, white acceleration noise
  `q = accel_std²`, `Δt` from sensor timestamps; Joseph-form update.
* **Cost.** `d² + ln|S| − 4·IoU`, where `d²` is the Mahalanobis distance of a
  detection centre and `S = HPHᵀ + R`. The `ln|S|` term is the price of
  uncertainty: without it a long-coasting track, whose covariance has grown,
  looks close to everything and steals detections.
* **Gates.** χ² (`d² ≤ 13.8`, 99.9 % for 2 dof) *and* a physical reach of
  `max(3 × size, 24 px)`; or `IoU > 0.3`.
* **Two stages.** Confident detections against all tracks (Hungarian); weak
  ones only against established tracks. Unmatched confident detections spawn
  tentative tracks.
* **Lifecycle.** Tentative → confirmed after `n_init` hits; tentative dies on
  its first miss; confirmed coasts up to `max_coast_s`, or until its centre
  leaves the view; repeated empty model looks → rejected (kept to absorb
  its own detections, never reported).

## 7. Scheduling vision models

Candidates per frame: **verify** (unverified tracks with ≥ 2 hits; highest
priority), **refresh** (verified tracks not looked at for `reverify_s`, more
urgent when the class is uncertain), **sweep** (full view every
`keyframe_s · level_scale / (1 + difficulty)` seconds). Overlapping crops
merge. Jobs are taken greedily by `priority / estimated_cost` while the
**token bucket** allows: each frame deposits `budget_frac × frame period`,
capacity `burst_frames` deposits. Estimated costs are exponential averages
of measured latencies per job kind.

Fusion: motion and model detections that overlap (IoU ≥ 0.2 or centre inside)
merge; confidence `1 − (1 − p_m)(1 − p_a)`; box and class from the model.

## 8. Governor

Utilisation `u = EMA(frame busy time / frame period)`. Step one level
cheaper after `down_frames` frames with `u > 0.9`, or immediately at
`throttle_c`; one level richer after `up_hold_s` seconds with `u < 0.6` and
temperature below `resume_c`; at most one change per `cooldown_s`. Levels are
coherent bundles (grid scale, update cadence, model looks, sweeps, frame
stride), so every step has a predictable effect.

## References

* E. Candès, X. Li, Y. Ma, J. Wright. *Robust principal component analysis?* JACM 2011.
* Z. Lin, M. Chen, Y. Ma. *The augmented Lagrange multiplier method for exact recovery of corrupted low-rank matrices.* 2010.
* C. Musco, C. Musco. *Randomized block Krylov methods for stronger and faster approximate SVD.* NeurIPS 2015.
* M. Brand. *Incremental singular value decomposition of uncertain data with missing values.* ECCV 2002.
* J. He, L. Balzano, A. Szlam. *Incremental gradient on the Grassmannian for online foreground and background separation (GRASTA).* CVPR 2012.
* H. Foroosh, J. Zerubia, M. Berthod. *Extension of phase correlation to subpixel registration.* IEEE TIP 2002.
* Y. Zhang et al. *ByteTrack: multi-object tracking by associating every detection box.* ECCV 2022.
* K. Bernardin, R. Stiefelhagen. *Evaluating multiple object tracking performance: the CLEAR MOT metrics.* 2008.
* E. Ristani et al. *Performance measures and a data set for multi-target, multi-camera tracking (IDF1).* 2016.
* Z. Wang, A. Bovik, H. Sheikh, E. Simoncelli. *Image quality assessment: from error visibility to structural similarity.* IEEE TIP 2004.
