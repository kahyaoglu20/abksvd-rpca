# J3 — Baselines: acquisition, validation, fair protocol

*Plan written 2026-10-24.*

## Question
How do online RPCA / robust subspace trackers compare with our method on
CDnet 2014 under the official protocol, and does the absorption law (C1)
explain their behaviour on stopped objects?

## Baselines and sources (authors' code first; re-implementation only if
none is available or it cannot run)
| Method | Why | Source (to verify on download) |
|---|---|---|
| GRASTA (He, Balzano, Szlam 2012) | ℓ1 Grassmannian tracker; soft-like leak | authors' MATLAB; also in LRSLibrary |
| OR-PCA (Feng, Xu, Yan 2013) | stochastic factorised online RPCA | LRSLibrary / authors' code |
| ReProCS / NORST (Narayanamurthy & Vaswani) | provable RST; claims tolerance of occasionally static objects | authors' GitHub (MATLAB) |
| incPCP (Rodríguez & Wohlberg 2016) | incremental PCP, strong on IOM in SPM18 | authors' code (MATLAB/Python) |
| pROST (Seidel et al. 2014) | only online subspace method on the official site | official CDnet result (IOM F 0.4127); code if available |
| Batch PCP (IALM) | offline reference | in `abksvd.core.pcp` |
| Classical: GMM (S&G, Zivkovic), SuBSENSE, PAWCS | context | official site numbers, dated (lit/ §4) |

## Validation (before any CDnet number is used)
1. Read every downloaded source file that will run (no binaries, no pickles).
2. Run each method on its authors' demo or a published toy example and
   reproduce the published qualitative/quantitative behaviour.
3. Sanity check against paper-reported CDnet IOM numbers (SPM18 Table III,
   LRSLibrary-based, non-official protocol): order-of-magnitude agreement
   expected, exact agreement not (different protocol).

## Fair protocol (declared)
- Input: the same frames; grayscale (luma) for all subspace methods (as ours),
  resolution: each method at the same work grid as ours (factor so that
  ≤ 20 000 cells) **and** at full resolution where its cost allows; report both
  if they differ materially.
- Initialisation: each method's own; warm-up frames = frames before the
  temporal ROI (identical for all).
- Binary masks: (a) each method's own rule from its paper/code where defined;
  (b) a common rule — |residual| > k·σ̂ with σ̂ the per-frame MAD of the
  residual and k = Φ⁻¹(1 − 10⁻⁴/2) — identical to ours. Both reported; the
  common rule is the headline (isolates the background model).
- Parameters: authors' recommended defaults; one documented tuning budget on
  the development split (D16) applied equally to all methods, or none.
- Timing: MATLAB methods timed in MATLAB R2024a single-thread
  (`maxNumCompThreads(1)`), reported separately from Python timings.

## Acceptance
- Each baseline produces validated CDnet masks for all 53 videos (or a
  documented reason why not), scored by the validated evaluator (V01).
- A provenance table: URL, commit/version, licence, files read, changes made.

## Risks
- Code unavailable or not runnable → re-implement from the paper in NumPy,
  validate on the paper's toy example, label as re-implementation.
- Prohibitive runtime at full resolution → run at the work grid only.

## Progress log
- 2026-10-24 — sources: LRSLibrary @07cb09d (GRASTA authors' `grasta_stream`, STOC-RPCA = OR-PCA core), NORST @8d4404e (MIT), ReProCS @c8b6218 (PROPACK). LRSLibrary's "pROST" is a *batch* robust PCA, not the online tracker → pROST is represented by its official CDnet result (and result masks if obtainable). incPCP: the authors' page requires a Google sign-in and no repository was found → re-implementation from the JMIV 2016 paper (to read first), labelled as such.
- Harness `experiments/baselines/run_baseline.m` (streaming; NORST's per-frame loop ported exactly from `NORST_real.m`, buffer of α frames instead of five full-video matrices). One compatibility patch to third-party code: YALL1 v1.4 `yall1.m` declares variables in the parent scope (MATLAB ≥ R2019 rejects nested-only variables); original kept as `yall1.m.orig`; numerics unchanged.
- Smoke test (baseline/pedestrians, F native / common, ms/frame, 1 MATLAB thread): GRASTA 0.862 / 0.646 / 3.6; OR-PCA 0.120 / 0.193 / 2.8; NORST 0.661 / 0.471 / 40.4; ours 0.852.
- **Protocol amendment 1 (headline rule).** The common global-MAD rule penalises methods whose residual carries structured background error (GRASTA 0.862 → 0.646), so it does not isolate the background model as intended. Headline = each method's native rule (authors' intent); the common rule is a secondary analysis.
- **Protocol amendment 2 (OR-PCA).** With λ₂ = 1/√d ≈ 0.007 on [0,1] frames the soft threshold is below the noise; the sparse part absorbs everything and the basis never learns (recall 0.99, precision 0.06) — a strawman. OR-PCA gets the declared tuning budget on the development split: λ₂ ∈ {0.01, 0.02, 0.04, 0.08} (≈ 1–8 noise σ on 8-bit video) with burn-in on the pre-ROI frames; the same budget is offered to every baseline whose default fails on the development split.
- **Protocol amendment 3 (2026-10-24, written and committed before any OR-PCA tuning run or incPCP run).**
  - *OR-PCA*: amendment 2 executed as declared — λ₂ ∈ {0.01, 0.02, 0.04, 0.08} on [0,1] frames; λ₁ = 1/√d, basis size 10, no forgetting, unchanged; the pre-ROI frames are the burn-in (the stream starts at frame 1, masks are scored from the temporal ROI on).
  - *incPCP*: no authors' code obtainable (sign-in page) → **re-implementation** from the authors' preprint of the JMIV 2016 paper (brendt.wohlberg.net/publications/pdf/rodriguez-2015-incremental.pdf, SHA-256 c7841a64…a08ca3b1ad), Algorithm 2 with the paper's defaults: rank r = 1, k₀ = 1 (thin-QR initialisation, §5.2), iL = 2 inner loops, bL = 150 (downdate of the oldest column), non-increasing-rank incSVD / repSVD / dwnSVD exactly as eqs. (16)–(36); luma in [0,1] on the same ≤ 20 000-cell grid as the other baselines. **Deviation:** the abrupt-change re-initialisation (line 8) is omitted because the paper does not state τ. The paper does not state λ either → the same budget as OR-PCA: λ ∈ {0.01, 0.02, 0.04, 0.08}. Native foreground rule = the paper's (§6.2): per-frame unimodal threshold of |S| (Rosin 2001: line from the histogram peak to the last non-empty bin, 256 bins on [0, max|S|]).
  - *Selection rule (both)*: the λ with the best development mean F (25 videos, native rule); ties within 0.005 → the smaller λ; the selected value is then run once on all 53 videos. No other parameter is touched.
  - *Validation of the re-implementation before use*: (i) unit test — the rank-1 operations are exact on matrices of exact rank r; (ii) grayscale *highway* at full resolution, frames 470–1700, against the paper's F = 0.7455 (Fig. 3) for each λ of the grid; agreement in magnitude expected, not equality (λ and their threshold binning unknown, different evaluator). highway belongs to the development split, so this check stays inside it.
  - *Timing*: both on the idle machine on parking, sofa, streetLight, as J6.
- 2026-10-24 — amendment-3 grid result (development mean F, native rule): OR-PCA 0.01 → 0.206, 0.02 → 0.402, 0.04 → 0.546, 0.08 → 0.594; incPCP 0.01 → 0.260, 0.02 → 0.313, 0.04 → 0.413, 0.08 → 0.509. Both select 0.08 — the **edge** of the grid, with F still rising.
- **Protocol amendment 4 (written and committed before any run beyond the grid).** A selection at the grid edge with F still rising would report the baselines below their tuned level (a strawman). The grid is extended by doubling — λ ∈ {0.16, 0.32, 0.64} — for both methods, and the amendment-3 rule is applied to the whole extended grid (best development mean F; ties within 0.005 → the smaller λ). Doubling stops at the first value whose development F does not exceed the previous best by more than 0.005, or at 0.64 (163 grey levels; no further extension). Only the development split is used; IOM and the held-out categories remain unseen by both methods until the final run.
