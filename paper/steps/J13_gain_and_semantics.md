# J13 — The gain between frames, conditional recall, and a semantic baseline

*Written 2026-12-05, before any run of this step, after an external review of the theory and the
evaluation. Sections 1 and 2 say what is wrong in 2.1.0 and how it is repaired; section 3 declares the
runs and their reading; section 4 is written after scoring. Nothing here changes the frozen method or
any setting chosen earlier.*

## 1. What is wrong or unstated in 2.1.0

| # | Where | Problem | Verdict |
|---|---|---|---|
| T1 | Theorem 1(a), Corollary 1 | An update at frame s moves the fit of frame s by h_s·ι_s, but the fit of a *later* frame t by z_tᵀR_s⁻¹z_s·ι_s. The two agree only while the scores hardly change. 2.1.0 says "with frozen scores" in one clause and then uses g = h ≈ r(1 − f) without it. | Real. If all scores but a constant one vary fast, the mean gain is 1 − f, not r(1 − f), and the a-priori absorption time is r times longer. E1's pathwise predictor (`predict`) already uses the full vector recursion, so its results stand; E11, E15 and the a-priori forms use the scalar one. |
| T2 | Lemmas 1 and 2 | Lemma 1 has k scores, Lemma 2 gives mean leverage r(1 − f). | Real. Lemma 1 holds for any number of leading components; state it for the r counted ones. |
| T3 | Theorem 1(b) | b is treated as fixed, equal on all of Ω and independent of the noise without saying so; the secular equation has a root above d′ only if b₀ ≠ 0 or the older terms suffice. | Real. Put the first into (I); define λ* as the top eigenvalue of d′B² + Abbᵀ, which is the largest root of the secular equation whenever it exceeds d′. |
| T4 | Corollary 1(iii) | GROUSE minimises a squared loss: its innovation is not capped, so the linear formula is GRASTA's, not GROUSE's. | Real. GROUSE gets the logarithmic form. |
| E1 | E15, prediction (b) | Reported as failed for V0 and V2. By the declared words ("retain more than no feedback on those two periods") it holds: V0 0.0113 against 0.0100 and 0.0458 against 0.0431, V2 0.121 and 0.062. No margin was declared. | Our reading was stricter than the declaration. Report: holds as worded; for V0 the gain is at most 0.003, and over the last thirds only DO retains anything. |
| E2 | E1 | The 1 440 runs at contrast 5σ were run and scored but their accuracy is not stated. | Real. Median error 2 frames, 71 % within a factor of two (92 % at 10σ, 86 % at 20σ). |
| E3 | E11, E15 | Measured recall at 3–5 s is compared with a prediction that starts from full detection, although a third to two thirds of the pixels are already lost. | Real. E18 below. |
| E4 | Table of the clean tests | The only methods with outside information are ours. | Real. E19 below. |

## 2. The repaired statement

With R_t and z_t as in Lemma 2 and a target that stops at t₀, the share of the target in the fit of frame t is
exactly (under A1 and A2)

    δ_t = Σ_{s = t₀}^{t−1} a_{t,s} ι_s ,   a_{t,s} = z_tᵀ R_s⁻¹ z_s ,   a_{t,t} = h_t .

*Slow scores* (they hardly change during the absorption): a ≈ h, the ramp of Theorem 1(a) with g = h.
*Stationary scores and long memory*: replacing R_s by its mean Σ/(1 − f), E a_{t+l,t} = (1 − f) q_l with
q_l = tr(Σ⁻¹ E z_{t+l}z_tᵀ), q₀ = r and |q_l| ≤ r (Cauchy–Schwarz on Σ^{−1/2}z). If one score is constant and the
others are independent from frame to frame, q_l = 1 for l ≥ 1. So g lies between 1 − f and r(1 − f), according to how many
components keep their value while the target is absorbed. The absorption time stays independent of |Ω|.

## 3. Declared runs

### E17 — score dynamics (synthetic)

E1's generator and estimator; only the coefficients of the two background patterns change. They follow a stationary
Gaussian AR(1) process with correlation time τ_c ∈ {0 (independent), 10, 100} frames and the standard deviation of E1's
sinusoids (amplitude/√2, activity 1); "slow" is E1's sinusoid itself. f ∈ {0.90, 0.95, 0.97, 0.99}, sides 4 and 8 cells,
contrast 10 and 20, soft cleaning and 30-frame release, seeds 201–210. Predictors from the clean pass: the vector
recursion (*vector*), the scalar recursion with the realised leverage (*scalar*), and constant gains r₀(1 − f) and 1 − f.
Scored on runs without a measured rank crossing before absorption.

Predictions: (a) *vector* is within a factor of two on at least 80 % of the runs for every τ_c. (b) For independent scores and
r₀ ≥ 2, *scalar* and r₀(1 − f) predict absorption too early (median predicted/measured below 0.7) and 1 − f does not (median
between 0.8 and 1.25). (c) For slow scores the order reverses: 1 − f is too late (median above 1.25).

### E18 — real video, gain between frames and conditional recall

The no-feedback runs of E11 (six IOM videos) and E15 (20 LASIESTA sequences) are repeated with the incremental SVD's core
matrices logged (masks must equal the archived ones). From them the response of the fit to a unit offset learned raw from frame
t_r on is computed for every t_r, with the basis rotations and the counted rank of the run and no scalar gain; a pixel-run with
contrast γ_p that became foreground at s is predicted lost at the first frame after s + 90 at which γ_p(1 − response) < κ_det.
Reported next to the scalar prediction of 2.1.0, with measured recall by age over (i) all pixel-runs and (ii) the *intact* ones:
not lost for 5 consecutive frames at ages 31–90 (the flag of E11).

Reading: the release prediction is supported on a dataset if measured recall of the intact runs and the vector prediction for the same
runs differ by less than 0.1 at 3–5 s. If it fails, the papers say so, whatever the pooled agreement of 2.1.0 was. No direction is predicted.

### E19 — semantic background subtraction on the same model

SemanticBGS (Braham, Piérard, Van Droogenbroeck, ICIP 2017, with its erratum) combines, pixel by pixel, the mask of any background model with the
probability p_S that a segmentation network gives to the relevant classes. We apply it to the masks of our no-feedback model, so that it
differs from DO only in how outside information is used: on the decisions rather than on the learning. Network: the MIT CSAIL
ResNet-50-dilated + PPM model trained on ADE20K (the architecture of the paper's PSPNet-50), every frame, original resolution, the
paper's class list and its α = 0.00024 for the semantic background model (seed 0). Thresholds (τ_BG, τ_FG): chosen on the 25 development videos by mean F over
categories from the grid τ_BG ∈ {0.0005, 0.001, 0.00366, 0.01, 0.03, 0.1} × τ_FG ∈ {0.5, 0.7, 0.8, 0.88627, 0.95}, the rule used
for the other baselines; the authors' default pair (0.00366, 0.88627) is reported too. Then IOM, LASIESTA and SBM-RGBD IntermittentMotion once.
Same scorer, endpoints and tests as E15 and E16 (the chosen pair; DONLY against it, exact Wilcoxon).

No direction is predicted. Whatever the outcome it enters the main table, above our variants if it is better.

### E20 — OR-PCA with the gain between frames

E10's OR-PCA runs repeated (same seeds, must reproduce the archived absorption times), adding a pathwise prediction with the full recursion,
Σ_s v_tᵀ(A_s + εI)⁻¹v_s ι_s, next to the scalar one. Prediction: the median ratio predicted/measured is closer to 1 than the scalar form's 0.70.

## 4. Results

*Written after scoring; numbers and commands in `experiments/REGISTRY.md` (E17–E22).*

| Run | Declared | Outcome |
|---|---|---|
| E17 (a) full recursion within a factor of two on at least 80 % for every correlation time | 80 % | fails at 10 frames (78 %), holds elsewhere (93, 84, 90 %) |
| E17 (b) leverage gains too early for independent scores, 1 − f right | direction | holds (median ratio 0.35 and 0.33; 0.96) |
| E17 (c) 1 − f too late for slow scores | direction | holds (2.61) |
| E18 intact runs agree at 3–5 s | within 0.1 | fails on both datasets |
| E19 | none | SemanticBGS is level with DONLY on IOM and better on the other three sets; it loses the object its network does not recognise |
| E20 full recursion closer to 1 than the scalar form | direction | fails (0.48 against 0.70) |
| E21 the noise map is the largest cause of early losses | direction | fails: the error screen's early release is |
| E22 median ratio and factor of two | reading | holds, but a constant guess of three frames does as well |

The declarations and notes of E21 and E22 follow in the order in which they were written.

### E21 — where the early losses come from (declared after E17 and E18 were scored, before this run)

E18 leaves almost no pixel-run intact until release (23 % on IOM, 0.2 % on LASIESTA), so most stopped pixels are lost by something that is not the release.
Candidates in the code: the per-pixel noise map Ŝ (an average of the clipped squared residual over 150 frames, frozen only under *moving* tracks), which raises the
detection threshold of a pixel that stays foreground; early release by the ghost and illumination screen; the 5×5 majority filter; learning through the fit. For every
pixel-run (E11's definition: at least 3 s, contrast above κ_det) lost for 5 consecutive frames before age 90, the state of its grid cell in the first lost frame is classified in this order:

1. *released early*: the cell was learned raw at some earlier frame of the run;
2. *threshold*: |e| ≥ κ_det σ̂ with the global scale σ̂ but |e| < κ_det Ŝ;
3. *filter*: |e| ≥ κ_det Ŝ, removed by the majority filter;
4. *fit*: |e| < κ_det σ̂ without an earlier release.

Closed form for 2: with a constant residual γ (in σ̂), clip 8 and memory n_v = 150, Ŝ² = 1 + (min(γ, 8)² − 1)(1 − e^{−t/n_v}), so the pixel is lost after
t = −n_v ln(1 − (γ²/κ_det² − 1)/(min(γ, 8)² − 1)) frames, and never if γ > 8κ_det ≈ 20.6. Prediction: *threshold* is the largest class on both datasets.

*E21 scored.* The prediction fails: *threshold* causes 16 % (IOM) and 6 % (LASIESTA) of the early losses, *released early* 70 % and 87 %. The cell was already being learned raw,
because the front end's screen (ghost, illumination, "larger than 8 % of the view") had taken the object for a model error.

### E22 — the law from the actual start of learning (declared after E21, before this run)

E11 and E18 start the clock at age 90, which is when learning starts only if the screen did not intervene. E22 starts it at the first frame in which the cell is learned raw,
whatever caused it. Units: ground-truth foreground pixels whose cell is learned raw for the first time in their run, with |e|/Ŝ = γ > κ_det in that frame and detected in it.
Measured: raw updates until the pixel is missed for 5 consecutive frames (first of them); runs that end earlier are dropped as censored and counted. Predicted: the first n with
γ·|1 − response(t_r, n)| < κ_det (E18's response, *vector*) and n = ln(γ/κ_det)/(−ln(1 − h̄)) (*scalar*). Report medians, the median of (predicted + 1)/(measured + 1) and the share within a
factor of two of those. Reading: the law is supported on a dataset if the vector prediction's median ratio lies in [0.5, 2] and at least half of the units are within a factor of two.

*E22 scored.* By the declared reading the law is supported on both datasets (median ratio 1.00 and 1.00; 69 % and 65 % within a factor of two, against 41 % and 43 % for the scalar form). Two checks made after scoring weaken this:
a constant prediction of 3 frames reaches 75 % and 64 %, and the response uses the scores of the run itself, which the object influences. What remains is the rank correlation of 0.47 and 0.45 (scalar form 0.22 and 0.20) and the size of the times:
once learning starts, a foreground pixel is gone after a median of 3 and 5 frames. The papers state this and not the factor-of-two share alone.
*Addition to E21 (after scoring):* the cells released early are split by what released them (size, ghost, illumination rule of the screen, or the clock itself).

*Amendment to E19 (before any run).* Frames are enlarged (bilinear) to a short side of 450 pixels for the network, the middle of its own test sizes (300–600), instead of entering at their original 240–576;
smaller inputs would handicap it. The probability map is brought back to the original size. SBM-RGBD's secondary categories are not run.
