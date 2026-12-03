# J11 — Release 2.0.0: triage of the external review and the response plan

*Plan written 2026-12-03, before any new run or analysis. Base: release 1.0.0 (tag `v1.0.0`,
commit `0b65c0e`). Work happens on branch `release-2.0.0`. Every new experiment below has its
definitions, grids and acceptance criteria fixed here; they are reported whatever they show.*

The review (received 2026-12-03, on release 1.0.0) recommends major revision. Each statement
was checked against the manuscripts, the code and the raw results before deciding what to do
with it. Verdicts: **A** accurate; **A\*** accurate, with a correction to the review's own
details; **P** partly accurate; **X** inaccurate. Line numbers refer to release 1.0.0.

## 1. Triage

### 1.1 Mathematical audit

| Item | Verdict | Evidence | Treatment |
|---|---|---|---|
| M1 Lemma 2 uses an unstated assumption (fixed regressors = projection approximation) | **A** | `extended/main.tex:290` states only that the scores do not depend on Ω; the proof (`:313`) holds the regressors fixed. In the exact weighted SVD the past scores z_j = U_tᵀc_{t−j} change whenever the basis rotates. | State A1 (projection approximation, Yang 1995) and A2 (Ω rows do not move the scores; quantified by the masked-fit proposition with M = ∅: the target moves the scores by at most √ρ_Ω‖φ‖, ρ_Ω = ‖U_ΩᵀU_Ω‖). Under A1–A2 the vector recursion is exact; the scalar form δ_{t+1} = δ_t + h_tι_t needs frozen scores, and E h ≈ r(1−f) is first order in 1−f. Each approximation moves into a remark. |
| M2 Prop. 1(b) "calibrated approximation"; it can be proven for d ≫ n_eff | **A\*** | `:371`, `:919`. The argument works for the **exact weighted window** under an idealised model (background exactly in the counted span, i.i.d. Gaussian noise, deterministic leak). Corrections to the review's sketch: (i) the cross terms are not of lower order; they are O(σ²√(d n_eff)), the same order as the error term, which is fine; (ii) a sharper route than Davidson–Szarek exists: Gordon/Sudakov–Fernique gives E‖GW^{1/2}‖ ≤ √d + ‖W^{1/2}‖_F = √d + √n_eff, i.e. exactly the edge in the paper's rank threshold, and a quadratic-form (Laurent–Massart) bound gives the lower side; (iii) the transfer to the truncated iSVD stays empirical (P02). | **Theorem 1(b)**: w.h.p. the top eigenvalue of the uncounted window lies in [λ* − O(√(dx) + √|Ω|‖b‖√x), U(b)], λ* the largest root of the secular equation 1 = Σ_j |Ω| b_j²/(λ − d f^j), U(b) = (√d+√n_eff+√(2x))² + 2√|Ω|‖b‖(√n_eff+√(2x)) + |Ω|‖b‖². The paper's energy rule is the Weyl bound λ* ≤ d + |Ω|‖b‖², exact when the leak sits in the newest column, so it predicts crossings early (consistent with the measured IQR [−1, 0] of predicted − measured, `e01_analyse.py:85`). Companion **Lemma (noise edge of the weighted window)**: noise-only top eigenvalue ∈ [σ²(d − 2√(dx)), σ²(√d+√n_eff+√(2x))²], which explains P02 and justifies the rank threshold. Crossing condition in closed form: λ* ≥ τ ⇔ Σ_j |Ω| f^j ι_{t−j}² / (τ/σ² − d f^j) ≥ 1 (the energy rule has the common denominator τ/σ² − d). E1 re-scored with this rule (§3.1). |
| M3 Validation is pathwise; a-priori form never scored; fat tail hidden by "median 2 frames" | **A** | `:394–395`; `raw.csv`: 11.3 % (soft) and 10.6 % (release) of headline runs are off by more than a factor 2; 90th-percentile relative error 1.09 (soft), 0.60 (release). Cluster confirmed: release, side 14, f = 0.90, c = 10σ: predicted 2 frames after release, measured 35–40, crossing measured on time (33–35). | Score a-priori predictors (§3.1); report p90 and share within ×2; explain the release cluster. Candidate explanation, derived before scoring: at a crossing the new component's left singular vector is only partly aligned with the target, cos²θ = |Ω|(bᵀu*)²/λ* (u* the secular eigenvector); when the leak is just at threshold, cos²θ ≈ (τ−dσ²)/τ ≈ 0.59, so the residual drops to ≈ 0.41 of its value: for c ≈ 10σ that is just above κ_det = 3.89 and the target is not absorbed at once. This "partial capture" is computed, parameter-free, by the secular predictor (§3.1). |
| M4 Prop. 5(3) analyses a renew-for-T_p policy; the code verifies once and never revokes | **A** | `track/tracker.py:97` (`verified = ai_hits > 0`), `pipeline/engine.py:150–151` (verified tracks always protected). Refresh looks run every 4 s (`scheduler.py:113–116`) but a failed refresh never revokes. tramstop: lock-in share 88 %, verifier confirmations not measured (`:892`). | Restate item 3 for verify-once (a confirmed error persists for the track's life); keep the renewal bound, labelled as the analysis of a re-verifying variant with revocation after k consecutive misses (runs formula); add a correlated-look (per-region β_R) mixture. Measure α, β and lag-1 agreement (P10). Run the re-verifying variant V5 (k = 2) as a declared post-freeze variant. |
| M5 Theorem boxes for standard results | **A** | Prop. 2 = OLS covariance with the masked design; Prop. 5(2) = mean time to a gap of length T in a Poisson stream (Adams 1936; Tanner 1951); Prop. 6 = critical-fractile structure (Arrow–Harris–Marschak 1951); Prop. 5(3) geometric count; Table 3 checks an exact identity by Monte Carlo. | Restructure (T3.2): Lemma 1, Lemma 2, Lemma 3 (noise edge), Theorem 1, Corollary 1 (estimator family), Proposition 1 (masked fit with the coherence rule), Proposition 2 (what residuals cannot tell: equivalence + stopping), Proposition 3 (persistence, credited to Adams/Tanner). Quantile horizon → Remark (newsvendor fractile). Table 3 → one sentence. |
| M6 Proof gap in Prop. 4 | **A** | `:545–546`: "can depend on the frames only through s" does not follow. | Restate: every causal policy has the expected cost of a randomised stopping rule on s (the extra dependence acts as independent randomisation). |
| M7 Missing condition κ ≤ κ_det for the soft closed form | **P** | The condition and the two-phase formula D = (c−κ)/(κh) + ln(κ/κ_det)/(−ln(1−h)) are correct (checked). The real-data remark is **inaccurate**: the pipeline cleans by impute + release (`pipeline/background.py:304–316`: outliers above κσ̂ are imputed, stale ones learned raw; soft thresholding never acts on a learned pixel), so the soft closed form is not used on real data. E1 uses κ = 2.5 < κ_det = 3.89. Where κ ≈ κ_det does matter on real data is the outlier-flicker leak (a stopped pixel whose residual dips below 2.5σ̂ is learned raw and its release clock restarts). | Add the condition and the two-phase formula; correct the real-data framing; quantify flicker on real data (§3.5). |

### 1.2 Necessity, significance, positioning

| Item | Verdict | Evidence | Treatment |
|---|---|---|---|
| Not needed as a method (PAWCS 0.776; semantic BGS exists) | **A** | Official IOM: PAWCS 0.776, and — stronger than the review says — SemanticBGS 0.788 and RT-SBS-v2 0.895 (both use pretrained networks; `lit/LITERATURE_REPORT.md` §4a). | Frame the paper as an analysis paper. Cite Braham et al. 2017 and Cioppa et al. 2020; put SemanticBGS and RT-SBS-v2 in the official table, marked as using a pretrained network. |
| S1 Scope overclaimed (one estimator) | **A** | Title, abstract (`:58`, `:66–74`). | Generic-gain statement + family table (§2, T2.1) with an honest status per row; synthetic cross-method test (E10). |
| S2 Theory and experiments do not meet | **A** | Law never tested on real video; Prop. 6 unused (horizon never binds, V2 = V3); α, β unmeasured. | Real-video test of the law (E11), P10, T_p sweep without verifier (E13). |
| S3 IOM is not a clean test set | **A** | `:685` "test category"; J1 (`:909–915`) ran "no motion rule" on IOM before V2 (= no motion rule) was defined; D17/D20 record this. Held-out 2014 categories contain no stopped-object category. | Call IOM a validation category also used for design diagnostics, in the protocol paragraph and everywhere. A clean stopped-object test is **not possible in 2.0.0** (see §4) and is stated as the main limitation. |
| S4 Statistical power | **A** | Exact Wilcoxon on the six IOM videos: V2 vs V0 two-sided p = 4/64 = 0.0625; V2 vs no feedback p = 10/64 = 0.156 (recomputed from `tab_iom.tex`). | Exact p-values; event-level retention with a cluster bootstrap (§3.6); per-video retention curves (appendix). |
| S5(i) Detector vs loop confound | **A** | `:778` is a caveat, not an experiment. | Detector-only ablation (E12). |
| S5(ii) Baselines without our majority filter, on ¼ of the cells | **A** | Grid-averaged majority-filter effect +0.091 (`numbers.tex`, J2) > V0→V2 +0.039 on development; baselines ≤ 20 000 cells (`run_baseline.m`), ours ≤ 80 000. | Equalised baselines (E14): same grid budget, same 5×5 majority filter, sparsity weights re-selected on the development split under the J3 rule with the post-processing on. |
| S6 Missing prior art | **A\*** | `rodriguez2016ghosting` is in `refs.bib` and cited nowhere (checked). Braham 2017, Cioppa 2020, Adams 1936, Tanner 1951, Arrow–Harris–Marschak 1951, Balzano–Recht–Nowak 2010 absent. Correction: the bib holds Bunch & Nielsen 1978 (*Updating the SVD*), not Bunch–Nielsen–Sorensen 1978 (*Rank-one modification of the symmetric eigenproblem*); the secular-equation reference is the latter (and Golub 1973). | Add all, each verified at a primary source; add Golub 1973, Bunch–Nielsen–Sorensen 1978, Laurent–Massart 2000, Vershynin 2018 for the proof. |

### 1.3 Plan items not covered above

| Item | Verdict | Treatment |
|---|---|---|
| T1.2 step 3 "needs no new segmentation runs" | **X** | The archived V2 runs kept only masks (`data/cdnet2014/runs/j4_V2/*/bin*.png`), no verdicts. P10 re-runs V2 with logging; the method is deterministic, so the rerun must reproduce the archived IOM masks bit for bit (checked as part of P10). |
| T1.6 One manuscript | **A** (policy) | The extended paper is the manuscript of record. The letter is rewritten as a law-only letter (no loop). README and STATUS state: submit one at a time; whichever goes second cites the first. The order is the author's decision. |
| T2.1 OR-PCA "exact structure: solve L(A+λ₁I) = B" | **P** | `stoc_rpca.m`: `update_col` makes **one** block-coordinate sweep, with ridge λ₁/n and each column clipped to norm ≤ 1; the RLS-with-f = 1 structure is approximate. The t₀-prediction is therefore a genuine test, not a consequence of the code. GROUSE first-order gain η‖w‖²: correct. incPCP ≈ r/n_w: heuristic, stated as such, not tested. NORST outside: agreed. |
| T2.5 Replace Prop. 4 by a retention–adaptation equivalence | **A**, adapted | Adopted as part (i) of Proposition 2; the corrected stopping reduction (M6) is kept as part (ii) because the quantile-horizon remark rests on it. |
| T2.6 Coherence bound and mask-size rule | **A** | Checked: ρ_max ≤ ‖U_M‖_F² ≤ \|M\|μr/d, noise cost ≤ σ²r/(1−\|M\|μr/d), < 2× while \|M\| < d/(2μr). Adopted; items 4–5 and Table 3 cut to one sentence. |
| T3.1 Title, abstract; letter abstract omits the detector | **A** | `short/main.tex:75–76`. New title: *The Leverage Law of Absorption in Streaming Subspace Background Models, with Design Rules for Tracker Feedback*. Abstract order: law → family → equivalence → lock-in → CDnet as validation; the detector stated in the comparison sentence. |
| T3.3 Notation collisions | **A** | c (cleaned column, contrast, costs), k (kept rank, indices), m (rank margin, persistence). New: contrast γ, indices i/j, costs C_abs/C_err, persistence 𝒫(T_p) (not P, which is a probability). |
| T3.4 "Closing 52 % of the gap" | **A** | V2 exceeds the oracle on sofa (0.761 vs 0.694) and streetLight (0.956 vs 0.954). Drop the gap percentage; call the oracle a diagnostic reference. |
| T3.4 "Real-time" in README and repo description | **P** | The README has no real-time claim (removed in D27); the GitHub description does ("theory, real-time system and CDnet 2014 evaluation"). New description text is proposed to the author; changing it is outward-facing and left to the author. JOURNAL_PLAN C7 wording fixed. |
| T3.4 Verifier budget overrun | **A** | V2 − V0 = 27.4 − 8.3 = 19.1 ms/frame against a grant of 0.5 × 33.3 = 16.7 ms: scheduling uses the nominal 150 ms per look while realised looks cost more. Reported with the ratio (1.14×). |
| §3 Community reading, venue | opinion | Adopted as framing only (analysis paper; *Signal Processing*). |
| §5 Name; benchmark; conjecture | **A**, adapted | Name "leverage law of absorption". `benchmark/` folder versioned separately (E1 generator, IOM stop-event list, event-level metric) with its own CITATION.cff. The conjecture is stated as an open question with its evidence (E10), not as a claim. |

## 2. Theory to write (before the runs finish; nothing here depends on new data)

1. Lemma 2 with A1–A2; remark on scalar form and E h.
2. Lemma 3 (noise edge of the weighted window) with proof (Sudakov–Fernique, Gaussian concentration, Laurent–Massart).
3. Theorem 1 = leverage law: (a) ramp, generic gain g_t, closed forms with κ ≤ κ_det and the two-phase formula; (b) rank crossing bracket, secular closed form, partial capture cos²θ.
4. Corollary 1 (family): forgetting iSVD / PAST / PETRELS (exponentially weighted RLS; g = h_t), OR-PCA (RLS with f = 1, ridge: g ≈ r/t ⇒ D_lev ≈ t₀(e^{(γ−κ_det)/(κr)} − 1) for soft cleaning, proportional to the onset time), GROUSE/GRASTA (g ≈ η‖w‖² to first order: constant step ⇒ D independent of t₀), incPCP (sliding window, heuristic), NORST (outside).
5. Proposition 1 (masked fit) with the coherence rule.
6. Proposition 2: (i) retention–adaptation equivalence; (ii) stopping reduction (corrected).
7. Proposition 3 (persistence): non-resettable; resettable (Adams/Tanner); verifier: verify-once, re-verifying with k-miss revocation (expected number of looks until k consecutive misses, each a miss with
   probability 1−β: ((1−β)^{−k} − 1)/β), correlated looks (mixture over β_R).
8. Remark: quantile horizon (newsvendor fractile).

## 3. Experiments (definitions fixed now)

All CDnet runs use the frozen front end `configs/paper.toml` (+ `paper_verifier.toml` where a
verifier is used), 30 fps, the validated evaluator. Development split (25 videos) and IOM
(6 videos). IOM is a validation category. Nothing below changes the frozen method V2; every new
policy is a post-freeze variant and is reported as such.

### 3.1 E1-S: offline re-scoring of E1 and a-priori predictors (synthetic)
- **Secular crossing rule** (from Theorem 1(b), central term): crossing at the first D with
  Σ_{j<L} A f^j ι_{D−1−j}² / (τ/σ² − F f^j) ≥ 1, where A = |Ω|, F = d(σ̂/σ)² (the floor of the
  1.0.0 rule, kept so that only the denominator changes), L = ⌈8 n_eff⌉, ι from the same vector
  RLS innovations as in 1.0.0.
- **Secular capture rule**: after a predicted crossing, the target's residual is multiplied by
  1 − cos²θ_D, cos²θ = A (bᵀu*)²/λ*, u* ∝ (λ* − F·W)^{−1}b; innovations and the absorption test
  (κ_det = 3.89 held 5 frames) use the reduced residual. No parameter is fitted.
- **Bracket coverage**: with x = ln(60) (joint 95 %), the share of runs whose measured crossing lies
  in [D(U ≥ τ), D(λ* − corr ≥ τ)].
- **A-priori predictors** (no information after t₀): scalar ramp with constant h̄ = r₀(1−f)
  (r₀ = counted rank at onset) and with h̄ = mean leverage over the ⌈n_eff⌉ frames before t₀;
  crossing by the secular rule with the innovations of that scalar ramp. Pre-onset leverages are
  not in the archived clean passes: `experiments/probes/p11_apriori_clean.py` re-runs the 120 clean
  passes (same seeds) with pre-onset logging and must reproduce the archived post-onset z, h bit
  for bit.
- Reported for every predictor: median |e|, within 3, within ×2, p90 relative error, median
  relative error; strata by operator, f, onset rank r₀. Corollary (i) check: on soft-cleaning
  leverage-regime runs, Spearman correlation of measured D with (γ−κ_det)/(κ h̄).

### 3.2 E10: estimator family on synthetic scenes (MATLAB, authors' code)
- Scene: the E1 generator (mean image, two drifting patterns, σ = 0.012, 120×160) ported to MATLAB;
  one square target, side 8, contrast 30σ = 0.36 (above both methods' native thresholds), stops at
  t₀ ∈ {200, 400, 800}; 5 seeds; horizon t₀ + 2000 frames.
- OR-PCA: LRSLibrary `solve_proj2`/`update_col` as in `run_baseline.m` (basis 10, λ₁ = 1/√d,
  λ₂ = 0.08). GRASTA: as in `run_baseline.m` (rank 5, training on the first 100 frames, constant
  step 1e-2). Absorption: median |x − b| over Ω below the method's native threshold (OR-PCA λ₂,
  GRASTA 0.2) for 5 frames.
- Predictions: OR-PCA D ∝ t₀ (ratios D(400)/D(200), D(800)/D(400) ≈ 2); a-priori absolute
  D = t₀(e^{(γ−κ)/(κ r)} − 1) with κ = λ₂/σ, r = 10; pathwise with the realised gain
  g_t = r_tᵀ(A_t + λ₁/n I)^{−1}r_t. GRASTA: D independent of t₀ (ratio ≈ 1).
- Acceptance (declared): both OR-PCA ratios in [1.6, 2.4] and both GRASTA ratios in [0.8, 1.25]
  (median over seeds). Outside these ranges the family statement is weakened in the paper to what
  holds.

### 3.3 P10: verifier error rates and correlation (frozen V2, IOM + development)
- Rerun V2 with logging of every ROI verdict (`Tracker.verify`) and every sweep-fused model hit;
  IOM masks must equal the archived `j4_V2` masks.
- Class of a look from the ground truth inside the track box at that frame (ROI pixels with a
  known label): **O** (stopped object) if ≥ 50 % of the box is GT motion and the median foreground
  age of those pixels is ≥ 3 s; **E** (model error) if ≥ 80 % of the box is GT static/shadow; other
  looks excluded.
- α = P(not found | O), β = P(found | E), per video and pooled (Wilson 95 % CIs); lag-1 agreement
  of successive ROI verdicts on the same track and class, against the agreement expected under
  independence.
- tramstop: split of lock-in false positives into verified-track boxes and unverified protected
  boxes.

### 3.4 V5: re-verifying policy (post-freeze variant)
- New option `track.revoke_after` (default 0 = never; V2 unchanged). V5 = V2 with
  `track.revoke_after = 2`: a verified track whose last two ROI looks both found nothing loses
  verification (and protection) until a later look finds it again.
- Run on development + IOM. Reported next to V2: per IOM video, development mean, paired
  Wilcoxon on the development split. Question: does V5 reduce tramstop's lock-in without hurting
  streetLight? Not used to replace V2.

### 3.5 E11: the law on real video (no-feedback runs, IOM)
- Rerun "no feedback" on IOM with logging of the per-frame leverage h_t and counted rank; masks
  must equal the archived `paper_off` masks.
- Units: pixel-runs of GT motion lasting ≥ 3 s (a run = consecutive frames a pixel is GT motion).
  Contrast γ_p = median over ages 15–29 frames of |e|/ŝ (residual over the per-pixel detection
  scale); h̄ = mean h_t over the video.
- Prediction (raw learning after release): absorption at age A_p = T_rel + ln(γ_p/κ_det)/(−ln(1−h̄)),
  T_rel = 90 frames, κ_det = 2.58; A_p = T_rel if γ_p ≤ κ_det.
- Compared: predicted survival S(a) = share of pixel-runs with A_p > a vs measured recall by age
  (same bins as Fig. retention), per video and pooled. Flicker: share of pixel-runs first
  undetected for 5 consecutive frames before age T_rel (impossible without flicker).

### 3.6 Statistics and event-level retention (existing masks)
- Exact Wilcoxon signed-rank p (one- and two-sided) for V2 vs V0 and V2 vs no feedback on IOM
  (n = 6) and development (n = 25).
- Stop events: per frame, 8-connected components of GT motion pixels with foreground age ≥ 3 s,
  linked across frames by overlap. Event recall = detected share of the event's pixel-frames.
  Cluster bootstrap (resample videos, then events within them; 5000 replicates) → 95 % CI of the
  mean event recall for Off, V0, V2 and of the paired differences.
- Per-video retention curves (appendix figure).

### 3.7 E12: detector-only protection (post-freeze ablation)
- Same frozen front end; no tracker in the protection path. The same ONNX detector, score ≥ 0.3,
  class-agnostic, runs on the full frame every N = ⌈150 / (0.5 × 33.3)⌉ = 9 frames (the V2 budget at
  the nominal look cost); its boxes (margin 20 %, as for tracks) are protected until the next sweep.
- Development + IOM; reported next to V0 and V2 with paired tests. Reading fixed now: if
  detector-only ≥ V2 − 0.02 on IOM, the loop's contribution is reframed as avoiding lock-in, not
  as retention.

### 3.8 E13: protection horizon without a verifier (diagnostic)
- V4 structure (no verifier, no motion rule) with T_p ∈ {1, 2, 5, 10, 15, 30, 60, ∞} s on
  development + IOM. Reported: F against T_p per split, and the IOM stop-duration quantiles from
  the GT events of §3.6. Diagnostic only.

### 3.9 E14: equalised baselines
- (a) Post-processing only: recover the grid mask of each archived native baseline mask by taking
  every f-th pixel (round trip checked exactly), apply the detector's 5×5 majority filter on that
  grid, upsample, re-score.
- (b) Same grid budget: GRASTA, OR-PCA, incPCP at ≤ 80 000 cells (our factor rule) + the same
  majority filter, all 53 videos. OR-PCA λ₂ and incPCP λ re-selected on the development split
  under the J3 rule (grid 0.01–0.32 by doubling, extended while the selection is on an edge) with
  the filter on. GRASTA keeps the authors' parameters. NORST stays at ≤ 20 000 cells (≈ 0.3 s per
  frame at 80 000 cells), with (a) only.
- Tables report "authors' rule" and "equalised" columns.

## 4. Not done in 2.0.0, and why

- **Clean stopped-object test (T1.3 step 2).** LASIESTA: the host fails the TLS handshake
  (checked 2026-12-03; plain HTTP redirects to HTTPS). ABODA: 11 videos on GitHub, no ground truth
  and no licence; it would need our own event annotation. Both need the author's approval to
  download. Stated as the main limitation; IOM is labelled validation.
- **NORST at 80 000 cells** (cost; see §3.9).
- **incPCP gain ≈ r/n_w** is stated as a heuristic, not derived.
- **Random-matrix analysis beyond rank one, heavy tails**: open questions in the Discussion.
- **Asynchronous verifier, embedded timing**: unchanged from 1.0.0.

## 5. Order, outputs, acceptance

1. Code: `track.revoke_after` (+ tests), logging hooks in probe scripts, `max_cells` in the
   MATLAB harness. `pytest` green.
2. Runs (background, ≤ 8 Python workers, ≤ 3 MATLAB): P10, V5, E12, E13, E11, E14, E10, p11.
3. Offline: E1-S, statistics, events, E14(a).
4. Manuscripts: extended rewritten to the structure of §2; letter rewritten as law-only.
5. `make_artifacts.py` writes every new number; zero LaTeX errors, warnings, bad boxes, BibTeX
   warnings in both papers.
6. Registry cards, DECISIONS D30+, STATUS, README, CHANGELOG, CITATION 2.0.0, `benchmark/`,
   MANIFEST; tag `v2.0.0` locally. Nothing is pushed.

Version 2.0.0 (major): the title, the numbering of the results, the letter's content and the
reported comparisons change.

## 6. Amendments and corrections (dated)

1. *2026-12-03, correction of wording, written after E1-S was scored; the analysis is unchanged.*
   The bracket of Theorem 1(b) at x = ln 60 holds, at each time and in the idealised model, with
   probability at least 1 − 4/60 ≈ 0.933 (four events, each failing with probability at most
   e^{−x}); §3.1 said "joint 95 %", which was wrong. The x is the one declared.
2. *2026-12-03, before E11 was analysed.* A pixel-run whose measured contrast γ_p does not exceed
   κ_det is not detected at the ages where its contrast is measured, so it cannot be absorbed; such
   runs are counted separately and excluded from the comparison of predicted survival and measured
   recall (§3.5 gave A_p = T_rel for them). Early loss (§3.5, "flicker") is measured on ages
   31–90 frames, after the contrast window; besides flicker it also catches losses caused by the
   majority filter and by score changes, so it is reported as an upper bound on flicker.
3. *2026-12-03, before the final E14(b) runs.* The final 80 000-cell runs of OR-PCA and incPCP, at
   the λ re-selected on the development split, cover the development split and IOM (31 videos),
   the two columns of the comparison; the held-out categories are not rerun at 80 000 cells (cost:
   ≈ 0.1 s per frame per method under load). GRASTA, queued on all 53 videos, is reported on the
   same 31.
4. *2026-12-03.* `e14_queue.sh` wrote its development runs to `tune80k${method}_lam<λ>/` (a bash
   quoting slip, no effect on the runs); `e14_select.py --fix-paths` moves them to
   `tune80k/<method>_lam<λ>/` before selection.
5. *2026-12-03, before any E14(b) result was scored.* To use the idle cores, GRASTA's 80 000-cell
   run was started separately on the 31 videos it is reported on (`e14_queue.sh 1 grasta:-:val`);
   the queued all-53 job (`grasta:-:all`, last in its queue) would have written to the same
   folder and was stopped as soon as it started. Same code and parameters; what is reported
   (amendment 3) is unchanged. The final OR-PCA and incPCP runs at the selected λ cover IOM only
   (`<method>:<λ>:iom`): their development masks are those of the selection run at that λ, which
   the same deterministic code would reproduce; the scorer reads both folders
   (`e14_equalise.py --masks <dev root> <IOM root>`).
