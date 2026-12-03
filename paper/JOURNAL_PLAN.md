# Journal paper — roadmap and claims ledger

*Created 2026-10-24. Governs the work from here to submission. Every step
has a plan file in `paper/steps/` written **before** it is executed, with
entry conditions, method, acceptance criteria and outputs; the step's
outcome is appended to the same file and to `experiments/REGISTRY.md`.
A step is closed only when its acceptance criteria are met or a recorded
decision (`DECISIONS.md`) changes them.*

## 1. Working title and target

**Absorption, Retention and Lock-in: A Closed-Loop Analysis of
Tracker-Guided Streaming Subspace Background Models** (working title).

Target venue (to confirm with the user): *Signal Processing* (Elsevier) —
analysis plus validated experiments on public benchmarks; alternative
*IEEE Transactions on Circuits and Systems for Video Technology*. 

## 2. Claims ledger

Status: **E** established (confirmatory evidence + proof or exact algebra),
**P** partial, **O** open. Every number in the paper comes from a
confirmatory registry card.

| ID | Claim (as it would appear in the paper) | Evidence required | Status (2026-10-24) |
|---|---|---|---|
| C1 | Forgetting subspace background models absorb a stopped target through two mechanisms — a size-independent leverage ramp (per-pixel RLS, PAST/PETRELS form) and a size-dependent rank-crossing cascade; absorption time is predicted from the background alone. Classical per-pixel rule = special case. | Lemma A/A′ (cited known form) ✔; Prop 1′ statement ✔; E1 ✔ (median 2 frames, 13 % rel.); (b) as theorem or calibrated approximation with stated constant; ghost-duration corollary; real-data leak (outlier flicker); family check (GRASTA/OR-PCA gains) | **P** — E1 done; (b), ghosts, flicker, family open |
| C2 | "Stop-then-leave" vs "stop-for-good" is indistinguishable for every causal estimator until departure (known conflict, pROST 2014); the protection horizon is a decision under this ambiguity and its optimum is a quantile of the stop-duration distribution (cost model stated). | Prop 2′ (proof, elementary); Prop 7 (convexity proof); E5 synthetic (empirical argmin vs quantile); real stop-duration distributions from CDnet ground truth (age profiles); horizon sweep on a development split | **O** |
| C3 | Accuracy under tracker masks: masked least squares with (1 − ρ)⁻¹ amplification; masked/imputed pixels are never absorbed; drift bias of masked rows bounded and saturating with memory. | Props 3–4 (restated per D6) with proofs; E3 bound/measured ratios | **O** |
| C4 | Masks from the Kalman predictive density: Mahalanobis-margin boxes (centre-miss probability e^{−k²/2}) trade leakage against conditioning; soft weights (EM view) vs best hard margin. | Prop 5; E4 (U-curve in k, soft vs hard); real-data check of margin | **O** |
| C5 | The closed loop locks in model errors unless the expiry statistic cannot be reset by the error's own fluctuations; with such a statistic, persistence ≤ T_p + T_rel + D_raw (+ geometric renewals with a verifier of error rates α, β). | Prop 6 with the non-resettability assumption; P03 (real lock-in) ✔; anchor fix + R01 ✔; E5 (injected errors, persistence histograms); P04 (free verifier α, β measured) ✔ | **P** |
| C6 | Masked forgetting iSVD is numerically sound in float32 with cheap periodic repair; cost O(d r²) per frame independent of mask size beyond O(|M| r²). | Prop 8; E6 (10⁵-frame traces, repair periods, scaling slopes) | **O** |
| C7 | On CDnet 2014 (53 videos, validated official metrics) tracker feedback improves stopped-object retention and IOM F; the oracle bound (0.71) locates the remaining gap in the loop; comparison with online RPCA baselines and classical methods at real-time cost on one core. | V01 ✔; W4/E09a/E09b ✔ (exploratory); front-end frozen on a dev split (J2); baselines (J3); final policy (J4); full evaluation + statistics (J7); LASIESTA if reachable | **P** |

## 3. Ordered steps

| Step | Title | Entry condition | Main output | Closes |
|---|---|---|---|---|
| J1 | Closed-loop gap analysis | E09b done | decomposition of the 0.35 → 0.71 gap into policy terms (expiry, earned rule, track continuity, mask geometry) | input to J4 |
| J2 | Front-end tuning on the development split | J1 decomposition known | frozen front-end config (declared before IOM is looked at again) | part of C7 |
| J3 | Baselines: acquisition, validation | none | GRASTA, OR-PCA, ReProCS/NORST, incPCP, pROST runnable on CDnet with validated outputs | part of C7 |
| J4 | Protection policy: theory + method + E4/E5 | J1, J2 | Props 5–7 proved; policy (masks from Kalman, horizon rule, verifier abstraction) implemented as options; E4, E5 confirmatory | C2, C4, C5 |
| J5 | Masked accuracy | none (theory), J4 code | Props 3–4 proved; E3 confirmatory | C3 |
| J6 | Numerics and timing | J4 code frozen | Prop 8; E6; single-core timing protocol | C6 |
| J7 | Full real-data evaluation | J2, J3, J4 | CDnet 53 videos all methods; ablations; retention; statistics; failure taxonomy; (LASIESTA) | C7 |
| J8 | Absorption law completion | E1 | (b) made rigorous or calibrated; ghosts; flicker leak; family check | C1 |
| J9 | Manuscript | J4–J8 | journal draft (English) | — |
| J10 | Review and reproducibility | J9 | red-team review; fresh-clone reproduction; release | — |

J5, J6 and J8 have no dependency on J1–J3 and run alongside them when the
machine is free.

## 4. Rules that hold for every step

1. **Plan first**: `paper/steps/J<n>_<name>.md` with question, hypotheses,
   design, metrics, acceptance criteria, risks — committed before execution.
2. **Test data discipline**: IOM is the test category for the closed-loop
   claims; nothing is tuned on it. Development split (D16): baseline,
   dynamicBackground, cameraJitter, shadow, thermal. The 2014-only
   categories are held out entirely until J7.
3. **Statistics**: ≥ 10 seeds synthetic (20 for headline figures); bootstrap
   95 % CIs; paired Wilcoxon across videos for method comparisons; effect
   sizes; negative results reported.
4. **Code**: package style (typed configs with `validate()`, docstrings that
   say why, tests for invariants); `pytest` green before every commit.
5. **Literature**: every citation verified at the primary source; quotes
   re-opened before use.
6. **Reproducibility**: each figure/table regenerated by one script from raw
   results; `experiments/reproduce.py` collects them (built in J10).

## 5. Release 2.0.0 (2026-12-03): ledger after the external review

The ledger above is the plan of 2026-10-24 and is kept as history. After the review of 1.0.0
(`paper/steps/J11_v2_review_response.md`, `J12_v2_completion.md`, decisions D30–D51) the claims stand as follows.

| ID | Claim as now stated | Status |
|---|---|---|
| C1 | The leverage law: per-pixel RLS ramp with leverage gain under A1–A2 (proven); high-probability secular bracket for the rank crossing in the idealised weighted window (proven); transfer to the truncated estimator empirical (E1, E1-S); real video: release collapse predicted, earlier losses not (E11); family: direction only (E10). | **E** (with the stated limits) |
| C2 | Residuals alone cannot separate retention from failed adaptation; every causal protection policy is a randomised horizon; the best horizon is a quantile (remark, critical fractile). | **E** (proofs); E13 diagnostic |
| C3 | Masked fit: exact error expectation with a coherence rule. | **E** |
| C4 | Kalman-margin masks. | not in the papers (since 1.0.0); the masks are fixed-margin boxes |
| C5 | Persistence: resettable clocks (Adams/Tanner), verify-once lock-in, k-miss re-verification, correlated looks; verifier rates measured (P10); V5 does not cure lock-in. | **E** |
| C6 | Numerical soundness of masked float32 iSVD. | not in the papers (since 1.0.0; D19) |
| C7 | On CDnet 2014, with IOM as a validation category: protecting stopped objects with a pretrained detector raises IOM F and stopped-object retention over no feedback; the tracker loop adds lock-in (E12); exact tests over six videos do not reach the 5 % level; baselines reported with their own and with our post-processing and grid budget (E14); measured per-frame cost on one desktop core with a synchronous detector (no real-time claim). Clean tests (preregistered): the detector-only gain holds on LASIESTA (E15) and does not recur in SBM-RGBD's stopped-object category (E16); baselines lead in overall F on both. | **E** on CDnet and LASIESTA; **not general** (E16) |
