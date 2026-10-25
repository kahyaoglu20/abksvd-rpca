# J4 — Protection policy: theory, method, evaluation

*Plan written 2026-10-24 after J1's diagnostics; to be refined with J1's
closing numbers before execution starts.*

## Starting point (J1)
- Relaxing the protection rules (no expiry, no motion requirement) raises
  coverage of stopped objects to ≈ the oracle's (0.98–1.00) and IOM F from
  0.352 to 0.546; the oracle reaches 0.710.
- With relaxed rules nearly all false positives (≈ 97 %) lie inside wrongly
  protected static regions: the remaining gap is **discrimination** between
  real stopped objects and model errors, not track continuity.
- The background model's own outline test is a weak discriminator (P04:
  α 0.43, β 0.38 at θ = 2).

## Question
Which protection policy maximises retention of real stopped objects while
bounding the persistence of locked-in model errors — and what can be proved
about it?

## Theory (C2, C5)
1. **Prop 2′ (irreducible ambiguity).** Two scenario classes with identical
   frame histories up to time t (object stops and will leave vs stays) are
   indistinguishable by every causal estimator up to t; the loss of any
   protection policy is bounded below by the Bayes risk of a stopping problem
   on the stop-duration law F_D. Elementary; cite pROST for the qualitative
   statement.
2. **Prop 6′ (bounded persistence).** For a protected error, persistence ≤
   T_p + T_rel + D_raw if the expiry statistic is non-decreasing while the
   error does not travel (non-resettability, D10); with a verifier that
   confirms an error with probability β per look and looks every T_v,
   E[persistence] ≤ (T_p + T_rel + D_raw)/(1 − β)·(geometric renewals), and a
   real object is retained for min(D, T_p) unverified, D with probability
   (1 − α)^{⌈D/T_v⌉} verified.
3. **Prop 7 (horizon).** Cost J(T_p) = c_abs (1 − v) E[(D − T_p)_+] +
   c_err p_err E[min(E, T_p)] + …; convex in T_p; optimum at a quantile of F_D
   (restate with the error-persistence law E, which J1/P03 show is not a point
   mass).
4. Each proposition: numerical pre-check, proof, check on the implemented
   loop (E5).

## Method variants (all as configuration options; ablations are switches)
- **P0** current: earned (motion) + expiry 15 s.
- **P1** relaxed: no motion requirement, expiry T_p from the quantile rule
  (F_D estimated leave-one-video-out on IOM, or from development data).
- **P2** verifier-in-the-loop: P1 + a semantic verifier (pretrained object
  detector, ONNX, CPU) looking at protected tracks under the token-bucket
  budget; a confirmed object is protected without expiry until it moves or a
  later look fails; a rejected one is released at once.
- **P3** frame-evidence verifier (P04's outline/illumination tests) in place
  of the detector — expected weak; reported.
- Kalman-derived masks (C4): box dilated by the Mahalanobis radius k of the
  predictive covariance vs the fixed 20 % margin; soft weights (EM view).

## Verifier acquisition (P2)
- A pretrained detector in ONNX form only (no pickles), from an official
  source (ONNX model zoo or the authors' own ONNX release), licence recorded;
  decoded by the existing `perception/backends/onnx.py` (extend if needed).
- Its error rates on CDnet protected tracks measured like P04 (α, β per
  look) on the development split and on IOM (diagnostic) — these numbers
  enter Prop 6′.
- The ground-truth-driven `simulated` model is never used on real data.

## Experiments
- **E5 (synthetic, confirmatory)**: injected errors (ghosts from bootstrap
  contamination, illumination bumps, flicker) + real stops with duration laws
  (exponential, log-normal, bimodal); policies P0–P3 with (α, β) grid;
  persistence histograms vs Prop 6′; empirical argmin J(T_p) vs quantile.
- **E4 (synthetic, confirmatory)**: margin k U-curve; soft vs hard.
- **E7-IOM (real)**: P0–P3 on IOM with leave-one-video-out parameters
  (D17); paired per-video comparisons; retention/ghost curves; development
  categories must not degrade beyond noise.

## Acceptance
- Props 2′, 6′, 7 proved and each checked numerically (bound holds in all
  sweeps; looseness reported).
- A policy that closes a declared share of the oracle gap on IOM *held-out*
  without degrading the development categories (paired test), or a reported
  negative result with its mechanism.

## Risks
- Detector classes do not cover IOM objects (a box, items on a sofa): measure
  per-class coverage; consider class-agnostic objectness.
- Detector cost on CPU: budget via the scheduler; report frames/s with and
  without the verifier.

## Progress log
- 2026-10-24 — verifier acquired: `onnx-community/yolov10s` (Hugging Face org of ONNX conversions),
  revision 7485ebdc9f6c, file `onnx/model.onnx` 29 187 904 bytes, SHA-256
  e2df1b4f5190e1ab4b7305181b2a80eb84ed7cc36d11aee0318781e91b0ad0b8 (matches the hub's LFS record);
  80 COCO classes from `config.json`; licence AGPL-3.0 (used, not redistributed). Input 1×3×640×640,
  output 1×300×6 (end-to-end NMS) → existing `yolo-nms` decoder, no new code. Works on IOM frames
  (cars, persons, couch, truck); ≈ 280 ms per full 640 frame on one loaded core. No COCO class for
  abandonedBox's cardboard box → class-agnostic use ("any confident detection overlapping the
  region"), α measured per video.

## Execution protocol E7-policy (declared 2026-10-24, before any verifier run)
Front-end frozen (`configs/paper.toml`). Variants (protection structure from T2; no parameter tuned):
| id | model | motion required (unverified) | unverified expiry T_p | verified | rejected |
|---|---|---|---|---|---|
| V0 = P0 | none | yes | 15 s | — | — |
| V4 = relaxed | none | no | ∞ | — | — |
| V1 | YOLOv10s verifier | yes | 15 s | protected, no expiry | released at once |
| V2 | YOLOv10s verifier | no | 15 s | protected, no expiry | released at once |
| V3 | YOLOv10s verifier | no | ∞ | protected, no expiry | released at once |
Verifier settings (`configs/paper_verifier.toml`): sync execution, nominal cost 150 ms with
`learn_costs=false` (deterministic budget), budget share 0.5 of the frame period, scheduler
defaults (verify new tracks, refresh every 4 s, keyframe sweep every 3 s), class-agnostic match
(any detection overlapping the track), one ONNX thread.
Data: IOM (6, test, diagnostic) + development split (25).
**Selection without test tuning**: (i) admissibility — a variant must not be worse than V0 on the
development split (paired Wilcoxon over 25 videos, one-sided, α = 0.05); (ii) among admissible
variants, leave-one-video-out on IOM: for each IOM video, pick the variant with the best mean F on
the other five, score it on the held-out video; the reported IOM result is the mean of the six
held-out scores. All variants' raw numbers are reported as well.
- 2026-10-24 — E7p done (registry card E7p): LOVO IOM F 0.614 (V2 every fold), development 0.614 → 0.651;
  with a verifier the expiry never binds (tracks verified within ≈ 1 s) → the horizon rule (Prop 7) is
  the fallback for no-verifier/no-budget operation; the operative theory with a verifier is Prop 6′(3)
  with the detector's α, β. Next in J4: measure α, β of the verifier per IOM video (like P04), E5
  synthetic confirmation of Props 6′/7 on the implemented loop, E4 Kalman margins.
