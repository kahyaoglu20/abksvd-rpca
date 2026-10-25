# J5 — Accuracy under tracker masks (C3)

*Plan written 2026-10-24.*

## Question
What does masking guarantee for (i) the coefficients of the current frame,
(ii) the background shown inside the mask, (iii) the subspace while a
region stays masked, and (iv) the transient after release?

## Statements to prove (restating Props 3–4 of the proposal; D6)
- **Prop 3 (masked coefficients, exact).** Orthonormal U (d×r), mask M,
  ρ_i = eigenvalues of U_MᵀU_M, ρ = max ρ_i < 1. Masked LS
  â = G⁻¹U_{Mᶜ}ᵀx_{Mᶜ}, G = I − U_MᵀU_M. For x = Ua + φ + n with i.i.d.
  noise of variance σ² and a target φ leaking ε outside M:
  E‖â − a‖² = σ² Σ_i 1/(1 − ρ_i) + ‖G⁻¹U_{Mᶜ}ᵀφ_{Mᶜ}‖²  (exact),
  ‖â − a‖ ≤ (‖U_{Mᶜ}ᵀn_{Mᶜ}‖ + ‖U_{Mᶜ}ᵀφ_{Ω∖M}‖)/(1 − ρ),
  and the background inside the mask errs by ‖U_M(â − a)‖ ≤ √ρ‖â − a‖.
  Cost O(|M| r² + d r).
- **Prop 4′ (masked update).** With imputation of masked pixels by the
  current fit, Lemma A′ gives zero innovation on M: (a) masked pixels are
  never absorbed, for any stop duration; (b) their loadings are frozen, so
  background change that lies in the span of the scores (global
  illumination, coefficient drift) is still followed exactly, while change
  of the masked pixels' own loadings (local appearance change) accumulates
  as bias ‖β_p(t₀+D) − β_p(t₀)‖ — linear in D for linear local drift, not
  saturating (the proposal's saturation claim is wrong for frozen rows);
  (c) after release the bias is unlearned at the leverage rate
  (Π(1 − h_t) decay), i.e. a ghost-like transient whose duration follows
  Prop 1′'s raw-learning law.
- **Leakage**: pixels of the target outside the mask (ε) are absorbed by
  Prop 1′ at their own innovation; masks must cover the target or rely on
  imputation of outliers (the pipeline's halo) for those pixels.

## Checks
- **Pre-check** (exact algebra, small d): Monte Carlo of Prop 3's expectation
  formula and bound for random and structured masks (ρ from 0 to 0.95).
- **E3 (confirmatory)** on `RobustSubspace` with the synthetic scene:
  masks of varying size/placement (ρ sweep), leakage ε ∈ {0, 0.05, 0.1,
  0.3}, global vs local drift, protection duration D; measure coefficient
  error, in-mask background error, absorption (none expected for ε = 0),
  bias growth in D, post-release transient vs Prop 1′.
- Acceptance: Prop 3 expectation within Monte Carlo error (≤ 3 % relative,
  20 seeds); bound holds in all runs with looseness reported; Prop 4′ (a)
  zero absorption for ε = 0 at every D; (b) bias slope matches the local
  drift rate within 10 %; (c) post-release transient predicted by Prop 1′
  within its E1 accuracy.

## Output
`theory/T3_masked.md` (statements, proofs), pre-check script, E3 script and
card, figure (bound/measured vs ρ; bias vs D, global vs local).
