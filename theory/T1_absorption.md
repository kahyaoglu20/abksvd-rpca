# T1 — The absorption law (replaces Proposition 1)

*Release 2.0.0 (2026-12-03): superseded by Section 4 of the extended paper, which states the assumptions A1 (projection approximation) and A2 (scores blind to the target) and replaces the calibrated part (b) below by a proof: Lemma 3 (noise edge of the weighted window) and Theorem 1(b) (secular bracket). Map: Lemma A = Lemma 1; Lemma A' = Lemma 2; Proposition 1' = Theorem 1; family = Corollary 1. Kept as derivation history; the paper is authoritative.*

*Status (2026-10-24): Lemma A proved (exact); Lemma A′ proved under the
incoherence approximation; Proposition 1′ **confirmed by E1** (2 880 runs,
10 seeds): |error| median 2 frames, relative error 0.130 [0.114, 0.143];
crossing part essentially exact (median 0, IQR [−1, 0]); leverage part
over-predicts by 5–9 %. Part (b) is still a calibrated approximation (noise
slot ≈ dσ²), not a theorem.*

## Setting

Cleaned columns $c_t\in\mathbb R^d$ (the frame after the cleaning operator).
Weighted data matrix $X_t=[\,c_t,\ \sqrt f\,c_{t-1},\ f\,c_{t-2},\ \dots]$, so
$X_tX_t^\top=C_t=\sum_{j\ge0}f^j c_{t-j}c_{t-j}^\top$. The model keeps the top $k$
left singular vectors $U_t$ and singular values $s_1\ge\dots\ge s_k$ of $X_t$;
$r_t\le k$ of them are *counted* ($s_i>\tau^{1/2}$, $\tau=(m\hat\sigma(\sqrt d+\sqrt{n_{\rm eff}}))^2$).
The fit of a frame is $b=U_r v$ with $v$ the (robust) coefficients.

## Lemma A — weighted PCA is per-pixel weighted regression on its own scores

Let $X=USV^\top+E$ with $E V=0$ (exact rank-$k$ truncation). Put
$z_j:=U^\top c_{t-j}$ (the scores of past columns in the *current* basis). Then
for every pixel $p$
$$
U_{p,:}=\Big(\sum_j f^j\,c_{t-j,p}\,z_j^\top\Big)\Big(\sum_j f^j z_jz_j^\top\Big)^{-1}.
$$
*Proof.* $A:=SV^\top$ has columns $A_{:,j}=\sqrt{f^j}\,z_j$ because
$U^\top X=U^\top(USV^\top+E)=SV^\top$ ($U^\top E=0$). Row $p$ of $X$ is
$X_{p,:}=U_{p,:}A+E_{p,:}$, and $E V=0$ gives $X_{p,:}V=U_{p,:}S$, i.e.
$U_{p,:}=X_{p,:}VS^{-1}=X_{p,:}A^\top(AA^\top)^{-1}$ since $AA^\top=S^2$.
Writing the products as sums over $j$ gives the claim. ∎

So the model's value at pixel $p$ for a frame with scores $v$ is
$U_{p,:}v$: the exponentially weighted least-squares prediction of that pixel
from the scores. Nothing in the lemma is approximate.

## Lemma A′ — recursion (RLS form)

Assume the score history $(z_j)$, expressed in a fixed basis of the counted
subspace, is not changed by the values of the pixels in a small support
$\Omega$ ("incoherence": the rows in $\Omega$ carry a negligible share of
$C_t$; the robust projection estimates $v$ from the other pixels). Then for
$p\in\Omega$ the loading $\beta_{p,t}=U_{p,:}$ obeys exponentially weighted
recursive least squares,
$$
R_t=fR_{t-1}+z_tz_t^\top,\qquad
\beta_{p,t}=\beta_{p,t-1}+R_t^{-1}z_t\,\iota_{t,p},\qquad
\iota_{t,p}=c_{t,p}-\beta_{p,t-1}^\top z_t ,
$$
and the fit of the *same* frame moves by $h_t\,\iota_{t,p}$ with the
**leverage** $h_t=z_t^\top R_t^{-1}z_t\in[0,1)$. In the model's own basis
$R_{t-1}=\operatorname{diag}(s_1^2,\dots,s_r^2)$, so
$h_t=\eta_t/(f+\eta_t)$, $\eta_t=\sum_{k\le r}v_k^2/s_k^2$, readable from
the model at every frame. For stationary scores,
$\mathbb E\,h_t\approx r(1-f)$: each active background component adds
$(1-f)$ to the rate at which *any* persistent change is learned.

*Proof.* Standard RLS algebra (Sherman–Morrison) applied to the weighted LS
problem of Lemma A with regressors $z_j$ held fixed. ∎

## Proposition 1′ — two absorption mechanisms

A target with constant contrast $c$ (in noise units $\sigma$) stops on
$\Omega$ at $t_0$. Let $\delta_t$ be the target's share in the fit (σ units)
and $\iota_t$ the cleaning operator's innovation on $\Omega$:
soft: $\iota=\kappa$ while $c-\delta>\kappa$, then $c-\delta$;
impute: $\iota=0$; impute + release: $0$ for $T_{\rm rel}$ frames, then $c-\delta$;
masked (tracker): $0$ while protected.

**(a) Leverage ramp.** By Lemma A′, $\delta$ follows the RLS recursion driven
by $\iota$; absorption happens at
$D_{\rm lev}=\min\{D:\ c-\delta_{t_0+D}<\kappa_{\rm det}\ \text{(held)}\}$.
Closed forms with constant leverage $h$:
$$
\text{soft: } D_{\rm lev}\approx\frac{c-\kappa_{\rm det}}{\kappa\,h},\qquad
\text{raw: } D_{\rm lev}\approx\frac{\ln(c/\kappa_{\rm det})}{-\ln(1-h)},\qquad
\text{impute or masked: } D_{\rm lev}=\infty .
$$
$D_{\rm lev}$ **does not depend on the target's size**; it shrinks with
background activity ($h\approx r(1-f)$) and grows with contrast.

**(b) Rank-crossing cascade.** The part of the leak that the ramp has not yet
absorbed, $E_{\rm new}(D)=\sum_{k<D}f^{D-1-k}\,|\Omega|\,\sigma^2\,\iota_{t_0+k}^2$,
accumulates in an uncounted slot whose noise energy is about $d\sigma^2$ (the
latest noise column; observed $s_{r+1}\approx\sigma\sqrt d$ before onset). A
new counted component — carrying the target's shape — appears when
$$
E_{\rm new}(D)+d\sigma^2\ \gtrsim\ \tau=m^2\sigma^2(\sqrt d+\sqrt{n_{\rm eff}})^2 ,
$$
after which the projection explains the target at once. This is the
original Proposition 1 with two corrections: the noise floor $d\sigma^2$
(which lowers the size threshold by $\approx 40\%$ at $d=19\,200$,
$n_{\rm eff}=33$, $m=1.5$) and the depletion of the leak by the ramp.
$D_{\rm rank}$ **does** depend on size.

**Absorption time** $D^\star\approx\min(D_{\rm lev},D_{\rm rank})$.

### Consequences (to check)
1. Soft-threshold trackers absorb *every* stopped target, small ones included,
   in a time linear in contrast and inversely proportional to background
   activity — the original Proposition 1 said small targets are never absorbed.
2. Impute + release: $D^\star=T_{\rm rel}+\min(D^{\rm raw}_{\rm lev},D^{\rm raw}_{\rm rank})$;
   large targets $T_{\rm rel}+1$–$3$ frames, small ones up to
   $T_{\rm rel}+\ln(c/\kappa_{\rm det})/h$.
3. Retention is a design parameter only for operators with zero innovation
   (impute, masks); any leaking operator has a finite, predictable retention.
4. The same law applies to GRASTA/GROUSE-type trackers with their effective
   per-pixel gain (for a small step $\eta$: $h\approx\eta\lVert w\rVert^2$).

## Evidence so far
- P01 (implemented, 1 seed): soft absorption nearly size-independent, ∝ contrast;
  scalar leverage law within 5–10 % for 10 frames.
- P02 smoke (f = 0.97, 10×10, c = 10, soft): vector RLS law **26**, measured **26**
  (implemented and idealised); scalar law 32. Full P02 running.
- Crossing check (P01 trace, 22×22, soft): with the noise floor the crossing is
  predicted at frame ≈ 12 (observed rank change between frames 10 and 15;
  absorption at 15); the original formula gives 21.

## Open
- Make (b) rigorous: the noise-slot energy in the truncated iSVD vs the exact
  window (BBP / information-plus-noise with exponential weights). P02 shows the
  exact window and the truncated iSVD absorb identically, so the slot energy
  must be a property of the weighted window, not of the truncation.
- E1 smoke run: leverage-dominated soft cases are absorbed ≈ 25 % *earlier*
  than the RLS law predicts, sometimes together with a rank change at
  absorption. Candidate explanation: a true background component just below
  the rank threshold acquires the leak (its temporal pattern overlaps the
  step) and is pushed over the threshold — an "assisted crossing" whose floor
  is that component's s², not dσ². Test offline with the saved clean passes
  (`experiments/results/e01/clean/*.npz`, which keep s at onset).
- Ghosts after departure follow the same law with the sign reversed (the
  model must *unlearn* $\delta$): ghost duration = absorption time of the
  revealed background. To verify.
