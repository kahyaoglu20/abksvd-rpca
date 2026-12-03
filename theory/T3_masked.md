# T3 — Accuracy under tracker masks (replaces Propositions 3–4)

*Release 2.0.0 (2026-12-03): superseded by Proposition 1 of the extended paper (masked fit, with the coherence rule rho <= |M| mu r / d and the noise cost below 2x while |M| < d/(2 mu r)). Kept as derivation history; the paper is authoritative.*

*Status 2026-10-24: Prop 3 proved (exact); Prop 4′ proved given Lemma A′
(T1). Checks: pre-check `experiments/probes/p06_masked_precheck.py`; E3 to run.*

## Setting
$U\in\mathbb R^{d\times r}$ orthonormal (the counted background basis), a
protection mask $M\subset\{1..d\}$, $M^c$ its complement, $U_M$ the rows in
$M$. Frame $x=Ua+\varphi+n$: background coefficients $a$, target $\varphi$
supported on $\Omega$, noise $n$ with i.i.d. entries of variance $\sigma^2$.
Leakage: the part of the target outside the mask, $\varphi_{\Omega\setminus M}$.

## Proposition 3 (masked coefficients)
Let $\rho_1,\dots,\rho_r$ be the eigenvalues of $U_M^\top U_M$ and
$\rho=\max_i\rho_i=\lVert U_M\rVert_2^2<1$. The masked least-squares
coefficients $\hat a=\arg\min_b\lVert x_{M^c}-U_{M^c}b\rVert$ are
$$
\hat a=G^{-1}U_{M^c}^\top x_{M^c},\qquad G=U_{M^c}^\top U_{M^c}=I-U_M^\top U_M ,
$$
and
1. $\hat a-a=G^{-1}U_{M^c}^\top(n_{M^c}+\varphi_{\Omega\setminus M})$;
2. $\mathbb E\lVert\hat a-a\rVert^2=\sigma^2\sum_{i=1}^r\frac{1}{1-\rho_i}+\lVert G^{-1}U_{M^c}^\top\varphi_{\Omega\setminus M}\rVert^2$ (exact);
3. $\lVert\hat a-a\rVert\le\big(\lVert U_{M^c}^\top n_{M^c}\rVert+\lVert U_{M^c}^\top\varphi_{\Omega\setminus M}\rVert\big)/(1-\rho)$;
4. the background inside the mask, $U_M\hat a$, errs by
   $\lVert U_M(\hat a-a)\rVert\le\sqrt\rho\,\lVert\hat a-a\rVert$;
5. cost: $G=I-U_M^\top U_M$ needs $O(|M|r^2)$, the rest $O(dr)$.

*Intuition.* Masking removes the rows that carry a share $\rho_i$ of each
background direction; the remaining rows estimate that direction with
variance inflated by $1/(1-\rho_i)$.

*Proof.* $U^\top U=I$ splits as $U_M^\top U_M+U_{M^c}^\top U_{M^c}=I$, so
$G=I-U_M^\top U_M$, whose eigenvalues are $1-\rho_i>0$. Substituting
$x_{M^c}=U_{M^c}a+\varphi_{M^c}+n_{M^c}$ (with $\varphi_{M^c}=\varphi_{\Omega\setminus M}$)
gives (1). For (2): $\mathbb E[n_{M^c}n_{M^c}^\top]=\sigma^2I$, so the noise term
has covariance $\sigma^2G^{-1}U_{M^c}^\top U_{M^c}G^{-1}=\sigma^2G^{-1}$,
whose trace is $\sigma^2\sum_i(1-\rho_i)^{-1}$; the cross term with the
deterministic leakage has mean zero. (3) follows from
$\lVert G^{-1}\rVert_2=(1-\rho)^{-1}$ and the triangle inequality; (4) from
$\lVert U_M\rVert_2=\sqrt\rho$. ∎

*Remarks.* (i) Unmasked ($\rho_i=0$) the error is $\sigma^2r$; the price of
masking is the excess $\sigma^2\sum\rho_i/(1-\rho_i)$, i.e. it depends on how
much background energy the masked rows carry, not on how many rows there
are — a mask over a textureless region is nearly free, one over the
dominant structure of the scene is not. (ii) $\rho<1$ is the identifiability
condition; the implementation adds $10^{-6}$ to the diagonal of $G$.
(iii) For the mean (constant) component $\rho_1\approx|M|/d$.

## Proposition 4′ (masked update: no absorption, frozen rows, release transient)
Assume Lemma A′ (T1): the loading $\beta_p$ of a pixel follows exponentially
weighted RLS on the scores $z_t$, with innovation $\iota_{t,p}=c_{t,p}-\beta_{p,t-1}^\top z_t$.
While $p\in M$ the cleaned value is imputed by the current fit,
$c_{t,p}=\beta_{p,t-1}^\top z_t$. Then
1. **No absorption**: $\iota_{t,p}=0$, so $\beta_p$ is unchanged — the
   target never enters the model at masked pixels, for any duration.
2. **Frozen rows**: the fit at $p$ is $\beta_{p,t_0}^\top z_t$. Background
   change carried by the scores (global illumination, the drift of the
   coefficients) is followed exactly; change of the pixel's own loading
   $\beta^\star_{p,t}$ is not, and the bias after $D$ frames is
   $|(\beta^\star_{p,t_0+D}-\beta_{p,t_0})^\top z_t|$ — for linear local
   drift $\beta^\star_{p,t}=\beta^\star_{p,t_0}+(t-t_0)\delta_p$ it grows
   **linearly** in $D$ (it does not saturate: frozen rows have no
   forgetting to balance the drift).
3. **Release transient**: after release the innovation is the accumulated
   bias, and by Lemma A′ it is unlearned like a raw-learned change: it
   decays as $\prod_k(1-h_{t_0+D+k})$, so the post-release error lasts the
   raw-learning absorption time of Proposition 1′ for a "target" whose
   contrast is the bias.
4. **Leakage**: pixels of $\Omega$ outside $M$ get the cleaning operator's
   innovation and are absorbed by Proposition 1′ independently of the
   masked ones; with impute-with-halo cleaning they are protected until
   release, with soft cleaning they leak at once.

*Proof.* (1)–(2): substitute the imputed value in the RLS recursion of
Lemma A′: the update term is $R_t^{-1}z_t\cdot0$. (3): Lemma A′ with
$\iota$ equal to the residual, as in Proposition 1′(a) raw case. (4): the
recursion is per pixel. ∎

## Consequence for design
Mask cost (Prop 3) depends on background energy under the mask, mask
benefit (Prop 4′.1) on target coverage; leakage is absorbed at the
cleaning operator's rate. Kalman-derived margins (C4) trade exactly these:
a larger margin lowers leakage and raises $\rho$.
