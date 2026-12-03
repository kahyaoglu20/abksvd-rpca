# T2 — The closed loop: ambiguity, persistence, horizon (Props 2′, 6′, 7)

*Release 2.0.0 (2026-12-03): superseded by Section 5 of the extended paper. Map: Prop 2' = Proposition 2 (with the retention-adaptation equivalence added and the stopping reduction restated); Prop 6' = Proposition 3 (resettable clocks credited to Adams 1936 and Tanner 1951; verify-once, k-miss re-verification and correlated looks added); Prop 7 = Remark (quantile horizon, critical fractile). Kept as derivation history; the paper is authoritative.*

*Status 2026-10-24: statements and proofs drafted; pre-check
`experiments/probes/p07_loop_precheck.py`; E5 (synthetic, implemented loop)
to follow (J4).*

## Setting
Candidate regions for protection are either **objects** that stopped
(stop duration $D\sim F_D$) or **model errors** (ghosts, illumination,
clutter) whose source lasts $E\sim F_E$ ($E=\infty$ for a ghost: it never
disappears unless the model learns the revealed background). A policy
protects a region from its start; protection ends when an **expiry
statistic** $\tau$ reaches the horizon $T_p$, or when a verifier rejects it.
After protection ends, release takes $T_{\rm rel}$ and learning $D_{\rm raw}$
frames (Prop 1′).

## Proposition 2′ (irreducible ambiguity)
Let two scenario classes coincide in law on the frames up to time $t$: an
object stopped at $t_0$ that will leave at $t_0+D$ with $D>t-t_0$, and one
that will stay. Every causal policy takes the same decision at $t$ (in law)
in both. If, given the elapsed stop time $s=t-t_0$, the frames carry no
information on the remaining stop time, every causal protection policy is
equivalent to a stopping rule on $s$ (possibly randomised), and its loss is
bounded below by the best time-based rule's loss (Prop 7).

*Proof.* Measurability of the decision with respect to the frame
σ-algebra up to $t$, on which the two laws agree; conditional independence
reduces any decision to a function of $s$. ∎ *(Elementary; the conflict is
stated qualitatively in pROST, 2014. What is new is the reduction to a
stopping problem and its solution, Prop 7.)*

## Proposition 6′ (persistence of a protected model error)
Let an error region be protected from time 0 and never travel.
1. **Non-resettable clock** ($\tau$ grows at unit rate while the region does
   not travel): persistence $\le T_p+T_{\rm rel}+D_{\rm raw}$.
2. **Resettable clock**: if the statistic restarts at the events of a
   Poisson process of rate $\lambda$ (e.g. frames where the error's centroid
   jitter makes its speed estimate exceed the "travelling" threshold),
   protection ends at the first gap of length $T_p$ between events, and
   $$\mathbb E[\text{protection}]=\frac{e^{\lambda T_p}-1}{\lambda}$$
   — **exponential in the horizon**; persistence adds $T_{\rm rel}+D_{\rm raw}$.
3. **Verifier**: if a look before each expiry confirms the error with
   probability $\beta$ and a confirmation renews protection for $T_p$ (with
   a non-resettable clock), the number of protection periods is geometric
   and $\mathbb E[\text{persistence}]\le T_p/(1-\beta)+T_{\rm rel}+D_{\rm raw}$;
   the error heals almost surely when $\beta<1$.
   A real object stopped for $D$ is retained for $\min(D,T_p)$ unverified,
   and for $D$ with probability $(1-\alpha)^{\lceil D/T_p\rceil-1}$ when
   verified before each expiry ($\alpha$: probability a look misses it).

*Proof.* (1) $\tau$ reaches $T_p$ at time $T_p$. (2) Classical: let
$m(T)$ be the expected waiting time for a gap $\ge T$ in a Poisson process
started afresh at 0. Conditioning on the first event time $X\sim{\rm Exp}(\lambda)$:
$m=\mathbb E[T\,1\{X\ge T\}]+\mathbb E[(X+m)1\{X<T\}]$, which gives
$m\,e^{-\lambda T}=\lambda^{-1}(1-e^{-\lambda T})$, i.e.
$m=(e^{\lambda T}-1)/\lambda$. (3) Geometric number of periods with
success probability $1-\beta$ per look; Borel–Cantelli for a.s. healing. ∎

*Consequence (observed, P03).* With $T_p=15$ s, a jitter rate of one reset
every 10 s already gives $\mathbb E\approx 35$ s; every 5 s gives ≈ 95 s; the
parking ghost was protected ≈ 65 s. The fix (anchor clock, D10) moves the
loop from regime (2) to regime (1).

## Proposition 7 (optimal horizon)
With $n_o$ objects and $n_e$ errors per unit time, cost $c_{\rm abs}$ per
unit time a stopped object is not protected and $c_{\rm err}$ per unit time an
error is kept alive by protection, a time-based policy with horizon $T$
(non-resettable clock) costs
$$
J(T)=c_{\rm abs}\,n_o\,\mathbb E(D-T)_+ \;+\; c_{\rm err}\,n_e\,\mathbb E\min(E,T).
$$
$J'(T)=-c_{\rm abs}n_oP(D>T)+c_{\rm err}n_eP(E>T)$. For ghosts ($E=\infty$)
$J$ is convex and
$$
P(D>T^\star)=q:=\frac{c_{\rm err}n_e}{c_{\rm abs}n_o}\ \Longrightarrow\ T^\star=F_D^{-1}(1-q),
$$
a quantile of the stop-duration law ($T^\star=0$ if $q\ge1$). For general $E$
the optimum solves $P(D>T)/P(E>T)=q$; it is unique if
$P(D>T)/P(E>T)$ is monotone (e.g. $D$ has the heavier tail).

*Proof.* $\frac{d}{dT}\mathbb E(D-T)_+=-P(D>T)$ and
$\frac{d}{dT}\mathbb E\min(E,T)=P(E>T)$; second derivative
$c_{\rm abs}n_of_D(T)\ge0$ when $E=\infty$. ∎

*Use.* $F_D$ is estimated from data (ground-truth foreground-age profiles,
leave-one-video-out on IOM; D17); $q$ is a stated operating preference
(the ratio of error to absorption cost) — reported as a curve, not tuned.
