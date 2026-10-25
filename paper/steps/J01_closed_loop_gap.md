# J1 — Closed-loop gap analysis

*Plan written 2026-10-24, before the ablation results were examined.*

## Question
With the same background model and front-end, IOM F is 0.352 with the real
tracker loop and 0.710 with oracle protection (E09b). Which parts of the loop
account for the gap, and in what proportion?

## Hypotheses (from per-video oracle/real differences)
- H1 **Expiry**: the 15 s horizon releases genuinely long stops (streetLight
  cars at a light; parked cars). Removing the expiry recovers retention on
  those videos but re-creates lock-in on error-prone videos (tramstop,
  parking).
- H2 **Earned rule**: objects that appear in place (abandoned box, sofa
  items) never "move" and are never protected. Dropping the motion
  requirement recovers them but also protects in-place model errors
  (ghosts, illumination) → more lock-in.
- H3 **Track continuity / mask geometry**: even with both rules removed, some
  stopped objects are not covered by any confirmed track box during the stop
  (lost tracks, fragmented blobs, boxes smaller than the object). Measured
  directly as protection coverage.

## Design
1. Ablations on IOM + baseline (same front-end, governor pinned, 30 fps):
   `abl_noexpiry` (T_p = ∞), `abl_nomotionreq` (no motion requirement),
   `abl_noexpiry_nomotionreq` (both), against W4b (real) and E09b (oracle).
2. Protection-coverage probe (`experiments/probes/p05_protection_coverage.py`):
   per frame in the temporal ROI, for each configuration,
   - coverage = share of ground-truth motion pixels with foreground age ≥ 3 s
     inside the protection mask (what the oracle gives ≈ 1);
   - false protection = protected pixels that are ground-truth static;
   - lock-in = false-protected pixels that are also detected (FP caused by
     protection).
3. Retention/ghost curves for all configurations (`cdnet_retention.py`).

## Metrics and acceptance
- A table: IOM F / Re / Pr per configuration with per-video values; coverage
  and false protection per configuration; retention at 3–10, 10–30, 30–100 s.
- Acceptance: the gap 0.352 → 0.710 is attributed to H1/H2/H3 with each
  share quantified (coverage-based), and the attribution is consistent
  across at least 4 of the 6 videos — or the inconsistency is explained.

## Test-data discipline (recorded as D17)
IOM is the only CDnet category with long stops, so it is both the place
where the mechanism lives and the test set. J1 runs on IOM are **diagnostic**
(mechanism attribution, reported as such). No J1 number selects a parameter.
In J4, policy *structure* comes from theory and synthetic experiments;
any policy *parameter* estimated from data (e.g. a stop-duration quantile)
uses leave-one-video-out within IOM, and the reported IOM score is the
held-out one.

## Risks
- Ablation effects confounded by front-end weaknesses (low recall even at
  age 0–1 s): mitigated by reporting coverage, which does not depend on
  detection quality.
- 30 fps assumption affects seconds-based horizons: recorded; frame-based
  numbers reported alongside.

## Outcome (2026-10-24) — closed
Registry: J1 card; raw: `data/cdnet2014/runs/abl_*`, `experiments/results/p05/`.

| policy | IOM F | baseline F | coverage of stopped objects (pooled) | protection-caused share of FP |
|---|---|---|---|---|
| off | 0.294 | 0.582 | — | — |
| real (P0) | 0.352 | 0.669 | 0.23 | 0.75 |
| no expiry | 0.305 | 0.689 | 0.24 | 0.82 |
| no motion requirement | 0.468 | 0.721 | 0.66 | 0.96 |
| both relaxed | 0.546 | 0.756 | 0.90 | 0.99 |
| oracle (diagnostic) | 0.710 | 0.832 | 1.00 | 0.65 |

- **H2 confirmed, dominant**: the motion requirement removes most coverage
  (0.23 → 0.66 when dropped); streetLight 0.157 → 0.893 (tracks of cars
  that drove in fragment and are re-born while stopped, so they never
  "moved").
- **H1 confirmed, jointly**: expiry matters once in-place objects are
  protected (0.66 → 0.90; abandonedBox 0.372 → 0.844).
- **H3 small except tramstop**: with both rules relaxed coverage is 0.90
  pooled (≥ 0.99 on 5 of 6 videos; tramstop 0.45).
- **The residual gap is discrimination**: relaxing the rules makes
  protection-caused FP 96–99 % of all FP (parking, tramstop, winterDriveway
  degrade). Attribution consistent on 5 of 6 videos (sofa improves beyond
  the oracle with both relaxed — its oracle boxes are 64 % static pixels).
- **Mask geometry matters**: even oracle boxes are 54 % static pixels
  (pooled) → C4 (Kalman margins, soft/segmentation masks) is a real lever.
- Acceptance met. Consequence: J4 centres on discrimination (verifier) and
  mask geometry (D20).
