# J2 — Front-end tuning on the development split

*Plan written 2026-10-24, before any tuning run.*

## Question
Which segmentation front-end settings maximise detection quality on the
**development split** (D16: baseline, dynamicBackground, cameraJitter,
shadow, thermal — 25 videos), so that the closed-loop comparisons of J4/J7
run on a credible front-end? IOM and the five 2014-only categories are not
looked at during J2.

## Fixed during J2
- Protection policy P0 (current default: earned + 15 s expiry, anchor clock).
  The policy is J4's subject; the front-end affects all policies equally and
  J4/J7 report paired policy comparisons on the frozen front-end.
- Everything else at defaults unless in the grid below.

## Grid (declared; 36 configurations at most)
| Factor | Levels | Why |
|---|---|---|
| work-grid budget `background.max_pixels` | 20 000 (factor 2 at QVGA), 80 000 (factor 1) | small targets and boundary precision vs cost |
| detection `detect.pfa` | 1e-4, 1e-3, 1e-2 | recall/precision balance; pixel-level F rewards higher recall than the tracking-oriented default |
| mask post-filter `detect.median` (new option) | 0 (off), 3, 5 (majority vote on the work grid) | standard speckle removal in CDnet methods |
| stabilisation `background.stabilize` | off, on | cameraJitter; one global setting for all videos |

Forgetting factor and κ stay at defaults (they belong to the absorption law
and the policy; changing them would move J4's operating point).

## Protocol
- `experiments/j2_frontend_grid.py`: process pool over (configuration, video)
  pairs, single BLAS thread each, governor pinned, 30 fps assumed; masks are
  scored by the validated evaluator and deleted after scoring (only
  confusion matrices kept).
- Score: official overall rule restricted to the 5 development categories —
  mean over categories of the mean over videos of F.
- Selection: argmax score; ties within 0.005 broken by ms/frame.
- Report the full grid, per-category F of the selected configuration and of
  the default, and timing.

## Acceptance
- Selected configuration frozen as `code/abksvd-rpca/configs/paper.toml` and
  committed **before** any further IOM or 2014-category evaluation.
- Development score of the frozen configuration ≥ default; the gain reported
  with per-category values. If nothing beats the default by > 0.01, the
  default is frozen and that is reported.

## Risks
- The median filter interacts with small targets: reported per category.
- Stabilisation may hurt static-camera videos: decided on the overall
  development score, not per category.

## Outcome (2026-10-24) — closed
- 900/900 runs (36 configurations × 25 development videos), no failures; 7 231 s on 12 workers.
- **Determinism check**: the shipped `generic` profile uses a grid budget of 40 000 cells (not 20 000 as
  assumed when the grid was declared), so the grid point `mp20000_pfa0.0001_med0_stab0` is the default
  only on the 10 development videos whose grid is the same under both budgets — and on all 10 its
  confusion matrices are identical to the reference run W5. The other 15 videos change grid factor.
- **Selected (declared rule)**: best development F `mp80000_pfa0.001_med5_stab1` 0.6144 (37.7 ms);
  within 0.005: `mp80000_pfa0.01_med5_stab0` 0.6137 (13.1 ms) and `mp80000_pfa0.01_med5_stab1` 0.6112 →
  tie-break on ms/frame selects **`mp80000_pfa0.01_med5_stab0`**: development F **0.6137** vs reference
  0.526 (+0.088); per category baseline 0.687, dynamicBackground 0.573, cameraJitter 0.640,
  shadow 0.559, thermal 0.610. Timings measured under heavy load (D21); J6 re-measures on an idle machine.
- Main effects: the 5×5 majority filter is the largest single gain (+0.05 to +0.09 at fixed other
  factors); a higher P_fa helps only with the filter; full resolution helps modestly; stabilisation
  helps cameraJitter but not overall.
- Frozen as `code/abksvd-rpca/configs/paper.toml` (committed with this outcome, before any further
  IOM or 2014-category evaluation). Acceptance met.
