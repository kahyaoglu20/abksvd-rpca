# Experiment registry

Every experiment, exploratory or confirmatory, gets a card: question, hypothesis or plan,
command, code version, date, result, conclusion and status. Numbers in the paper may only come
from cards marked *confirmatory* (diagnostic numbers are labelled as such). Until the package is under git, "code version"
is the first 16 hex digits of the SHA-256 over the sorted
`sha256sum` list of `code/abksvd-rpca/src/**/*.py` (and of the script itself).

Machine for all cards below unless stated: Intel Core i7-14700HX, Windows 11,
Python 3.13.3, NumPy 2.2.5 (scipy-openblas 0.3.28), SciPy 1.17.0,
ONNX Runtime 1.20.1; BLAS threads pinned to 1.

---

### R00 — Reproduction of the handed-over evidence
- Question: does everything in `evidence/` (the evidence of the handed-over release; not part of
  this repository) reproduce on this machine?
- Hypothesis / prediction: identical quality numbers (deterministic seeds); timings within noise.
- Config: defaults.   Seeds: as in the scripts (bench: built-in; pilot: 7, 8, 9).
- Command: `PYTHONPATH=src python -m pytest -q` (in `code/abksvd-rpca`); `python -m abksvd bench --threads 1` (± `--ai`); `python evidence/pilot/pilot_feedback_ablation.py`; `python evidence/previous_release_diagnosis/diagnose_stable_lambda.py` — all with `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`.
- Code version: src `36f3b5e0806b65c7`   Date: 2026-10-23   Hardware: as above
- Outputs: `experiments/results/r00_reproduction/`
- Result: 65/65 tests pass. Benchmarks: pixel F, MOTA, IDF1, IDSW, FP/frame identical to `evidence/benchmarks/` in all 6 scenarios, with and without the simulated model; ms/frame 4–15 % lower than recorded (e.g. crossing 3.50 vs 3.87). Pilot identical (recall 0.946 ± 0.049 vs 0.793 ± 0.107; MOTA 0.783 vs 0.667; IDF1 0.819 vs 0.717). Diagnosis identical (λ = 7.22·10⁻⁴, rank(L) = 1).
- Conclusion: the handed-over state is reproducible; nothing failed to reproduce.
- Status: confirmatory (for the reproduction claim only)

### P01 — Which mechanism governs absorption in the implemented estimator?
- Question: does Proposition 1 (absorption when accumulated leak energy S_D‖q‖² crosses the rank threshold τ) predict the absorption time of `RobustSubspace` as implemented?
- Hypothesis / prediction: three candidate laws logged side by side — L1 (Proposition 1 as written), L2 (rank-one running-mean ramp: fit on Ω climbs (1 − f)·κσ per frame under soft cleaning, decays like f^D under raw learning), L3 (only the temporally novel part of the leak forms a component: energy ‖q‖²S_D f^D must cross τ).
- Config: in-script. 120×160 grid; background = mean image + 2 slowly varying smooth patterns (periods 420, 690 frames); σ = 0.012; one square target of constant contrast c·σ, stationary from k = 0; `RobustSubspace(rank_max=6, κ=2.5, soft prox, margin 1.5)`, float32, PCP-free SVD seed from 60 clean frames, warm-up max(300, 8 n_eff) frames. Sweep f ∈ {0.95, 0.97, 0.99}, side ∈ {3, 6, 10, 15, 22}, c ∈ {5, 10, 20}, operator ∈ {soft, impute + release T ∈ {0, 30}}; plus a no-mean-image control (f = 0.97, c = 10, soft). Absorbed = median over Ω of |e|/σ̂ below Φ⁻¹(1 − 10⁻⁴/2) = 3.89 for 5 consecutive frames. Seed 11 only.
- Command: `python experiments/probes/p01_absorption_mechanism.py --out experiments/results/p01`, then `python experiments/probes/p01_analyse.py`
- Code version: src `36f3b5e0806b65c7`, script `e6a28cf489b4180c`   Date: 2026-10-23
- Outputs: `experiments/results/p01/` (`summary.csv`, five `trace_*.csv`, `analysis.txt`, `environment.txt`); log `experiments/results/p01_log.txt`
- Result:
  * **Soft cleaning: Proposition 1 fails.** 45/45 runs absorbed; in 30 of them L1 predicts no absorption at all (targets of 9–100 cells are absorbed in 6–260 frames). With a mean image, absorption time is almost independent of size (f = 0.97, c = 10: 28, 26, 26, 24 frames for 9–225 cells; 15 for 484) and grows with contrast. The rank-one ramp L2 has the right shape but is ~3× too slow (measured/L2 median 0.32).
  * **Leverage law (new).** The fit over Ω climbs by h_t × (leak level) per frame with h_t = Σ_k v_k²/s_k², the leverage of the current frame in the counted components, readable from the model's state. Here h ≈ 0.079 ≈ 2.6(1 − f). Cumulative prediction vs measured gain (σ units, f = 0.97, c = 10, 3×3 target): 0.89 vs 0.95 at k = 5, 1.88 vs 2.09 at k = 10, 3.81 vs 4.62 at k = 20, 5.64 vs 7.31 at k = 30 (rank-one ramp: 0.25, 0.62, 1.37, 2.12). Under-prediction grows to ~25 % by k = 30; unexplained so far.
  * **Raw learning of large targets: Proposition 1's instance holds.** Release with area ≥ 100 and c ≥ 10: measured − min(L1, L3) has median −1 frame (range −2 to +4); absorption = T_rel + 1–3 frames. A rank jump and cascade are visible in the traces (rank 2 → 3; residual falls from 7σ to 1.4σ within ~5 frames).
  * **Small targets under raw learning** (≤ 36 cells): in 14/36 runs L1 and L3 predict no crossing, yet absorption takes 2–154 frames after release — the leverage mechanism again.
  * **Without a mean image** absorption becomes size-dependent (9 → 47, 36 → 39, 100 → 29, 225 → 18, 484 → 10 frames): the rank-crossing mechanism matters more when there is no constant component to rotate.
  * Anomaly to explain: f = 0.99, 3×3, c = 10 with release T = 30 is absorbed at 184 frames, i.e. later than with T = 0 (43); possibly halo/age interplay on a tiny support.
- Conclusion: absorption in this estimator has (at least) two mechanisms — a per-pixel *leverage ramp* through the components already counted (size-independent, set by background variability and f) and a *rank-crossing cascade* (size-dependent, Proposition 1 with a noise-floor correction). The absorption time is roughly the earlier of the two. Proposition 1 must be restated; E1 must use scenes with a mean image and log the leverage.
- Status: exploratory (one seed; one background family; not yet the idealised exact-covariance check)

### P02 — Idealised vs implemented estimator; predicting absorption from the clean background
- Question: (i) does Brand truncation change absorption? (ii) can absorption time be predicted from the *clean* background alone (no target) by Lemma A′?
- Hypothesis / prediction: (i) no; (ii) vector RLS law for the leverage mechanism, plus the noise-floor rank-crossing (`theory/T1_absorption.md`), D* = min(D_lev, D_rank).
- Config: `absorption_lib.SceneSpec()` defaults; f ∈ {0.95, 0.97}; seeds 11, 12, 13; side ∈ {3, 10, 22}; c ∈ {10, 20}; op ∈ {soft, release T=0, release T=30}; estimators `implemented` (RobustSubspace) and `ideal` (exact weighted-window SVD, L = 8 n_eff). Clean and target passes share the noise stream (common random numbers).
- Command: `python experiments/probes/p02_idealised.py --out experiments/results/p02`; `python experiments/probes/p02_analyse.py`
- Code version: git `b5f12e8` + uncommitted `absorption_lib.py` (committed with this card)   Date: 2026-10-23
- Outputs: `experiments/results/p02/` (`summary.csv`, traces, `analysis.txt`), log `experiments/results/p02_log.txt`
- Result: (i) implemented − ideal absorption time: median 0, mean |diff| 0.2, max 4 frames (108 pairs, 216 runs). (ii) Leverage law alone over-predicts where the cascade comes first (raw learning of large targets: measured 1–2 frames after release vs 22–74 predicted). Combined law on the implemented estimator: |predicted − measured| median **1 frame**, 71 % within 3 frames, 87 % within 10, 90th percentile 17; median relative error (after release) 0.15 soft, 0.17 release T=0, 0.14 release T=30. Largest remaining misses: soft cleaning, seed 13 (drift phase), over-prediction.
- Conclusion: absorption is predicted from the background alone; the idealised theory carries over to the shipped estimator. The crossing predictor here uses the early-phase approximation (ι constant); E1 will use the RLS innovations and more seeds.
- Status: exploratory

### V01 — CDnet evaluator vs the official MATLAB code
- Question: does `abksvd.eval.cdnet` reproduce the official confusion matrices exactly?
- Config: masks of run `w4_feedback_on` (IOM + baseline, 10 videos); official `processVideoFolder.m` from MatlabCode2014 (unmodified), MATLAB R2024a.
- Command: `matlab -batch "addpath('pkg/experiments'); validate_cdnet_matlab(<dataset>, <masks>, <MatlabCode2014/matlab>, cm_matlab.csv, {'intermittentObjectMotion','baseline'})"`; `python experiments/validate_cdnet.py <run>/cm.csv cm_matlab.csv`
- Date: 2026-10-23
- Result: 10/10 videos, TP, FP, FN, TN, SE identical (exact integers).
- Conclusion: the evaluator is validated; category/overall averaging follows `Stats.m` (mean of per-video metrics).
- Status: confirmatory

### W4 — Early real-data probe: CDnet IOM + baseline, feedback on vs off
- Question: does tracker feedback help on real intermittent object motion, and what fails?
- Config: default pipeline, `device.profile="generic"`, governor pinned at level 0, fps assumed 30, no model; arm "off" = `background.protect_still_s=0`. Mask = detector foreground on the 160×120-class work grid, nearest-neighbour upsampled.
- Command: `python experiments/cdnet_run.py --dataset <cdnet>/dataset --tag w4_feedback_on|w4_feedback_off --categories intermittentObjectMotion baseline [--set background.protect_still_s=0.0]`
- Code version: git `b5f12e8` + `eval/cdnet.py`, `experiments/cdnet_run.py`   Date: 2026-10-23
- Outputs: `data/cdnet2014/runs/w4_*` (masks, `cm.csv`, `summary.json`; outside the repo — large)
- Result (category means): IOM F 0.346 on vs 0.294 off (recall 0.380 vs 0.198, precision 0.417 vs 0.637, PWC 12.2 vs 5.9); baseline F 0.689 vs 0.582. Per video (F on/off): abandonedBox 0.681/0.368, sofa 0.478/0.415, office 0.583/0.210 (baseline; a person standing still) — but parking 0.258/0.200 with FP ×33 and tramstop 0.164/0.346 with FP ×80. 3.6–8.2 ms/frame (two runs in parallel on the machine).
- Conclusion: feedback delivers the predicted retention gains on real stops, and the closed-loop failure mode (locked-in errors) is real and large. See P03.
- Status: exploratory (one parameter set, no tuning; the default 15 s horizon)

### P03 — Why feedback locks in false positives (CDnet parking)
- Question: what keeps erroneous regions protected beyond T_p + T_rel ≈ 18 s?
- Command: `python experiments/probes/p03_lockin_diagnosis.py <cdnet>/dataset parking`
- Result: track #176 is protected from ≈ frame 335 to ≈ 2300 (≈ 65 s at 30 fps) with 35–67 % of its box on ground-truth *static* pixels; its stillness clock restarts again and again (still_s 1.8, 6.8, 2.9, 1.5, 4.8, 0.0, 2.0, 7.0, 12.0 s …) and never reaches the 15 s expiry: stillness was decided by the Kalman speed (> 0.25 body sizes/s), and the jittering centroid of a model error trips it.
- Conclusion: Proposition 6's persistence bound needs an assumption the implementation violated — **the expiry statistic must not be resettable by the error's own fluctuations**. Fix: stillness = time since the centre last left an anchor by more than `track.still_radius` (1 body size). Theory consequence recorded in `DECISIONS.md` D10.
- Status: exploratory (diagnosis)

### R01 — Regression check of the anchor-based stillness clock
- Question: does the fix change anything on the synthetic benchmark and the pilot?
- Command: as R00 (bench, pilot) after the change; `pytest` (72 tests incl. `test_stillness_clock_ignores_jitter_but_restarts_on_travel`, `tests/test_cdnet.py`).
- Result: all quality numbers identical to R00 in all six scenarios; pilot identical (0.946 / 0.793); 72/72 tests pass.
- Status: confirmatory (no-regression claim)

### E01 — The two-mechanism absorption law vs the implemented estimator
- Question: does D* = min(D_lev, D_rank), computed from the clean background alone, predict the absorption time of `RobustSubspace` (as implemented) across f, size, contrast, operator and background activity?
- Hypothesis / prediction: `theory/T1_absorption.md` (Lemma A′ leverage law with RLS innovations; noise-floor crossing with the same innovations). Declared before the run: headline set contrast ≥ 10σ; relative error after release; median with bootstrap 95 % CI (2 000 resamples).
- Config: `experiments/e01_absorption_law.py` constants: f ∈ {0.90, 0.95, 0.97, 0.99}; side ∈ {2, 4, 8, 14, 22, 32} (area 4–1 024 cells); contrast ∈ {5, 10, 20}σ; operator ∈ {soft, impute + release T = 30}; activity (drift amplitude scale) ∈ {0.5, 1, 2}; seeds 101–110; 120×160 grid, σ = 0.012; common random numbers between clean and target passes. Clean passes saved (`clean/*.npz`).
- Command: `python experiments/e01_absorption_law.py --out experiments/results/e01 --workers 12`; `python experiments/e01_analyse.py`
- Code version: git `0a1e2c4`   Date: 2026-10-24   Hardware: i7-14700HX, 12 workers × 1 BLAS thread, 469 s
- Outputs: `experiments/results/e01/` (`raw.csv`, `analysis.txt`, `fig_absorption_law.{png,pdf}`, `clean/`)
- Result (2 880 headline runs, all absorbed within the horizon):
  * Proposition 1 as proposed predicts "never" for **1 200** of them.
  * Two-mechanism law: |error| median **2 frames**, 68 % within 3, 85 % within 10; relative error median **0.130 [0.114, 0.143]**; impute + release 0.083 [0.067, 0.100]; soft 0.150 [0.143, 0.167]; uniform across f (0.10–0.15) and activity (0.11–0.15).
  * Crossing time predicted − measured: median 0, IQR [−1, 0] (n = 1 357).
  * Leverage-dominated runs (no crossing by absorption, n = 1 354): predicted/measured median 1.087 [1.075, 1.102] (soft), 1.053 [1.000, 1.067] (release) — a small systematic over-prediction.
  * Mechanism split: 1 526 runs absorbed through a crossing, 1 354 through the leverage ramp.
  * Contrast 5σ (1 440 runs, near the 3.89 detection threshold): |error| median 2 frames, 61 % within 3.
- Conclusion: Proposition 1′ (two mechanisms) is confirmed on the implemented estimator, with accuracy between the "solid" and "strong" targets; the crossing part is essentially exact; the leverage part over-predicts by 5–9 % (open: assisted crossings by near-threshold background components, `T1` Open).
- Status: confirmatory

### E09a — Retention and ghost curves on CDnet IOM (runs W4, W4b)
- Question: how does recall depend on how long a pixel has been foreground, with and without feedback?
- Command: `python experiments/cdnet_retention.py --dataset <cdnet>/dataset --runs <runs> --tags w4_feedback_off w4_feedback_on w4b_feedback_on_anchor --out experiments/results/w4_retention`
- Result (pooled IOM pixels; recall by foreground age 0–1 / 1–3 / 3–10 / 10–30 / 30–100 s): off 0.558 / 0.214 / 0.042 / 0.022 / 0.049; on (speed clock) 0.632 / 0.391 / 0.251 / 0.097 / 0.082; on (anchor clock) 0.657 / 0.372 / 0.158 / 0.046 / 0.073. Ghost FPR by time since departure 3–10 / 10–30 s: off 0.0032 / 0.0028; on 0.0162 / 0.0169; anchor 0.0158 / 0.0212.
- Conclusion: feedback multiplies long-stop retention by 4–6, but absolute retention stays low and ghosts rise; without feedback recall already falls at 1–3 s, before the 3 s release — real outlier flicker lets pixels be learned early (a leak the synthetic law does not include yet). Oracle protection (E09b) will separate the background's share from the tracker's.
- Status: exploratory (30 fps assumed)

### P04 — Can the background model verify its protected regions?
- Command: `python experiments/probes/p04_self_verification.py <cdnet>/dataset`; `python experiments/probes/p04_analyse.py`
- Result: 7 086 protected-track samples on parking, tramstop, abandonedBox, sofa, office; ground-truth classifiable: 588 real objects, 444 model errors. Frame outline contrast (σ units): objects median 2.82 (IQR 0.82–7.55), errors 1.45 (0.52–3.30). As a verifier "object if outline > θ": θ = 2 → α (objects rejected) 0.43, β (errors confirmed) 0.38; θ = 4 → 0.59 / 0.22. Illumination flag: 26 % of errors, 2 % of objects.
- Conclusion: **negative** — the model's own outline statistics are a weak verifier; an external verifier (vision model) or a horizon chosen from stop-duration statistics is needed. Gives Proposition 6 realistic (α, β) for a "free" verifier.
- Status: exploratory

### E09b — Oracle protection: the background model's share vs the closed loop's share (DIAGNOSTIC)
- Question: with perfect protection masks, how good is the same background model and front-end on IOM? (Upper bound on what any tracker/protection policy could deliver; reads ground truth — never a method result.)
- Config: as W4b but protection boxes = bounding boxes of ground-truth motion components (≥ 20 px) of the current frame (`--oracle-protect`), `background.protect_still_s=1e9`.
- Command: `python experiments/cdnet_run.py --dataset <cdnet>/dataset --tag diag_oracle_protect --categories intermittentObjectMotion baseline --oracle-protect --set background.protect_still_s=1e9`; `python experiments/cdnet_retention.py ... --tags w4_feedback_off w4b_feedback_on_anchor diag_oracle_protect --out experiments/results/e09b_oracle`
- Code version: git `1061abf`   Date: 2026-10-24
- Result: IOM F **0.710** (Re 0.672, Pr 0.810, PWC 3.69) vs 0.352 (real tracker, anchor clock) and 0.294 (no feedback); baseline F 0.832 vs 0.669 / 0.582. Per video (oracle / real / off): abandonedBox 0.868 / 0.415 / 0.368, parking 0.698 / 0.566 / 0.200, sofa 0.679 / 0.478 / 0.415, streetLight 0.917 / 0.157 / 0.177, tramstop 0.480 / 0.237 / 0.346, winterDriveway 0.616 / 0.260 / 0.258, office 0.908 / 0.505 / 0.210. Retention (recall by foreground age 3–10 / 10–30 / 30–100 s): oracle 0.532 / 0.411 / 0.517; real 0.158 / 0.046 / 0.073; off 0.042 / 0.022 / 0.049. Ghost FPR 10–30 s: oracle 0.0099, real 0.0212, off 0.0028.
- Conclusion: the masked subspace update can retain stopped objects on real video (oracle IOM F between the official SuBSENSE 0.657 and WisenetMD 0.726); the gap 0.35 → 0.71 is the closed loop (which regions are protected, for how long). The research weight belongs on mask derivation (RQ4) and protection policy (RQ5). Caveat: the oracle protects from the first frame an object appears and never expires — an upper bound, not a policy.
- Status: exploratory (diagnostic upper bound)

### J1 — Closed-loop gap decomposition (DIAGNOSTIC; IOM is the test category)
- Question / plan: `paper/steps/J01_closed_loop_gap.md` (written before the results were examined).
- Commands: `cdnet_run.py ... --tag abl_noexpiry --set background.protect_still_s=1e9`, `--tag abl_nomotionreq --set background.protect_requires_motion=false`, `--tag abl_noexpiry_nomotionreq` (both); `python experiments/probes/p05_protection_coverage.py <cdnet>/dataset --config real|noexpiry|nomotionreq|both|oracle`; `python experiments/probes/p05_analyse.py`
- Code version: git `457452a`   Date: 2026-10-24
- Result: IOM F off 0.294, real 0.352, no expiry 0.305, no motion requirement 0.468, both 0.546, oracle 0.710; pooled coverage of stopped objects 0.23 / 0.24 / 0.66 / 0.90 / 1.00; protection-caused share of FP 0.75 / 0.82 / 0.96 / 0.99 / 0.65; oracle boxes 54 % static pixels.
- Conclusion: coverage loss is the motion requirement (dominant) and the expiry (joint); the residual gap is discrimination of objects from model errors, plus mask geometry. No parameter selected from these numbers (D17).
- Status: exploratory (diagnostic)

### P06 — Pre-check of Proposition 3 (masked coefficients)
- Command: `python experiments/probes/p06_masked_precheck.py` (60×80 smooth basis, r = 4, σ = 1, 4 000 trials per case)
- Result: E‖â − a‖² predicted vs Monte Carlo: 4.042 vs 4.099 ± 0.046 (ρ_max 0.04), 4.549 vs 4.592 ± 0.052 (0.33), 10.78 vs 10.77 ± 0.15 (0.83), 74.63 vs 74.64 ± 1.15 (0.98); with leakage 10 % / 30 % of the target height: 1 002.8 vs 1 004.3 ± 1.2, 8 381.4 vs 8 382.4 ± 3.5. Bound held in 24 000/24 000 trials; bound/measured median 1.03, 1.37, 2.76, 4.72 (ρ_max 0.04 → 0.98), 1.11 and 1.09 with leakage.
- Conclusion: Prop 3 (exact expectation, bound) confirmed in the idealised setting; leakage dominates masking cost by 2–3 orders of magnitude → masks should err large (input to C4).
- Status: exploratory (pre-check; E3 on the implemented estimator to follow)

### P07 — Pre-check of Prop 6′(2) (resettable clock) and Prop 7 (quantile horizon)
- Command: `python experiments/probes/p07_loop_precheck.py` (4 000 runs per case at 30 fps; 200 000 draws per stop law)
- Result: (a) mean protection with a resettable clock vs (e^{λT}−1)/λ: λ 0.05/s, T 15 s: 22.6 ± 0.2 vs 22.3; 0.1, 15: 35.1 ± 0.4 vs 34.8; 0.2, 15: 94.3 ± 1.3 vs 95.4; 0.1, 5: 6.5 vs 6.5; 0.1, 30: 190.6 ± 2.6 vs 190.9. (b) argmin_T J(T) vs quantile F_D^{-1}(1−q) for log-normal and bimodal (traffic light + parking) stop laws, q ∈ {0.05, 0.2, 0.5}: equal to the 0.5 s grid in all 6 cases (e.g. bimodal q = 0.2: 445.3 vs 445.5 s).
- Conclusion: Prop 6′(2) and Prop 7 confirmed in the idealised setting; resettable expiry clocks make error persistence exponential in the horizon, explaining the 65 s parking lock-in (P03) at plausible jitter rates.
- Status: exploratory (pre-check; E5 on the implemented loop to follow)

### W5 — Default front-end on the development split, feedback on vs off (full_v1 runs; held-out categories sealed, D21)
- Command: `python experiments/cdnet_run.py --dataset <cdnet>/dataset --tag full_v1_feedback_on|full_v1_feedback_off [--set background.protect_still_s=0.0]` (all 53 videos; only development + IOM categories read)
- Code version: git `0a1e2c4` (anchor clock)   Date: 2026-10-24
- Result (category mean F, on / off): development mean 0.526 / 0.480; baseline 0.669 / 0.582, dynamicBackground 0.361 / 0.375, cameraJitter 0.540 / 0.523, shadow 0.526 / 0.504, thermal 0.533 / 0.414; IOM 0.352 / 0.294.
- Conclusion: J2's reference; feedback helps on 4 of 5 development categories. The J2 grid point `mp20000_pfa0.0001_med0_stab0` must reproduce 0.526 (determinism check).
- Status: exploratory

### J2 — Front-end grid on the development split (selection; confirmatory for the freeze)
- Plan: `paper/steps/J02_frontend_tuning.md` (grid and rule declared before running).
- Command: `python experiments/j2_frontend_grid.py --dataset <cdnet>/dataset --tmp <scratch> --workers 12`
- Code version: git `76d578d` (majority filter)   Date: 2026-10-24   Hardware: i7-14700HX, 12 workers × 1 thread, under load
- Outputs: `experiments/results/j2/` (`raw.csv` 900 rows of confusion matrices, `summary.json` ranking), log `experiments/results/j2_log.txt`
- Result: selected `mp80000_pfa0.01_med5_stab0`, development F 0.6137 (reference 0.526); full ranking in `summary.json`. Determinism: 10/10 equal-grid videos reproduce W5 exactly.
- Conclusion: front-end frozen in `configs/paper.toml`; all later CDnet evaluations use it.
- Status: confirmatory (selection on the development split only)

### W6 — Protection policies on the frozen front-end (IOM diagnostic + baseline)
- Command: `python experiments/cdnet_run.py --dataset <cdnet>/dataset --categories intermittentObjectMotion baseline --config code/abksvd-rpca/configs/paper.toml --tag paper_off|paper_P0|paper_relaxed|paper_oracle [--set ...]` (off: `protect_still_s=0`; relaxed: `protect_still_s=1e9`, `protect_requires_motion=false`; oracle: `--oracle-protect`, `protect_still_s=1e9`)
- Code version: git `aab2d54`   Date: 2026-10-24
- Result (category F, off / P0 / relaxed / oracle): IOM 0.417 / 0.445 / 0.577 / 0.771; baseline 0.611 / 0.687 / 0.653 / 0.856. Per video (same order): abandonedBox 0.432/0.493/0.601/0.908, parking 0.478/0.496/0.589/0.828, sofa 0.491/0.553/0.750/0.694, streetLight 0.289/0.527/0.952/0.954, tramstop 0.389/0.264/0.191/0.610, winterDriveway 0.422/0.340/0.380/0.630; pedestrians 0.846/0.860/0.519/0.848, office 0.236/0.427/0.512/0.933.
- Conclusion: the frozen front-end lifts every policy (IOM P0 0.352 → 0.445; oracle 0.710 → 0.771, on a par with the official FTSG 0.789 / PAWCS 0.776); relaxing the rules gains on IOM but loses on baseline through new lock-in (pedestrians 0.860 → 0.519) — the discrimination problem persists and motivates the verifier (P2).
- Status: exploratory (IOM diagnostic, D17)

### B01 — Baselines GRASTA and NORST on IOM and the development split (held-out categories sealed)
- Plan: `paper/steps/J03_baselines.md` (sources, protocol, amendments).
- Command: `matlab -batch "addpath('pkg/experiments/baselines'); run_all('<method>', '<cdnet>/dataset', '<cdnet>/baselines', '<baselines>', {<categories>})"`; scored with `cdnet_run.py --score-only --tag <method>_native|<method>_common --out <cdnet>/baselines`
- Code version: harness git `76d578d`; LRSLibrary @07cb09d, NORST @8d4404e, ReProCS @c8b6218 (PROPACK); YALL1 compatibility patch.   Date: 2026-10-24
- Result (category F, native rule): GRASTA IOM 0.241, baseline 0.610, dynamicBackground 0.374, cameraJitter 0.489, shadow 0.530, thermal 0.306 (development mean 0.462); NORST IOM 0.458, baseline 0.759, dynamicBackground 0.122, cameraJitter 0.694, shadow 0.582, thermal 0.617 (development mean 0.555). Common rule: GRASTA IOM 0.375, NORST IOM 0.415. Published non-official IOM values for GRASTA (0.35 SPM18; 0.359 pROST paper) bracketed by our native/common values.
- Conclusion: NORST is the strongest online subspace baseline so far (IOM 0.458 vs our P0 0.445, at several times the cost); GRASTA's low IOM recall (0.158) is the soft-leak absorption C1 predicts. OR-PCA (tuning budget) and incPCP (re-implementation) pending.
- Status: exploratory until all baselines are in

### R02/R03 — The benchmark with the simulated model depended on machine load; made deterministic
- Question: does the scheduler fix (D22) change the synthetic benchmark with the simulated model?
- Finding (R02): under heavy load the benchmark differs from R00 (e.g. crossing MOTA 0.935 → 0.890) — but the **original R00 code** (git `b5f12e8` of the development history, exported with
`git archive`; not part of this repository) run under the same load gives the same deviation (identical on crossing, stop-and-go, clutter; load-varying on the others). Cause: learned model costs follow measured latency, so the schedule — and the tracks — depend on machine speed; R00 matched only because the machine was idle.
- Fix: `eval/bench.py` uses nominal costs (`ai.scheduler.learn_costs=false`) and pins the service level.
- Result (R03): two runs under load → identical quality columns. New reference (with simulated model; MOTA / IDF1): crossing 0.930 / 0.923, stop-and-go 0.893 / 0.864, clutter 0.806 / 0.882, low-light 0.732 / 0.798, jitter 0.668 / 0.707, lights 0.924 / 0.782. Math-only benchmark unchanged from R00. 78 tests pass. *(Correction 2026-10-24: a recount at the same code gives 77 passed, 0 failed, 0 skipped — "78" was a miscount.)*
- Conclusion: the handed-over "with simulated model" numbers are reproducible only on an idle machine; R03 replaces them as the reference. All experiments with a model use fixed costs (D22, J4 protocol).
- Status: confirmatory (determinism)

### E7p — Protection policies V0–V4 with a semantic verifier (J4; protocol and analysis committed before the runs)
- Plan: `paper/steps/J04_protection_policy.md` ("Execution protocol E7-policy"); analysis `experiments/j4_policy_analyse.py` committed at `f911fc9` before results existed.
- Command: `python experiments/j4_policy_runs.py --dataset <cdnet>/dataset --model <yolov10s.onnx> --out <cdnet>/runs --workers 12`; `python experiments/j4_policy_analyse.py`
- Code version: git `e234a2c` (bucket fix D22)   Date: 2026-10-24   155 runs, 1 520 s on 12 workers, 0 failures
- Result (development mean F / IOM F): V0 0.614 / 0.445; V4 (relaxed, no model) 0.604 / 0.577; V1 (verifier, P0 rules) 0.656 / 0.588; V2 (verifier, no motion rule) 0.651 / 0.614; V3 = V2 (see below). Admissibility (one-sided paired Wilcoxon vs V0 on 25 development videos): all admissible (V1 mean paired gain +0.043, p_worse 0.97; V2 +0.039, 0.99; V4 −0.010, 0.50). **Leave-one-video-out on IOM selects V2 for all six folds → reported IOM F 0.6136** (held-out per video: abandonedBox 0.479, parking 0.691, sofa 0.761, streetLight 0.956, tramstop 0.326, winterDriveway 0.468).
- V2 ≡ V3 explained: with the verifier no confirmed track stays unverified longer than ≈ 1 s while still (parking, 1 500 frames: 313 unverified track-frames, longest still time 1.0 s; overrides verified as applied) — the expiry never binds.
- Context (official CDnet IOM F, accessed 2026-10-23; `lit/` §4): GMM 0.521/0.533, pROST 0.413, SuBSENSE 0.657, WisenetMD 0.726, PAWCS 0.776; our baselines NORST 0.458, GRASTA 0.241 (B01). V2 uses a pretrained COCO detector (to be labelled as such, like the benchmark's † methods).
- Conclusion: a semantic verifier closes 52 % of the gap between the current loop (0.445) and the oracle (0.771) on held-out IOM videos and improves the development split; failures where the object class is outside COCO (abandonedBox's box) are the predicted α-type misses.
- Status: confirmatory (protocol fixed in advance; IOM reported leave-one-video-out)

### E09c — Retention and ghosts on the frozen front end (IOM; figure of both papers)
- Command: `python experiments/cdnet_retention.py --dataset <cdnet>/dataset --runs <cdnet>/runs --tags paper_off j4_V0 j4_V2 paper_oracle --out experiments/results/e09c_frozen`
- Code version: git `536e750`   Date: 2026-10-24
- Result (pooled over 6 IOM videos; recall by foreground age 3–10 / 10–30 / 30–100 s): off 0.095 / 0.040 / 0.078; V0 0.435 / 0.134 / 0.090; V2 0.706 / 0.660 / 0.416; oracle boxes 0.622 / 0.475 / 0.580. Ghost FPR (static pixels vacated 10–30 s earlier): off 0.0073, V0 0.0258, V2 0.0126, oracle 0.0147.
- Conclusion: the verified loop retains stopped objects (10–30 s recall ×16 over no feedback) at the price of more ghosts than no feedback (×1.7) but half those of V0. Oracle boxes are not an upper bound for V2 on 10–30 s retention (cause not measured) → captions say "diagnostic reference".
- Status: descriptive (IOM is the test category; nothing selected from it)

### J7 — Held-out evaluation of the frozen method (D24)
- Command: `python experiments/heldout_runs.py --dataset <cdnet>/dataset --model <onnx> --out <cdnet>/runs --workers 12`
- Code version: git `536e750`   Date: 2026-10-24   66 runs (22 videos × V2, V0, off), 1 132 s, 0 failures
- Result (mean F over the five 2014 categories): V2 0.552, V0 0.526, off 0.546. Per category V2 / V0 / off: badWeather 0.746 / 0.680 / 0.687, lowFramerate 0.613 / 0.611 / 0.606, nightVideos 0.381 / 0.368 / 0.394, PTZ 0.242 / 0.210 / 0.270, turbulence 0.777 / 0.759 / 0.770. GRASTA scored on all 53 videos; NORST stopped (D25).
- Conclusion: outside IOM the verified loop is on a par with no feedback (+0.006) and the unverified loop loses (−0.020); feedback hurts on PTZ (camera motion). Reported as is; nothing changed after seeing them.
- Status: confirmatory (evaluated once after freezing)

### P08 — Verifier latency on IOM (frozen V2)
- Command: `python experiments/probes/p08_verifier_latency.py <cdnet>/dataset <yolov10s.onnx>`
- Code version: git `536e750`   Date: 2026-10-24
- Result: longest stillness of a confirmed track not yet looked at by the verifier, per video: abandonedBox 1.97 s, parking 1.03, sofa 1.40, streetLight 2.37, tramstop 3.60, winterDriveway 1.40 (max 3.6 s ≪ T_p = 15 s).
- Conclusion: the expiry never binds under the verifier on any IOM video (extends the parking-only check of E7p) — explains V2 ≡ V3.
- Status: confirmatory (mechanism check)

### J6 (partial) — Per-frame cost on an idle desktop core
- Commands: `python experiments/timing_idle.py --dataset <cdnet>/dataset --model <onnx>`; then (after it finished, machine otherwise idle) `matlab -batch "addpath('pkg/experiments/baselines'); timing_idle('<cdnet>/dataset', '<cdnet>/timing_idle_baselines', '<baselines>')"`; `python experiments/timing_idle.py --merge --grasta <3 files> --norst <3 files>` → `experiments/results/timing_idle/summary.json`
- Code version: git `536e750` + uncommitted timing scripts (committed with this card)   Date: 2026-10-24
- Setup: IOM parking, sofa, streetLight; one computational thread per process; ours at full 320×240 (76 800 px ≤ max_pixels 80 000), `Pipeline.process` only, first 100 frames excluded (8 150 frames); MATLAB baselines on their ≤ 20 000-cell grid (160×120), temporal-ROI frames, I/O excluded.
- Result (ms/frame): V0 mean 8.3 (p95 10.0); V2 mean 27.4 (median 7.8, p95 231.9 — a synchronous ONNX look stalls its frame); GRASTA 3.0; NORST 79.
- Conclusion: the verified loop runs below the 33 ms frame period on average on one core, with ≈ 0.23 s stalls on verifier frames; NORST is ≈ 10× our V0 cost on a 4× smaller grid. No embedded board measured.
- Status: confirmatory (measurement)

### P09 — Where the frozen verified loop fails (IOM, diagnostic)
- Command: `python experiments/probes/p09_frozen_loop_failures.py <cdnet>/dataset <yolov10s.onnx>` (second run: rejected tracks counted in any state, `views(include_rejected=True)`; the first run missed REJECTED tracks)
- Code version: git `536e750` + probe   Date: 2026-10-24
- Determinism check: false positives per video identical to the J4 V2 run (abandonedBox 85 487, tramstop 447 861).
- Result (coverage of objects stopped ≥ 3 s / share in rejected tracks / share of FP inside protection boxes): abandonedBox 0.187 / 0.027 / 0.758; parking 1.000 / 0.000 / 0.996; sofa 0.910 / 0.117 / 0.876; streetLight 0.976 / 0.066 / 0.656; tramstop 0.564 / 0.113 / 0.878; winterDriveway 1.000 / 0.061 / 0.805. Tramstop FP V2 / no feedback = 447 861 / 43 856 ≈ 10.
- Conclusion: abandonedBox fails by missing protection (19 % coverage vs ≥ 56 % elsewhere), not by explicit rejection (3 %) — the earlier phrase "rejected and absorbed" was not supported and was replaced; tramstop fails by protected false positives (88 % inside protection boxes, ×10 FP). Whether the verifier confirmed the tramstop regions was not measured.
- Status: diagnostic

### B01b — NORST on the 22 held-out videos (D26; supersedes the "--" cells of D25)
- Commands: per video, `matlab -batch "maxNumCompThreads(1); addpath('pkg/experiments/baselines'); run_baseline('norst', '<cdnet>/dataset/<category>/<video>', '<cdnet>/baselines', '<baselines>')"` (≤ 10 processes in parallel; 6 first attempts ran out of memory in the batch-RPCA initialisation and were rerun with fewer parallel processes — same code, deterministic); scored with `python experiments/cdnet_run.py --dataset <cdnet>/dataset --score-only --tag norst_native --out <cdnet>/baselines` (all 53 videos)
- Code version: harness git `76d578d`, NORST @8d4404e   Date: 2026-10-24
- Determinism check: re-scoring reproduces the B01 values exactly (IOM 0.458; baseline 0.759, dynamicBackground 0.122, cameraJitter 0.694, shadow 0.582, thermal 0.617).
- Result (category F): badWeather 0.381, lowFramerate 0.506, nightVideos 0.284, PTZ 0.125, turbulence 0.125; held-out mean 0.284; all 11 categories 0.423 (GRASTA 0.419; ours V2 0.603).
- Conclusion: the baseline table is complete on all 53 videos for GRASTA, NORST and our three loop settings.
- Status: confirmatory (baseline evaluation; nothing selected from it)

### B02 — OR-PCA tuning and incPCP re-implementation (J03 amendments 3–4; development split only)
- Plan: `paper/steps/J03_baselines.md`, amendments 3 (committed `618e5e6`) and 4 (committed `a9cbbae`), each before the runs it governs; selection script committed `295e539` before tuning.
- incPCP re-implementation: `experiments/baselines/run_baseline.m` ('incpcp'), from the authors' preprint (SHA-256 c7841a64…a08ca3b1ad). Self-test `run_baseline('selftest_incpcp')`: incSVD / repSVD / dwnSVD exact on exact-rank matrices (max relative error 4.7e-15, orthonormality 2.0e-15).
- Validation (`python experiments/baselines/incpcp_validate.py <cdnet>/dataset <cdnet>/incpcp_validation`): grayscale *highway*, full resolution, frames 470–1700, native rule; paper F = 0.7455. Ours by λ: 0.01 0.460, 0.02 0.419, 0.04 0.541, 0.08 0.760, 0.16 0.763, 0.32 0.511, 0.64 0.004. → the re-implementation reaches the published level at λ = 0.08–0.16.
- Tuning (`matlab … run_all('<method>', …, {dev categories}, struct('lambda', λ))`; `cdnet_run.py --score-only`; `python experiments/baselines/select_lambda.py <cdnet>/tune`), development mean F (native rule):
  - OR-PCA: 0.01 0.206, 0.02 0.402, 0.04 0.546, **0.08 0.594**, 0.16 0.517 → λ₂ = 0.08.
  - incPCP: 0.01 0.260, 0.02 0.313, 0.04 0.413, 0.08 0.509, **0.16 0.521**, 0.32 0.326 → λ = 0.16.
  - The base grid (amendment 3) selected its edge for both; the doubling extension (amendment 4) made both selections interior.
- Date: 2026-10-24. Status: confirmatory selection (protocol fixed in advance); IOM and held-out categories unseen by both methods until the final run.

### B03 — OR-PCA (λ₂ = 0.08) and incPCP (λ = 0.16) on all 53 videos; idle timing (D28)
- Commands: per category `matlab -batch "addpath('pkg/experiments/baselines'); run_all('<method>', '<cdnet>/dataset', '<cdnet>/baselines', '<baselines>', {'<category>'}, struct('lambda', λ))"` (≤ 6 processes after out-of-memory failures at 10; resumed per video); `python experiments/cdnet_run.py --dataset <cdnet>/dataset --score-only --tag <method>_native --out <cdnet>/baselines`; timing `timing_idle('<cdnet>/dataset', '<cdnet>/timing_idle_baselines', '<baselines>', {'orpca','incpcp'}, {struct('lambda',0.08), struct('lambda',0.16)})` then `timing_idle.py --merge … --orpca … --incpcp …`
- Code version: git `0bf1812`   Date: 2026-10-24
- Determinism check: development means reproduce the tuning runs exactly (OR-PCA 0.594, incPCP 0.521).
- Result (category F, OR-PCA / incPCP): baseline 0.765 / 0.681, dynamicBackground 0.230 / 0.399, cameraJitter 0.732 / 0.515, shadow 0.683 / 0.617, thermal 0.560 / 0.391, **IOM 0.439 / 0.331**, badWeather 0.660 / 0.566, lowFramerate 0.499 / 0.432, nightVideos 0.445 / 0.377, PTZ 0.218 / 0.156, turbulence 0.265 / 0.646; held-out mean 0.417 / 0.435; all 11 categories 0.500 / 0.465. Cost (idle core, 160×120 grid): OR-PCA 2.6 ms, incPCP 0.3 ms per frame.
- Conclusion: on IOM the verified loop (0.614) is ahead of all four online baselines (NORST 0.458, OR-PCA 0.439, incPCP 0.331, GRASTA 0.241) and over all 11 categories (0.603 vs 0.500 best baseline). On single development categories NORST and OR-PCA are ahead of it (baseline, camera jitter; NORST thermal; OR-PCA shadow by 0.002) — stated in the extended paper.
- Status: confirmatory (λ fixed on the development split before these runs)

---

## Release 2.0.0 (J11: response to the external review)

Protocol: `paper/steps/J11_v2_review_response.md`, committed `7fa4c72` before any of the runs
below; amendments 1–5 (§6 of that file) are dated and say what they precede. Machine as above.
"Code version" below: the source tree and runner as committed in `6fe8e3d` (the files were not
modified between the start of the runs and that commit, except where stated).

### P11 — Pre-onset leverages for the a-priori predictors (J11 §3.1)
- Command: `python experiments/probes/p11_apriori_clean.py --workers 4`
- Code version: git `6fe8e3d`   Date: 2026-12-03
- Outputs: `experiments/results/p11/` (120 `pre_*.npz`, `reproduction.json`)
- Determinism check: the 120 re-run clean passes reproduce the archived post-onset scores and leverages bit for bit (120/120).
- Status: confirmatory (input of E1-S)

### E1-S — E1 re-scored: secular crossing, partial capture, bracket coverage, a-priori predictors (J11 §3.1)
- Plan: J11 §3.1 (rules declared before scoring; nothing fitted). Amendment 1 corrects the stated probability of the bracket (≥ 1 − 4/60 ≈ 0.933, not "joint 95 %"); x = ln 60 as declared.
- Command: `python experiments/e01s_rescore.py` (reads the archived E1 runs and P11)
- Code version: git `6fe8e3d` (the docstring was corrected after the run, amendment 1; a rerun after the correction gives byte-identical outputs)   Date: 2026-12-03
- Outputs: `experiments/results/e01s/` (`rescored.csv`, `analysis.json`, `analysis.txt`)
- Result (2 880 runs with contrast ≥ 10σ): Weyl-bound crossing (the 1.0.0 rule): median |error| 2 frames, 89 % within ×2, median relative error 0.130 [0.114, 0.143], p90 0.75 (soft 1.09, release 0.60); 11 % off by more than ×2. Secular crossing: crossing-time error median 0, IQR [0, +1] (Weyl [−1, 0]); absorption 89 % within ×2, p90 1.00. Partial capture (cos²θ): worse, 80 % within ×2, p90 2.34; release cluster (side 14, f = 0.90, contrast 10, 30 runs) 37 % → 17 % within ×2. Bracket at x = ln 60 contains the measured crossing (or correctly excludes one) in 75 % of runs. A priori: h̄ = r₀(1 − f) 86 % within ×2 (median rel. 0.267), pre-onset mean leverage 83 % (0.240). Spearman ρ of measured D with (γ − κ_det)/(κ h̄) on soft-cleaning ramp runs: 0.78 (n = 809).
- Conclusion: the secular rule fixes the bias of the crossing time but not the absorption time; the capture refinement failed and is reported as such; the bracket transfers to the truncated estimator only partly.
- Status: confirmatory

### E10 — Estimator family on synthetic scenes, authors' code (J11 §3.2)
- Command: `matlab -batch "maxNumCompThreads(1); addpath('experiments/baselines'); e10_family('<baselines>', 'experiments/results/e10/raw.csv')"` (log `experiments/results/e10_log.txt`)
- Code version: git `6fe8e3d`   Date: 2026-12-03
- Acceptance (declared): OR-PCA median ratios D(400)/D(200), D(800)/D(400) in [1.6, 2.4]; GRASTA in [0.8, 1.25].
- Result (5 seeds): GRASTA 1.10, 0.91 (median D 31 frames) — met. OR-PCA 1.26 (outside), 1.91 (inside); median D 41 → 118 frames from t₀ = 200 to 800; line D ≈ 14 + 0.126 t₀. A-priori absolute form over-predicts by ≈ 2.7×; pathwise gain under-predicts (median ratio 0.70).
- Conclusion: direction confirmed, proportionality not; the family statement is weakened in the papers to what holds (as declared).
- Status: confirmatory

### P10 — Verifier error rates and correlation of looks (frozen V2 rerun with logging; J11 §3.3)
- Command: `python experiments/j11_runs.py --dataset <cdnet>/dataset --model <yolov10s.onnx> --out <cdnet>/runs --workers 8 --variants V2log V5 DONLY TP1 TP2 TP5 TP10 TP15 TP30 TP60 TPinf OFFlog` (all J11 CDnet variants in one queue, 347 jobs, 7 340 s); `python experiments/j11_analyse.py --dataset <cdnet>/dataset --runs <cdnet>/runs`
- Code version: git `6fe8e3d`   Date: 2026-12-03
- Determinism check: V2log reproduces the J4 V2 confusion matrices on 31/31 videos and its IOM masks bit for bit (12 111 frames); TPinf reproduces J4 V4 (31/31); OFFlog reproduces the archived no-feedback IOM masks (12 111 frames).
- Result: development α (miss on stopped objects) 0.62 [0.58, 0.65] (717 looks), β (confirm on model errors) 0.05 [0.05, 0.06] (4 107); IOM α 0.80 [0.64, 0.90] (35), β 0.10 [0.07, 0.14] (319). Lag-1 agreement of successive looks: objects 0.79 (154 pairs) vs 0.53 under independence; errors 0.92 (268) vs 0.89. Tramstop: 84 % of V2's false-positive pixels inside verified-track boxes, 88 % inside any protection box. Verifier cost above V0: 19.1 ms/frame against a grant of 16.7 ms (×1.15).
- Status: confirmatory (measurement on the frozen method)

### V5 — Re-verifying policy, post-freeze variant (J11 §3.4)
- Code: option `track.revoke_after` (default 0 = never; V2 unchanged; tests added). V5 = V2 with `revoke_after = 2`. Run in the J11 queue above.
- Result: IOM 0.593 (V2 0.614; exact two-sided p = 0.312, 2 of 6 videos better), development 0.659 (V2 0.651; p = 0.0547). Tramstop false positives ×1.70 (763 560 vs 447 861), 90 % inside protection boxes. Event recall 0.68 [0.48, 0.90] (V2 − V5 +0.069 [−0.004, +0.152]).
- Conclusion: revocation does not cure lock-in when looks are correlated; V2 stays the frozen method.
- Status: confirmatory (post-freeze variant, reported next to V2, not replacing it)

### E12 — Detector-only protection (DONLY), post-freeze ablation (J11 §3.7)
- Definition: no tracker in the protection path; the same ONNX detector (score ≥ 0.3, class-agnostic) on the full frame every 9 frames; its boxes (20 % margin) protected until the next sweep. Run in the J11 queue above (9 796 sweeps).
- Reading declared before the run: if DONLY ≥ V2 − 0.02 on IOM, the loop's contribution is reframed as avoiding lock-in, not retention.
- Result: IOM 0.646 (V2 0.614; p = 0.438, 3 of 6), development 0.706 (V2 0.651; p = 0.00342, 20 of 25). Tramstop: 62 164 false-positive pixels, 53 % in protection boxes (V2 447 861, 88 %). Event recall 0.73 [0.51, 0.89]; V2 − DONLY +0.019 [+0.005, +0.035].
- Conclusion: the reading rule is met and the data go further: the detector carries the gain; the tracker adds a little event-level retention and much lock-in. The explanation through Proposition 3 (re-decision at every sweep; ⌈T_rel/9⌉ = 10 empty sweeps before a stopped object is learned) was derived after seeing the result and is labelled so in the paper.
- Status: confirmatory (post-freeze ablation; does not replace V2)

### E13 — Protection horizon without a verifier (J11 §3.8)
- Runs: TP1 … TP60, TPinf (V4 structure) in the J11 queue above.
- Result: IOM F from 0.466 (T_p = 1 s) to 0.577 (no horizon; best 0.577); development best at T_p = 2 s (0.620), 0.604 without a horizon. IOM stop events: median 3.4 s, 75th percentile 4.6 s, 90th 14.4 s (censored at the end of the video).
- Status: diagnostic

### E11 — The law on real video (no-feedback IOM runs with logging; J11 §3.5, amendment 2)
- Runs: OFFlog in the J11 queue above; analysis in `j11_analyse.py` (`experiments/results/j11/e11/`, `e11_curves.csv`).
- Result: mean leverage per video 0.107–0.117 (mean counted rank 5.7); predicted median absorption age 3.3 s. 6 315 pixel-runs with γ_p > κ_det (6 770 excluded, amendment 2). Ages 3–5 s: measured recall 0.16, predicted survival 0.17; 1–3 s: 0.64 vs 1.00; 77 % of runs lost for ≥ 5 consecutive frames before release (upper bound on flicker); recall 0.04–0.12 beyond 5 s, predicted 0.
- Conclusion: the law predicts when the front end gives up on a stopped pixel, not its earlier losses.
- Status: confirmatory (prediction declared before the analysis)

### S1 — Exact paired tests and event-level retention (J11 §3.6)
- Command: `python experiments/j11_events.py --dataset <cdnet>/dataset --runs <cdnet>/runs --tags paper_off j4_V0 j4_V2 j11_DONLY j11_V5` (`experiments/results/j11_events/`; `j11_events_prelim/` is the first pass on the archived masks only, before the J11 variants existed — same events, kept for the record)
- Result: exact Wilcoxon, IOM: V2 vs V0 p = 0.0625 two-sided (0.0312 one-sided, 5 of 6), V2 vs no feedback p = 0.156; development: V2 vs V0 p = 0.0296, V2 vs no feedback p < 0.001. 56 stop events (30 in sofa); mean event recall Off 0.33 [0.16, 0.61], V0 0.54 [0.40, 0.78], V2 0.75 [0.53, 0.91] (cluster bootstrap, 5 000 draws); V2 − Off +0.423 [+0.064, +0.569], V2 − V0 +0.212 [−0.163, +0.337].
- Conclusion: six videos cannot establish the IOM gain at the 5 % level (smallest attainable two-sided p 0.031); stated in both the abstract and the results.
- Status: confirmatory (re-analysis of existing masks)

### E14a — Baselines with our post-processing (J11 §3.9 a)
- Command: `python experiments/e14_equalise.py --masks <cdnet>/baselines/<method>_native --cells 20000 --dataset <cdnet>/dataset --out experiments/results/e14/post20k_<method>` for grasta, norst, orpca, incpcp
- Code version: git `6fe8e3d`   Date: 2026-12-03
- Determinism check: the grid round trip is exact on every frame; raw re-scoring equals the archived `cm.csv`.
- Result (development / IOM, with the 5×5 majority filter): GRASTA 0.434 / 0.199, NORST 0.639 / 0.491, OR-PCA 0.665 / 0.463, incPCP 0.529 / 0.279 (authors' rules: 0.462 / 0.241, 0.555 / 0.458, 0.594 / 0.439, 0.521 / 0.331).
- Conclusion: with our post-processing on its own 20 000-cell grid, OR-PCA is ahead of the frozen loop on the development split (0.665 vs 0.651; at 80 000 cells it is behind, E14b); our advantage on IOM remains and is the detector's.
- Status: confirmatory

### E14b — Baselines at our grid budget (≤ 80 000 cells) with the filter (J11 §3.9 b, amendments 3–5)
- Plan: J11 §3.9 (b); amendments 3 (development + IOM only), 4 (path slip) and 5 (GRASTA scope; IOM-only final runs), each before any E14(b) score.
- Commands: `bash experiments/baselines/e14_queue.sh 3 <method>:<λ>:dev ...` for OR-PCA and incPCP at λ ∈ {0.01, …, 0.32} (queues 1–3, logs `experiments/results/e14_log_*`, `e14_queue*.txt`); `bash experiments/baselines/e14_queue.sh 1 grasta:-:val`; `python experiments/e14_select.py --tune <cdnet>/tune80k --dataset <cdnet>/dataset --fix-paths`; `bash experiments/baselines/e14_queue.sh 2 orpca:0.08:iom incpcp:0.08:iom`; `python experiments/e14_equalise.py --masks <dev root> [<IOM root>] --cells 80000 --dataset <cdnet>/dataset --out experiments/results/e14/post80k_<method> --categories <development + IOM>`
- Code version: harness git `7243f6d` (MATLAB code unchanged since `6fe8e3d`), scorer git `577dbad`   Date: 2026-12-03
- Checks: grid round trip exact on every frame of the 31 videos; the development scores of the selected λ reproduce the selection run (incPCP 0.5648 both ways); the stopped `grasta:-:all` job wrote no file (amendment 5).
- Selection (development F with the 5×5 filter, 80 000 cells; J3 rule): OR-PCA 0.01 0.250, 0.02 0.443, 0.04 0.596, **0.08 0.637**, 0.16 0.538 → λ₂ = 0.08; incPCP 0.01 0.305, 0.02 0.343, 0.04 0.446, **0.08 0.565**, 0.16 0.552 (0.32 0.299, run but not reached by the rule) → λ = 0.08. Both interior.
- Result (development / IOM, 80 000 cells + filter): GRASTA 0.478 / 0.234, OR-PCA 0.637 / 0.501, incPCP 0.565 / 0.420 (V2 0.651 / 0.614; DONLY 0.706 / 0.646). Against the filtered 20 000-cell masks the larger grid raises every IOM F-measure (GRASTA 0.199, OR-PCA 0.463, incPCP 0.279) and lowers OR-PCA's development F (0.665 → 0.637).
- Conclusion: at equal grid budget and post-processing, no baseline reaches the frozen loop on IOM or on the development split; with the filter on its own 20 000-cell grid OR-PCA is ahead of it on the development split (E14a). NORST was not run at 80 000 cells.
- Status: confirmatory (λ selected on the development split before the IOM runs)

### BM — Stopped-object benchmark folder
- `benchmark/`: the stop-event definition and scorer (`stop_events.py`, wrapping `experiments/j11_events.py`) and the synthetic stopped-target generator (`synthetic_stop.py`, wrapping `experiments/absorption_lib.py`), with README and CITATION, and the event list `iom_stop_events.csv` (`python benchmark/stop_events.py list --dataset <cdnet>/dataset --out benchmark/iom_stop_events.csv`: 56 events, 30 in sofa, as in S1). Smoke tests: `stop_events.py score --tags j4_V2 --draws 200` gives mean event recall 0.751 (S1: 0.75); one synthetic scene generated. No new numbers.
- Status: tooling

## Release 2.0.0, completion (J12: NORST at our grid budget and clean stopped-object tests)

### E15 — LASIESTA: clean stopped-object test (J12 §3)
- Plan: J12 §3 — data, protocol, methods, endpoints and predictions (a)–(d) committed in `352f0e0` before any method ran on LASIESTA.
- Data: 20 static-camera LASIESTA sequences (archives over HTTPS with `curl --ssl-no-revoke`: the "TLS failure" of D32 was Windows' certificate-revocation check being offline); converted by `python experiments/j12_prepare.py lasiesta --raw <lasiesta>/raw --out <lasiesta>/dataset --first 51` (`experiments/results/j12/lasiesta_summary.json`; white labels match the XML periods frame for frame).
- Commands: `python experiments/j12_clean_runs.py --dataset <lasiesta>/dataset --model <data>/models/yolov10s/model.onnx --out <lasiesta>/runs --results experiments/results/j12/lasiesta --workers 6 --variants OFFlog V0 V2log DONLY V5` (100 jobs, 366 s); `bash experiments/baselines/j12_clean_queue.sh <N> <lasiesta>/dataset <lasiesta>/baselines grasta:-:20000 norst:-:20000 orpca:0.08:20000 incpcp:0.16:20000 grasta:-:80000 norst:-:80000 orpca:0.08:80000 incpcp:0.08:80000` (8 jobs × 20 sequences, 0 errors); `python experiments/j12_clean_analyse.py --root <lasiesta> --results experiments/results/j12/lasiesta`; post hoc `python experiments/j12_fp_location.py --root <lasiesta> --out experiments/results/j12/lasiesta/fp_location.json`.
- Code version: runner `352f0e0`, analysis `cb1bc4f`   Date: 2026-12-03
- Checks: grid round trip exact on every frame (0 bad frames); every method complete on all 20 sequences.
- Result (mean F; static-object recall pooled over the three stops; event recall over 82 events): no feedback 0.504 / 0.01 / 0.21; V0 0.475 / 0.04 / 0.30; V2 0.502 / 0.19 / 0.51; DONLY 0.603 / 0.83 / 0.75; V5 = V2. Baselines, authors' rule / equalised: GRASTA 0.605 / 0.579 (static 0.03 / 0.02), NORST 0.397 / 0.526 (0.68 / 0.67), OR-PCA 0.711 / 0.746 (0.08 / 0.07), incPCP 0.688 / 0.734 (0.10 / 0.30). Exact two-sided Wilcoxon, n = 20: DONLY vs V2 18/20, p = 0.00032; DONLY vs off 15/20, p = 0.0012; V2 vs off p = 0.898; V0 vs off 6/20, p = 0.0056; DONLY vs OR-PCA (eq.) 5/20, p = 0.0153; vs incPCP (eq.) p = 0.017; vs NORST (eq.) p = 0.23. Law (8 330 pixel-runs): 3–5 s measured 0.05, predicted 0.10 (supported by the declared rule); 1–3 s measured 0.38, predicted 1.00.
- Predictions: (a) holds; (b) holds for DONLY only (V0, V2 at the level of no feedback; the declared reason, a detector miss, is not what happened); (c) fails (no feedback loses the person before release); (d) holds.
- Diagnostics (post hoc, labelled so): V2's verified boxes cover 13 % (I_CA_02) and 6 % (I_MB_01) of the foreground stopped ≥ 3 s, DONLY's 100 %; tracks fragment. False-positive rate: off 2.0 %, V2 2.8 %, DONLY 1.9 %, OR-PCA (eq.) 0.37 %, incPCP (eq.) 0.92 %; 53 % of off's false positives lie > 24 px from any object.
- Conclusion: on data never used in the design, detector-only protection retains stopped objects and raises F; the verified loop's CDnet gain does not transfer; the law's release prediction holds again. Two baselines that retain far fewer stopped pixels (OR-PCA 0.07, incPCP 0.30) lead in overall F because the CDnet-selected front end raises many more false alarms here; nothing was retuned.
- Status: confirmatory (preregistered)

### E14c — NORST at our grid budget through the operator form of its CGLS step (J12 §2)
- Plan: J12 §2 (`dba5d97`): the projection of NORST's CGLS step applied as a function handle instead of a formed matrix (`run_baseline.m`, option `cgls_operator`), with an equivalence criterion (≤ 0.1 % of ROI pixels, IOM F within 0.005) declared before any run.
- Check: `bash experiments/baselines/j12_norst_queue.sh <N> 20000 <cdnet>/norst_op20k <the six IOM videos>`; `python experiments/j12_norst_equiv.py --dataset <cdnet>/dataset --dense <cdnet>/baselines/norst_native --operator <cdnet>/norst_op20k/norst_native --out experiments/results/j12/norst_equiv.json`: no pixel differs on any of 12 111 frames; IOM F 0.4581 both ways. Pass.
- Commands: `bash experiments/baselines/j12_norst_queue.sh 3 80000 <cdnet>/baselines80k <the 25 development and 6 IOM videos>` (logs `experiments/results/j12_norst_80000_*.txt`); `python experiments/e14_equalise.py --masks <cdnet>/baselines80k/norst_native --cells 80000 --dataset <cdnet>/dataset --out experiments/results/e14/post80k_norst --categories baseline dynamicBackground cameraJitter shadow thermal intermittentObjectMotion`.
- Code version: harness `3dfb68c` (MATLAB code unchanged since `dba5d97`)   Date: 2026-12-03
- Checks: grid round trip exact on every frame of the 31 videos. A queue controller stopped earlier had survived and re-ran some videos in parallel with the queue; the method is deterministic, so the masks are the same, and scoring waited until every MATLAB process had ended.
- Result (development / IOM, 80 000 cells + 5×5 filter): 0.627 / 0.494 (20 000 cells + filter 0.639 / 0.491; authors' rule 0.555 / 0.458). V2: 0.651 / 0.614; DONLY 0.706 / 0.646.
- Conclusion: as for OR-PCA, the larger grid lowers NORST's development F-measure and raises its IOM F-measure slightly; at equal grid budget and post-processing no baseline reaches the frozen loop on IOM or on the development split. E14's table is complete.
- Status: confirmatory (settings fixed before the run)

### E16 — SBM-RGBD: a second clean stopped-object test (J12 §4)
- Plan: J12 §4 — data, protocol, methods, endpoints and predictions (a)–(d) committed in `d3d4608` before any method ran on SBM-RGBD; amendment 1 (secondary categories, `10d0194`, `ec3c9ea`) before any secondary run, with our variants' IntermittentMotion scores already seen; amendment 2 (NORST and incPCP not on Bootstrapping, `0e8c698`) before any secondary baseline result.
- Data: RGB channel only, 33 videos of 640 × 480; `python experiments/j12_prepare.py sbmrgbd --raw <sbmrgbd>/raw --out <sbmrgbd>/dataset` (frames without ground truth are filled with 170, ignored by the official rule); summaries `experiments/results/j12/sbmrgbd_summary.json`, `sbmrgbd2_summary.json`. The secondary categories were converted and run in separate folders and merged before scoring.
- Commands: `python experiments/j12_clean_runs.py --dataset <sbmrgbd>/dataset --model <data>/models/yolov10s/model.onnx --out <sbmrgbd>/runs --results experiments/results/j12/sbmrgbd --workers 6 --variants OFFlog V0 V2log DONLY V5` (secondary: the same on `dataset2`, results in `sbmrgbd2/`, 135 jobs); `bash experiments/baselines/j12_clean_queue.sh 4 <dataset> <baselines> norst:-:80000:Bootstrapping norst:-:20000:Bootstrapping incpcp:0.16:20000:Bootstrapping incpcp:0.08:80000:Bootstrapping grasta:-:20000 orpca:0.08:20000 grasta:-:80000 orpca:0.08:80000`; `python experiments/j12_clean_analyse.py --root <sbmrgbd> --results experiments/results/j12/sbmrgbd --no-events --skip norst:Bootstrapping incpcp:Bootstrapping`; primary endpoints alone: the same with `--results experiments/results/j12/sbmrgbd_im --categories IntermittentMotion`; post hoc `python experiments/j12_exposure.py --root <sbmrgbd> --out experiments/results/j12/sbmrgbd/exposure_shelves.json`.
- Code version: protocol `0e8c698`, analysis `8918c4e`   Date: 2026-12-03
- Checks: every method complete on every video it is run on (33; NORST and incPCP 28); grid round trip exact on every frame; the IntermittentMotion scores are the same from the merged root as before the merge. A first baseline launch stalled on Bootstrapping (NORST's initialisation received no frames) and was stopped, its partial output deleted unscored.
- Result, IntermittentMotion (six videos, mean F): no feedback 0.310, V0 0.301, V2 0.410, DONLY 0.316, V5 = V2; authors' rule / equalised: GRASTA 0.360 / 0.362, NORST 0.512 / 0.532, OR-PCA 0.407 / 0.440, incPCP 0.474 / 0.536. Exact two-sided Wilcoxon, n = 6: DONLY vs V2 p = 0.438, V2 vs off p = 0.156, DONLY vs off p = 1; no comparison with a baseline is significant (smallest p = 0.094, DONLY vs incPCP).
- Predictions: (a) DONLY not below V2: fails. (b) no protected variant above no feedback by more than 0.05 where an object is moved: fails (DONLY +0.090 on movedBackground2). (c) DONLY above no feedback on abandoned2: fails (0.156 vs 0.237). (d) no direction was predicted.
- Result, secondary (mean F over the five categories every method runs on, 22 videos): no feedback 0.469, V0 0.490, V2 0.540, DONLY 0.567; NORST 0.648 / 0.673, incPCP 0.510 / 0.624, OR-PCA 0.543 / 0.552, GRASTA 0.402 / 0.398. Ours over all six secondary categories: 0.477, 0.496, 0.542, 0.572.
- Diagnostic (post hoc, one video, patch chosen by eye): on Shelves the grey level of an unoccluded background patch moves between 71 and 119 as the camera's exposure follows the person; DONLY has 3 236 700 false-positive pixels there against 186 887 without feedback. Without Shelves the IntermittentMotion means are 0.282 (off), 0.375 (V2), 0.352 (DONLY): the exposure explains DONLY's loss against no feedback, not all of its loss against V2.
- Conclusion: the detector-only gain of CDnet and LASIESTA does not recur on this stopped-object category; re-protecting a box at every sweep also stops adaptation beneath it. Baselines lead on this dataset.
- Status: confirmatory (preregistered; the diagnostic is post hoc)

## J13 (2.2.0): the gain between frames, early losses and a semantic baseline

### E17 — Score dynamics (J13 §3)
- Plan: J13 §3, committed in `1903b6c` before any run.
- Command: `python experiments/e17_score_dynamics.py --workers 12` (1 280 runs; scored: 953 without a measured rank crossing, 846 of them with r₀ ≥ 2)
- Code version: `7e194b4`   Date: 2026-12-05
- Result (runs with r₀ ≥ 2; slow scores / correlation time 100 / 10 / 0 frames): full recursion within a factor of two on 93 / 84 / 78 / 90 % (median predicted/measured 1.10, 1.03, 1.00, 1.03); scalar gain r₀(1 − f) 1.17, 0.92, 0.44, 0.33; gain 1 − f 2.61, 2.29, 1.28, 0.96.
- Predictions: (a) at least 80 % for every correlation time: fails at 10 frames (78 %), holds elsewhere. (b) for independent scores the leverage gains predict too early and 1 − f does not: holds. (c) for slow scores 1 − f is too late: holds.
- Conclusion: an update reaches a later frame with z_tᵀR_s⁻¹z_s, not with the leverage. 2.1.0's a-priori gain r(1 − f) is right for slow scores only.
- Status: confirmatory

### E18 — Real video: recall until release (J13 §3)
- Plan: J13 §3, committed in `1903b6c` before any run.
- Command: `python experiments/e18_real_response.py --run --analyse --data <data>`
- Code version: `7e194b4`   Date: 2026-12-05
- Determinism check: all masks of the 26 runs equal the archived ones (`results/e18/reproduction.json`).
- Result: of the pixel-runs of at least 3 s, 1 422 of 6 315 (23 %) on IOM and 20 of 8 330 (0.2 %) on LASIESTA are not missed for five consecutive frames before age 90. Measured recall of the intact runs at 3–5 s 0.43 (IOM) and 0.23 (LASIESTA), predicted 0.20 and 0.84.
- Predictions: the declared reading (difference below 0.1) fails on both datasets. The agreement at 3–5 s that 2.1.0 reports over all pixel-runs came from pixels lost earlier.
- Status: confirmatory

### E20 — OR-PCA with the full recursion (J13 §3)
- Plan: J13 §3, committed in `1903b6c` before any run.
- Script: `experiments/baselines/e20_orpca_gain.m` (the authors' OR-PCA; same seeds as E10)
- Code version: `ad81bf5`   Date: 2026-12-05
- Determinism check: the absorption times of E10 are reproduced.
- Result: median predicted/measured 0.48 with the full recursion, 0.70 with the scalar form.
- Predictions: closer to 1 than the scalar form: fails. We do not know why.
- Status: confirmatory

### E21 — What loses a stopped pixel before its release (J13 §4)
- Plan: J13 (declared in `7e194b4`, after E17 and E18 were scored and before this run). The split by cause of release was added after scoring.
- Command: `python experiments/e21_early_losses.py --data <data>`
- Code version: `ad81bf5`   Date: 2026-12-05
- Result (IOM / LASIESTA, per cent of the early losses): already being learned 70 / 87 (of these, released by the front end's error screen 90 / 99), threshold raised by the noise map 16 / 6, majority filter 10 / 5, fitted by the model 4 / 1.
- Predictions: the noise map is the largest cause: fails.
- Status: diagnostic with a declared prediction

### E22 — The clock from the actual start of learning (J13 §4)
- Plan: J13 (declared in `4ec38f9`, after E21 and before this run).
- Command: in `experiments/e21_early_losses.py`
- Code version: `ad81bf5`   Date: 2026-12-05
- Result (IOM / LASIESTA): 26 606 / 132 773 pixels; missed after a median of 3 / 5 frames of learning; response of the fit 2 / 3 frames, median ratio 1.00 / 1.00, rank correlation 0.47 / 0.45, within a factor of two 69 / 65 %; scalar gain 9 / 12 frames, ratio 1.9 / 2.0, correlation 0.22 / 0.20, 41 / 43 %.
- Predictions: the declared reading holds, but a constant guess of three frames also reaches 75 / 64 %, and the response uses scores that the object influences. The papers describe the result and do not call it a prediction.
- Status: diagnostic with a declared reading

### E19 — SemanticBGS on the masks without feedback (J13 §3)
- Plan: J13 §3, committed in `1903b6c`; amendment on the network's input size in `ad81bf5`, before any run.
- Network: ResNet-50 dilated + PPM trained on ADE20K (THIRD_PARTY.md), every frame, short side 450 pixels.
- Commands: `python experiments/e19_semantic_bgs.py off --data <data>`, then `select`, then `test`; `python experiments/j12_clean_analyse.py --root <lasiesta> --results experiments/results/e19/lasiesta --extra SEM SEMdef`; the same for SBM-RGBD with `--no-events --categories IntermittentMotion` (results in `e19/sbm_im`)
- Code version: this release   Date: 2026-12-05
- Determinism check: the development masks without feedback reproduce the archived confusion matrices; every older score of E15 and E16 is reproduced by the new analysis.
- Selection: τ_BG = 0.00366, τ_FG = 0.7 of 30 pairs (development F 0.798; the authors' pair 0.785).
- Result (selected pair / authors' pair): IOM F 0.644 / 0.585; LASIESTA F 0.846 / 0.843, stopped-object recall 0.85 / 0.84, event recall 0.83 / 0.74; SBM-RGBD IntermittentMotion F 0.613 / 0.546, recall 0.57 / 0.49. DONLY is below it on 19 of 20 LASIESTA sequences (p < 0.001) and on 6 of 6 SBM-RGBD videos (p = 0.031).
- The abandoned bag of LASIESTA's I_MB_01: recall 0.04 (as without feedback) against 0.99 for DONLY. The network does not mark the bag, and the model beneath has absorbed it.
- Predictions: none declared.
- Conclusion: correcting the decisions with a segmentation network is better in F than protecting the learning with a detector, mostly through precision; it does not prevent absorption. The two have not been combined.
- Status: confirmatory baseline

### E23 — Per-frame cost of the detector-only variant and of the semantic network (J6 protocol)
- Command: `python experiments/timing_idle.py --donly --dataset <cdnet>/dataset --model <data>/models/yolov10s/model.onnx --semantic <data>/models/csail_ppm` → `experiments/results/timing_idle/python_donly.json`, keys added to `summary.json`
- Code version: this commit   Date: 2026-12-05
- Setup: as J6 (IOM parking, sofa, streetLight at 320×240, one thread, `Pipeline.process` only, first 100 frames excluded, 8150 frames). DONLY as in J11/J12: full-frame YOLOv10s sweeps (ONNX Runtime 1.20.1, one thread) every ninth frame, no tracker. Semantic network of E19 on the same core in float32 at 448×600 (E19's input size), including resizing and the class sum, 36 frames after two warm-up frames per video (torch 2.15.0+cu132).
- Check: V0 re-run now takes 7.7 ms (J6: 8.3 ms), so the machine is at least as fast as for J6; the J6 values are kept.
- Result (ms/frame): DONLY mean 32.0 (median 7.7, p95 227.3: a sweep stalls its frame); semantic network 3.07 s per frame (p95 3.17 s).
- Conclusion: the detector-only variant costs about as much as the verified tracker (27.4 ms) and stays below the 33 ms frame period on average; the semantic baseline's network alone costs about a hundred times more per frame on the same core, because it runs on every frame. E19 ran it on a GPU.
- Status: measurement
