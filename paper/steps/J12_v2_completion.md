# J12 — Completing 2.0.0: clean stopped-object test, NORST at equal budget

*Written 2026-12-03, before any run of this step. The author's instruction of 2026-12-03 (second
pass): 2.0.0 must not ship with the gaps listed in J11 §4 where they can be closed; LASIESTA must
be reached or replaced; NORST at the equal grid budget is approved if it improves the paper and no
faster route exists (up to 24 h of compute); the extended paper is kept ready. Standing
approval for downloads needed by the research. Nothing in this step changes the frozen method
(V2) or any setting chosen in J2–J4 or J11.*

## 1. What J11 §4 left open, and what this step does with it

| J11 §4 item | Diagnosis (2026-12-03, second pass) | This step |
|---|---|---|
| Clean stopped-object test | The "TLS failure" was Windows' certificate-revocation check (`CRYPT_E_REVOCATION_OFFLINE`, schannel), not the server: with the revocation check skipped (`curl --ssl-no-revoke`; the certificate chain is still validated) the LASIESTA page and archives download. Licence CC BY-SA 4.0. Its ground truth labels "moving objects remaining static" (white) and gives their static intervals in an XML file. | E15, §3 |
| NORST at 80 000 cells | The cost was not the grid: NORST_real forms the dense d × \|T\| matrix (I − PPᵀ)(:, T) every frame for its CGLS step, O(d \|T\|) memory and time per product (≈ 13 GB at d = 80 000, \|T\| = 20 000). CGLS needs only products with it and its transpose, O(d r) as an operator, and the authors' `cgls` accepts a function handle with identical iterates in exact arithmetic. | E14c, §2 |
| incPCP gain ≈ r/n_w heuristic | Unchanged; stated as a heuristic. | — |
| Random-matrix analysis beyond rank one; heavy tails | Open questions; unchanged. | — |
| Asynchronous verifier; embedded timing | Unchanged (a new method, not a completion). | — |

## 2. E14c — NORST at the 80 000-cell budget with the filter

**Code.** `run_baseline.m`, option `params.cgls_operator = true`: the CGLS step on the columns T
of I − PPᵀ is given to the authors' `cgls` as a function handle (`phiT_apply`). Default `false`:
the archived 20 000-cell runs stay reproducible with the dense call.

**Equivalence check (before any 80 000-cell run is scored).** Operator form at 20 000 cells on the
six IOM videos, compared with the archived dense-form masks (`<cdnet>/baselines/norst_native`),
frame by frame over the temporal ROI. Pass: pixel disagreement ≤ 0.1 % of all ROI pixels and the
IOM F-measure (native rule) within 0.005 of the archived 0.458. Floating-point summation order
differs, so bit identity is not expected; if the check fails, the discrepancy is reported and the
80 000-cell numbers are labelled as from the operator form.

**Runs.** Operator form, `max_cells = 80000`, `native_only`, authors' parameters (rank 40,
ev_thresh 2e-3, K 3, α 60; no parameter is selected), one MATLAB process per video, single thread,
on the 31 videos of the development split and IOM (the E14(b) scope). Output
`<cdnet>/baselines80k/norst_native`.

**Scoring.** `e14_equalise.py --cells 80000` (5×5 majority filter on the grid), the same scorer and
rule as the other three baselines in E14(b). Reported next to them in the equalised table and in
the text; the claim "no baseline reaches V2 on IOM in any setting" is re-examined with NORST in it
and changed if NORST reaches V2.

## 3. E15 — LASIESTA: a clean stopped-object test

*Completed 2026-12-03 after unpacking and inspecting the archives (frame format, label colours,
XML periods, first labelled frame of each sequence; `experiments/results/j12/lasiesta_summary.json`)
and before any method was run on any LASIESTA frame.*

**Result of §2's check (recorded here because it gates E14c).** Operator against dense form at
20 000 cells, six IOM videos, 12 111 frames: no pixel differs on any frame; IOM F 0.4581 both ways
(`experiments/results/j12/norst_equiv.json`). Pass.

**Data.** The 20 static-camera sequences of LASIESTA (I_SI, I_CA, I_OC, I_IL, I_MB, I_BS, O_CL,
O_RA, O_SN, O_SU; two each; 352 × 288; 225–1 400 frames; archives and SHA-256 sums under
`<data>/lasiesta/rar`). The moving-camera (I_MC, O_MC) and simulated-motion (I_SM, O_SM) sequences
are outside the scope of every method compared (static camera) and are not used. Labels:
red/green/yellow/white → 255, grey (uncertain) → 170, black → 0 (`experiments/j12_prepare.py`;
no other colour occurs). Three sequences contain moving objects that remain static, with periods
from the XML that match the white labels frame for frame: I_CA_01 (a person, frames 200–267),
I_CA_02 (a person, 235–423; its XML names it "I_CA_01", a slip of the dataset), I_MB_01 (an
abandoned bag, 221–450, to the end of the sequence).

**Protocol.** CDnet rules (`abksvd.eval.cdnet`; 255 positive, ≤ 50 negative, 170 ignored) on frames
51 … N of every sequence; frames 1–50 are every method's unscored warm-up (the same for all
sequences, fixed before any run; labelled foreground first appears at frames 63–404, except the
two bootstrap sequences, which have it from frame 1 by design). Every time constant at the
assumed 30 frames/s, as on CDnet. Nothing is selected or tuned on LASIESTA; it is run once.

**Methods (settings fixed before this step).**
- Ours (`experiments/j12_clean_runs.py` → `j11_runs.work`): `OFFlog` (no feedback, leverage and
  pixel-run contrast logged as in E11), `V0`, `V2log` (the frozen V2, with every verifier look
  logged; its masks are V2's), `DONLY`, `V5`. Same configs, detector and thresholds as on CDnet.
- Baselines, authors' rule (≤ 20 000 cells, native masks): GRASTA, NORST (operator form), OR-PCA
  (λ₂ = 0.08), incPCP (λ = 0.16), as in B01–B03.
- Baselines, equalised (≤ 80 000 cells, 5×5 majority filter on the grid): GRASTA, NORST (operator
  form), OR-PCA (λ₂ = 0.08), incPCP (λ = 0.08), as in E14(b)/E14c.

**Endpoints.**
1. *Primary: stopped-object retention.* For each of the three static periods, the recall of
   white-label pixels over the period and over its last third; pooled over the three periods
   (pixel-frames). Every method above.
2. *The law on clean video* (E11 protocol, `OFFlog`): pixel-runs of ground-truth foreground lasting
   at least 3 s with contrast γ_p > κ_det; predicted survival Δ_p = T_rel + ln(γ_p/κ_det)/(−ln(1 − h̄)),
   h̄ the sequence's mean leverage; measured vs predicted recall by age (0–1, 1–3, 3–5, > 5 s). Reading
   rule: the release prediction is supported if measured and predicted recall at 3–5 s differ by
   less than 0.1 (E11: 0.16 vs 0.17); the early losses are reported as measured.
3. *Overall.* F-measure per sequence; mean over the 20 sequences. Exact two-sided paired Wilcoxon
   signed-rank tests over the 20 sequences: V2 vs off, V2 vs V0, DONLY vs V2, V5 vs V2, V2 vs each
   baseline in both settings.
4. *Stop events* (the J11 §3.6 definition: 8-connected components of foreground aged ≥ 3 s, linked
   by overlap): event recall per method, events listed.

**Predictions declared before the runs** (from the law and the CDnet results).
- (a) Without feedback a stopped pixel is learned about T_rel = 90 frames (3 s at the assumed rate)
  after it became foreground: on I_CA_02 and I_MB_01 (189 and 230 static frames) `OFFlog`'s
  last-third static recall is below 0.5.
- (b) The protected variants (V0, V2, DONLY, V5) retain more than `OFFlog` on those two periods;
  where the detector misses the object (the bag of I_MB_01 is a COCO class, but small and on the
  floor), V2 and DONLY fall back to `OFFlog`'s level and V0 does not need the detector.
- (c) On I_CA_01 (68 static frames, shorter than T_rel) the variants differ by less than 0.1 in
  static recall over the period.
- (d) Overall F: no direction is predicted for V2 vs off (on CDnet's held-out categories they are on
  a par); DONLY ≥ V2 is expected from E12.
Every number is reported whatever the outcome.

## 4. E16 — SBM-RGBD: a second clean set

*Completed 2026-12-03 after the server came back (14:40), the IntermittentMotion archive was
unpacked and its ground truth inspected (label values, temporal ROIs, labelled frames, a montage
of frames), and before any method was run on any SBM-RGBD frame.*

**Data.** SBM-RGBD (Camplani et al., ICIAP Workshops 2017), RGB channel only (every method
compared is RGB; the depth channel is not used). Primary: the IntermittentMotion category, the
dataset's stopped and moved objects — six videos, 640 × 480, 250–554 frames, ground truth on a
subset of frames (9–134 per video) with CDnet values (0 background, 85 outside the ROI, 170
unknown, 255 foreground; no other value occurs):

| video | temporal ROI | labelled frames | what happens (from the frames and labels) |
|---|---|---|---|
| abandoned1 | 135–250 | 47 | an object is put on a high shelf and stays; a backpack present from the start is labelled unknown |
| abandoned2 | 57–250 | 72 | a person sets a backpack down on the floor; it stays to the end |
| movedBackground1 | 73–250 | 78 | a box on the floor is moved; the backpack of abandoned1 is labelled unknown |
| movedBackground2 | 155–250 | 37 | a person picks up the backpack and leaves; the vacated floor is background |
| Shelves | 180–554 | 134 | a person puts an object on a shelf and leaves; the object stays |
| Sleeping_ds | 100–300 | 9 | a person comes in, sits, and leaves |

Archive SHA-256: IntermittentMotion.zip a469c4ee…1699b3, MatlabScripts.zip 2a27ea90…f66d
(full sums in `<data>/sbmrgbd/zip/SHA256SUMS.txt`). Secondary: the other six categories
(Bootstrapping, ColorCamouflage, DepthCamouflage, IlluminationChanges, OutOfRange, Shadows), if
their archives have downloaded completely before the runs start; F only, no prediction.

**Protocol.** The official rules as in the dataset's MATLAB script (`processVideoFolder.m`):
frames in the temporal ROI that have a ground-truth file; 255 positive, ≤ 50 negative, other
values ignored. `experiments/j12_prepare.py sbmrgbd` fills every unlabelled frame with 170, so
`abksvd.eval.cdnet` applies exactly that rule. Frames before the temporal ROI are every method's
unscored warm-up. Time constants in frames as on CDnet. Nothing is selected or tuned; each
method runs once.

**Methods.** Exactly those of E15 (§3), with the same settings: ours `OFFlog`, `V0`, `V2log`,
`DONLY`, `V5`; baselines GRASTA, NORST (operator form), OR-PCA, incPCP, by the authors' rule
(≤ 20 000 cells) and equalised (≤ 80 000 cells, 5 × 5 majority filter, CDnet's λ).

**Endpoints.** (1) F-measure per video (pooled confusion over its labelled frames) and the mean over
the six IntermittentMotion videos; recall and precision reported alongside. (2) Exact two-sided
paired Wilcoxon tests over the six videos (smallest attainable p = 0.031): DONLY vs V2, V2 vs off,
DONLY vs off, and DONLY vs each baseline in both settings. No event or age analysis: the
labels are too sparse in time. (3) Secondary: mean F per category and over the categories run.

**Predictions declared before the runs.**
- (a) DONLY's mean F over the six videos is not below V2's (E12, E15).
- (b) On movedBackground1 and movedBackground2, where adapting is right (Proposition "what
  residuals cannot tell"), no protected variant exceeds `OFFlog` by more than 0.05 in F.
- (c) On abandoned2 (a backpack, a COCO class, left in view for the last ~110 frames), DONLY's F
  exceeds `OFFlog`'s.
- (d) No direction is predicted for V2 against no feedback, nor for any method against the baselines.
Every number is reported whatever the outcome.

**Amendment 1 (2026-12-03, before any run on a secondary category).** Our five variants had
already run on IntermittentMotion, and their scores had been looked at, when this was written; it
changes nothing about IntermittentMotion and adds no prediction. (i) "Before the runs start" in
*Data* refers to the secondary runs: all six secondary categories are run, once all their archives
are complete. (ii) The dataset's two update archives are applied over the original files:
`Updatefall01cam1.zip` → Shadows/fall01cam1 (ROI, depth, ground truth), `UpdatedLs_ds.zip` →
IlluminationChanges/Ls_ds (ROI, two ground-truth frames). (iii) ColorCamouflage's archive holds
its four videos at the top level; they are placed under `ColorCamouflage/`. (iv) Non-image files
(`Thumbs.db`, `.DS_Store`, `__MACOSX/`) are dropped. (v) Bootstrapping's temporal ROIs start at
frame 1 (foreground from the first frame by design); they are scored from frame 1, as the official
script does.
*Addendum to (iii), written after OutOfRange was unpacked and before any secondary run:* the
OutOfRange archive likewise holds its five videos at the top level; they are placed under
`OutOfRange/`. Secondary set: 27 videos (Bootstrapping 5, ColorCamouflage 4, DepthCamouflage 4,
IlluminationChanges 4, OutOfRange 5, Shadows 5); archive SHA-256 sums in
`<data>/sbmrgbd/zip/SHA256SUMS.txt`. They are converted into a separate root
(`<data>/sbmrgbd/dataset2`) so that the IntermittentMotion runs are not repeated, and merged into
the main root for the analysis.

**Amendment 2 (2026-12-03, before any baseline result on a secondary category exists; our
variants had finished on the 27 secondary videos, unscored).** Bootstrapping's temporal ROIs
start at frame 1 (amendment 1 (v)), so no frame precedes them. Two baselines' initialisations
need such frames: NORST's (ncrpca on up to 400 pre-ROI frames) and incPCP's (`run_baseline.m`
stops when the ROI starts at frame 1). The first launch did not account for this: NORST
received an empty initialisation batch and wrote one frame every 2–3 minutes on
BootStrapping_ds (six frames in about 15 minutes); the launch was stopped and its partial output
deleted unscored. NORST and incPCP are not run on Bootstrapping, in either setting.
Initialising them on frames inside the ROI would let them see frames before those frames are
scored, which no other method does. GRASTA (its training on up to 100 pre-ROI frames is then
empty, and it starts online from its initial subspace) and OR-PCA (it uses no pre-ROI frame) run
on Bootstrapping unchanged. For endpoint (3): per-category F is reported for every method that
runs on the category; our variants are compared with the baselines over the 22 videos of the
other five categories, where every method runs; our variants are also reported over all 27.
`j12_clean_queue.sh` takes an optional fourth job field, the categories left out; the queue
runs four processes at a time.

## 5. (kept in a local note)

Concerns a manuscript that is not public yet.

## 6. Results (2026-12-03, written after scoring)

Numbers: `experiments/REGISTRY.md` (E14c, E15, E16) and `paper/generated/numbers.tex`.

| Part | Declared | Outcome |
|---|---|---|
| E14c, NORST operator form | ≤ 0.1 % of ROI pixels differ; IOM F within 0.005 | pass: no pixel differs on 12 111 frames, F 0.4581 both ways |
| E14c, NORST at 80 000 cells | re-examine "no baseline reaches V2 on IOM" | stands: 0.494 against 0.614 (development 0.627 against 0.651) |
| E15 (a) no feedback loses long stops | last-third recall < 0.5 | holds |
| E15 (b) protected variants retain them | all four above no feedback | holds for DONLY only |
| E15 (c) short stop: variants alike | within 0.1 | fails: no feedback loses the person before release |
| E15 (d) DONLY ≥ V2 in F | direction | holds (0.603 against 0.502) |
| E15, the law at 3–5 s | measured and predicted within 0.1 | holds (0.05 and 0.10) |
| E16 (a) DONLY not below V2 | direction | fails (0.316 against 0.410) |
| E16 (b) moved objects | no variant above no feedback by > 0.05 | fails (DONLY +0.090 on movedBackground2) |
| E16 (c) abandoned2 | DONLY above no feedback | fails (0.156 against 0.237) |

Post hoc, labelled so wherever they appear: the location of the false alarms on LASIESTA
(`j12_fp_location.py`), the coverage of V2's boxes there, and the exposure diagnostic on
SBM-RGBD Shelves (`j12_exposure.py`). Nothing was retuned after any score.
