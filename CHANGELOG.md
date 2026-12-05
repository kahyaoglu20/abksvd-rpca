# Changelog

## 2.2.2 — 2026-12-05

- The per-frame cost of the detector-only variant and of the segmentation network of SemanticBGS is measured on one core (E23):
  32.0 ms against 3.1 s. The extended paper reports both, in its cost paragraph and in the section on the semantic baseline,
  where it had only said that the network needs a GPU. No other result, number or claim changes.

## 2.2.1 — 2026-12-05

- The letter and the extended paper carry the same AI-use statement: the period (last quarter of 2026), the sections, what the
  assistant helped with, and that the author reviewed and edited the content and is responsible for it (decision D56).
- The letter names the detector (YOLOv10s, trained on COCO) and the segmentation network of SemanticBGS (trained on ADE20K).
  No result, number or claim changes.

## 2.2.0 — 2026-12-05

Corrections to the theory and the evaluation after an external review. Every point of the review was
checked against the proofs, the code and the raw results; the repaired statement and the runs E17–E20
were committed before any run, E21 and E22 before theirs (`paper/steps/J13_gain_and_semantics.md`,
decisions D54–D55).

Corrected:

- **The gain of the law.** An update moves the fit of a later frame by z_tᵀR_s⁻¹z_s, not by the leverage. The mean gain lies
  between 1 − f (fast scores) and r(1 − f) (slow scores); earlier versions always used r(1 − f). Absorption still does not depend on the size
  of the target. New proposition, and a synthetic test with scores of different speed (E17).
- **Real video.** The agreement of the law with the recall at 3–5 s, reported since 1.0.0, came from pixels lost much earlier (E18). A stopped
  pixel is gone a few frames after its learning starts (E22), and the learning usually starts because the front end's error screen takes the
  object for a model error (E21).
- Lemmas 1 and 2 are stated for the counted components, the assumptions of Theorem 1(b) are spelled out, and GROUSE is no longer said to cap its
  innovations.
- LASIESTA, prediction (b): it holds as worded; earlier versions reported it as failed for two variants.

Added:

- SemanticBGS on the masks without feedback (E19). It has the highest F-measure on the development videos, LASIESTA and SBM-RGBD, and loses the
  stopped object that its network does not recognise.
- The accuracy of the law on the 1 440 low-contrast runs, and the recall on SBM-RGBD in the main table.

Removed: the figures of recall by age, which carried the misleading agreement.


## 2.1.0 — 2026-12-03

No result or number changes.

- The letter now fills its four pages: a figure of the two absorption mechanisms, and a section on
  what the law implies for protecting stopped targets, with a proposition, the lock-in rule, a figure
  and the table of the clean tests (decision D53).
- The frames of the key formulas use the papers' own colours; they had fallen back to the defaults of
  the box package. The tables mark the best value of each column.
- Journal and proceedings names are abbreviated.
- The README opens with the two papers.

## 2.0.2 — 2026-12-03

- The AI-use statements say who the author is and how the assistant was used (decision D52). No
  result, number or claim changes.

## 2.0.1 — 2026-12-03

- The letter and the extended paper disclose the use of generative AI, in the form IEEE and Elsevier
  ask for (decision D52). No result, number or claim changes.

## 2.0.0 — 2026-12-03

Response to an external review of 1.0.0. Every statement of the review was checked against the
manuscripts, the code and the raw results before anything changed; the triage, the plan and the
definitions of every new experiment were committed before any new run
(`paper/steps/J11_v2_review_response.md` and `J12_v2_completion.md`; decisions D30–D51). Major version: the title, the
numbering of the results, the letter's content and the reported comparisons change.

### Theory
- Lemma 2 (leverage recursion) now states its two assumptions: the projection approximation (A1)
  and scores blind to the target (A2).
- New Lemma 3 (noise edge of an exponentially weighted Gaussian window) and Theorem 1(b): a
  proven high-probability bracket for the top uncounted eigenvalue through a secular equation;
  the 1.0.0 energy rule is its Weyl bound. The calibrated approximation of 1.0.0 is gone.
- Theorem 1(a) with a generic gain, the κ ≤ κ_det condition and the two-phase formula.
- Corollary 1: the estimator family (recursive least squares, OR-PCA, GROUSE/GRASTA; incremental
  PCP heuristic; NORST outside), weakened to what the synthetic test with the authors' code
  supports (direction of the onset-time effect, not its size).
- Proposition 1 (masked fit) with a coherence rule; Proposition 2 (what residuals cannot tell:
  retention–adaptation equivalence, corrected stopping reduction); Proposition 3 (persistence:
  resettable clocks credited to Adams 1936 and Tanner 1951; verify-once lock-in; re-verification
  with k-miss revocation; correlated looks); the quantile horizon as a remark (critical fractile,
  Arrow–Harris–Marschak 1951).

### Experiments (all new results have registry cards)
- E1-S: E1 re-scored with the secular crossing rule, a partial-capture refinement (failed),
  bracket coverage and a-priori predictors (with P11, pre-onset leverages, reproduced bit for bit).
- E10: OR-PCA and GRASTA (authors' code) on synthetic stops at three onset times.
- E11: the law on real video (no-feedback IOM runs with logged leverages).
- P10: verifier error rates and correlation of successive looks, from a logged rerun of the frozen
  V2 (bit-identical masks).
- V5 (re-verifying policy), DONLY (detector boxes only, no tracker), E13 (protection horizon
  without a verifier): post-freeze variants reported next to V2.
- S1: exact Wilcoxon tests over videos; stop events with cluster-bootstrap intervals.
- E14: baselines with our 5×5 majority filter, and at our 80 000-cell budget with λ re-selected.

### Findings that changed the papers
- Detector-only protection matches the frozen loop on IOM and beats it on the development split,
  with much less lock-in: the detector, not the tracker loop, carries the gain. Title changed
  accordingly; the explanation through Proposition 3 is labelled post hoc.
- Re-verification does not cure lock-in because the verifier's errors are correlated across looks.
- With our post-processing on its own 20 000-cell grid, OR-PCA is ahead of the frozen loop on the
  development split (0.665 vs 0.651); at our 80 000-cell budget it is behind (0.637). On IOM no
  baseline reaches the loop in any setting (best 0.501).
- The IOM gain of V2 over V0 has exact two-sided p = 0.0625 (six videos); stated in the abstract.

### Manuscripts
- Extended paper rewritten as an analysis paper; IOM called a validation category throughout.
- Letter rewritten as law-only (law, family, synthetic and real-video tests).
- New references, each verified at its primary source.

### Code and repository
- `track.revoke_after` (default 0: V2 unchanged), with tests; 79 tests pass.
- MATLAB harness: `max_cells` and `native_only` options; `e14_queue.sh`, `e14_select.py`,
  `e14_equalise.py` (several mask roots).
- `benchmark/` (v1.0.0): synthetic stop episodes, the CDnet IOM stop-event list, event-level recall.
- `CHANGELOG.md`; `CITATION.cff` 2.0.0; `MANIFEST.sha256` regenerated; `.gitattributes` keeps every
  file byte-identical on checkout (on Windows, `autocrlf` made the 1.0.0 manifest check fail).

### Completion before release (J12; decisions D43–D49)
The first 2.0.0 commit left three gaps (J11 §4); they were closed before the release, each step
planned and committed before its runs (`paper/steps/J12_v2_completion.md`).
- **E14c — NORST at our grid budget.** An operator form of NORST's CGLS step (the projection is
  applied, never formed; option `cgls_operator`) gives bit-identical masks at 20 000 cells
  (12 111 frames) and makes 80 000 cells affordable: development / IOM F 0.627 / 0.494 with the
  5×5 filter. No baseline reaches the verified loop on IOM or on the
  development split at equal grid budget and post-processing.
- **E15 — LASIESTA, a preregistered clean stopped-object test** (20 sequences never used in the
  design; the "TLS failure" of D32 was Windows' revocation check). Detector-only protection raises
  static-object recall from 0.01 to 0.83 and F from 0.504 to 0.603 (p = 0.0012); the verified loop
  stays at no feedback (0.502, p = 0.898); the law's release prediction holds again (3–5 s: 0.05
  measured, 0.10 predicted). OR-PCA and incPCP lead in F (0.746, 0.734) while retaining 0.07 and
  0.30 of the stopped pixels: the CDnet-selected front end raises many more false alarms there
  (post-hoc diagnostic); nothing was retuned. Two of four predictions held.
- **E16 — SBM-RGBD, a second clean set** (server down for an hour, retried): the dataset's
  stopped-object category (six videos) and, secondary, its other six categories (27 videos).
  The detector-only gain does not recur on the stopped-object category (no feedback 0.310, V2
  0.410, detector-only 0.316; no registered test is significant) and all three declared
  predictions fail. Found afterwards: in one video (*Shelves*) the box protected at every sweep
  keeps the background under it from following the camera's exposure. Over the five secondary
  categories every method runs on, detector-only protection is ahead of V2 and of no feedback
  (0.567, 0.540, 0.469); NORST (0.673) and incPCP (0.624) lead. NORST and incPCP cannot be
  initialised on Bootstrapping and are not run there.
- New figures of the law on synthetic and real video, of the estimator family and of LASIESTA.
- **Extended paper**: new section on LASIESTA and SBM-RGBD; NORST at 80 000 cells; abstract,
  discussion and conclusion revised. **Letter**: the real-video test of the law replicated on
  LASIESTA (`fig_e11_both`).
- Code: `experiments/j12_*` (converter, runners, analysis, diagnostics), NORST operator form in
  `run_baseline.m`; `j11_runs` and `j11_analyse` take PNG input and other log roots (CDnet results
  unchanged); COCO cited as the ECCV paper.

## 1.0.0 — 2026-10-24

First release: absorption law (leverage ramp and rank crossing), closed-loop analysis of tracker
feedback, the abksvd system, CDnet 2014 evaluation with a frozen method, four online baselines,
letter and extended manuscripts.
