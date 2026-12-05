# Status

*Release 2.2.2, 2026-12-05. Every result below has a card in `experiments/REGISTRY.md` and,
where it appears in a paper, a generated macro in `paper/generated/numbers.tex`. What changed
since 1.0.0: `CHANGELOG.md`.*

## Established

- **The leverage law, proven parts.** Lemma 1 (per-pixel regression) is exact. Under A1
  (projection approximation) and A2 (scores blind to the target), Lemma 2 (leverage recursion), the mean gain
  of an update on later frames (between 1 − f and r(1 − f), E17)
  and Theorem 1(a) (ramp, generic gain, soft/two-phase/release forms) follow. Lemma 3 (noise
  edge of the weighted window) and Theorem 1(b) (secular bracket of the top uncounted
  eigenvalue, probability ≥ 1 − 4e^{−x}) are proven for the idealised exactly weighted window.
- **The law on the implemented estimator** (E1, E1-S, P11, P02). 2,880 synthetic runs with
  contrast ≥ 10σ: median error 2 frames, 89 % within a factor of two, 90th-percentile relative
  error 0.75; the secular rule removes the early bias of the crossing time but does not improve
  the absorption time; the bracket covers 75 % of runs; a-priori predictors from the background
  before onset reach 86 % and 83 % within ×2. Exact and truncated SVD absorb alike.
- **Across estimators** (E10, authors' code). GRASTA's absorption time does not depend on the
  onset time; OR-PCA's grows with it (41 → 118 frames from t₀ = 200 to 800), but not in
  proportion, as declared acceptance required: the family claim is the direction only.
- **Real video** (E18, E21, E22; they replace the reading of E11). A stopped pixel is missed a median of 3 (IOM) and
  5 (LASIESTA) frames after its learning starts. Learning starts early: 70 % and 87 % of the pixels lost before the
  release delay were already being learned, almost always because the front end's error screen had released them. The
  agreement at 3–5 s in E11 came from pixels lost earlier.
- **Design rules** (Propositions 1–3; P06, P07). Masked-fit expectation and coherence rule;
  retention–adaptation equivalence; persistence under resettable clocks; verify-once lock-in.
- **Verifier as measured** (P10). Miss rate on stopped objects 0.62 (development) and 0.80 (IOM);
  confirmation rate on model errors 0.05 and 0.10; successive looks strongly correlated (0.79
  agreement vs 0.53 under independence). 84 % of tramstop's false positives lie in verified-track
  boxes.
- **CDnet 2014, frozen method** (J2, E7p, S1). IOM is a validation category. V2 reaches IOM F
  0.614 (V0 0.445, no feedback 0.417; exact two-sided p = 0.0625 and 0.156, six videos) and
  development F 0.651 (V0 0.614, p = 0.0296). Event recall 0.75 [0.53, 0.91] vs 0.33 without
  feedback (56 events, 30 in sofa).
- **Detector-only protection** (E12, post-freeze). IOM 0.646, development 0.706 (p = 0.0034 vs V2),
  tramstop false positives 62,164 vs 447,861: the detector carries the gain; V2 keeps +0.019
  event recall.
- **Re-verification** (V5, post-freeze). Does not cure lock-in (tramstop false positives ×1.70).
- **Horizon without a verifier** (E13, diagnostic). No horizon reaches V2 or DONLY on IOM.
- **Baselines** (B01–B03, E14). Authors' rules: IOM F NORST 0.458, OR-PCA 0.439, incPCP 0.331,
  GRASTA 0.241. With our majority filter, OR-PCA reaches development F 0.665 (> V2 0.651) on its 20 000-cell
  grid; at our 80 000-cell budget with re-selected λ: GRASTA 0.478 / 0.234, OR-PCA 0.637 / 0.501,
  incPCP 0.565 / 0.420, NORST 0.627 / 0.494 (development / IOM; NORST through an operator form of its
  CGLS step whose masks equal the dense form's on every frame). No baseline reaches V2 on IOM in any
  setting.
- **Clean test 1, LASIESTA** (E15, preregistered). Detector-only protection raises recall on stopped
  objects from 0.01 to 0.83 and F from 0.504 to 0.603 (p = 0.0012, 20 sequences); the verified loop
  stays at no feedback (0.502). OR-PCA and incPCP lead in F
  (0.746, 0.734) while retaining 0.07 and 0.30 of the stopped pixels.
- **Clean test 2, SBM-RGBD** (E16, preregistered). In the stopped-object category (six videos) the
  detector-only gain does not recur: no feedback 0.310, V2 0.410, detector-only 0.316, no significant
  difference, all three predictions fail. Over the five other categories every method runs on:
  0.469, 0.540, 0.567; NORST (0.673) and incPCP (0.624) lead.
- **SemanticBGS** (E19) on our masks without feedback: F 0.644 (IOM), 0.798 (development), 0.846 (LASIESTA), 0.613 (SBM-RGBD);
  above the detector-only variant on 19 of 20 LASIESTA sequences and all six SBM-RGBD videos. It loses the abandoned bag
  (recall 0.04 against 0.99), because it corrects decisions and does not stop the learning.
- **Held-out categories** (J7, once). Mean F 0.552 (V0 0.526, no feedback 0.546).
- **Cost** (J6). One idle desktop core: 8.3 ms per frame without the verifier, 27.4 ms with it
  (95th percentile 231.9 ms, synchronous verifier); the verifier uses 1.15× its budget.
- **Manuscripts.** Extended paper (manuscript of record) and law-only letter; zero LaTeX errors,
  warnings and bad boxes.

## Limitations

- The two clean tests disagree on the detector-only gain, and both are small: three stops on
  LASIESTA, six short videos on SBM-RGBD (two-sided p cannot fall below 0.031). IOM chose among
  policies and is a validation category.
- Protecting a box also stops the background beneath it from adapting (shown on one video, post hoc);
  no rule of ours ends protection when the scene around the box changes.
- On both clean sets SemanticBGS and some subspace baselines lead in overall F: the front end selected on CDnet does not
  transfer, and it was not retuned.
- Theorem 1(b) is about the exactly weighted window; its transfer to the truncated estimator is
  empirical (75 % coverage). The release cluster of E1 is unexplained; the capture refinement
  failed.
- The family statement is directional; incremental PCP's gain is a heuristic; NORST is outside.
- The detector-only explanation was derived after the result.
- The verifier is a pretrained COCO detector on RGB frames: objects outside its vocabulary and
  thermal frames defeat it. Timings are from a desktop core.
- Incremental PCP is a re-implementation.

## Next

1. Protection that ends when the scene around the box changes (exposure), a front end that adapts
   to the scene, and protection of the learning combined with semantic correction of the decisions; both need a new development set, since the clean sets are now used.
2. A bound on the coupling of counted and uncounted blocks, to make Theorem 1(b) a statement
   about the estimator.
3. Asynchronous detector; timing on an embedded board if the venue requires it.
4. Submission: one manuscript at a time (D39); check each venue's abstract and length limits.
