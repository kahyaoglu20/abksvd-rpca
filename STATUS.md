# Status

*Release 1.0.0, 2026-10-24. Every result below has a card in `experiments/REGISTRY.md` and,
where it appears in a paper, a generated macro in `paper/generated/numbers.tex`.*

## Established

- **Absorption law** (Lemmas 1–2, Proposition 1; E1, P02). On 2,880 synthetic runs with contrast
  of at least 10σ, the law predicts the absorption time of the implemented estimator from the
  clean background alone with a median error of 2 frames and a median relative error of 0.130
  (95 % CI [0.114, 0.143]); the accumulated-leak rule declares 1,200 absorbed runs never
  absorbed. An exact sliding-window SVD absorbs like the truncated one (mean difference 0.2
  frames over 108 pairs).
- **Masks and the closed loop** (Propositions 2–6; P06, P07). The exact error expectation of
  masked coefficients and its bound hold in all 24,000 Monte Carlo trials; persistence under
  resettable clocks and the quantile horizon match simulation.
- **Lock-in on real video** (P03, diagnostic). A clock driven by the tracker's speed estimate kept
  a track on ground-truth background protected for at least 66 s against a 15 s horizon on
  *parking*; the displacement (anchor) clock removes the reset (D10, R01).
- **Evaluator** (V01). Confusion matrices identical to the official CDnet MATLAB code on 10 of 10
  videos.
- **Frozen method** (J2, E7p, D24). Front end selected on the development split (mean F 0.526 to
  0.614); the verified loop V2 reaches IOM F 0.614 by leave-one-video-out (V0 0.445, no feedback
  0.417, oracle masks 0.771) and development F 0.651 (V0 0.614; two-sided paired Wilcoxon
  p = 0.030).
- **Held-out categories** (J7, evaluated once). Mean F 0.552 (V0 0.526, no feedback 0.546); all 11
  categories 0.603 (V0 0.558, no feedback 0.542).
- **Baselines** (B01–B03). IOM F: NORST 0.458, OR-PCA 0.439 (λ₂ = 0.08, tuned on development),
  incremental PCP 0.331 (re-implemented, validated on *highway*: 0.763 vs published 0.7455;
  λ = 0.16), GRASTA 0.241. All 11 categories: 0.423, 0.500, 0.465, 0.419.
- **Retention and ghosts** (E09c). Recall on pixels foreground for 10–30 s: 0.04 without feedback,
  0.66 with the verified loop; false-positive rate on pixels vacated 10–30 s earlier: 0.007 to
  0.013.
- **Verifier and failures** (P08, P09). No confirmed track stood still for more than 3.6 s before
  its first look, so the expiry never bound. *abandonedBox* fails by missing protection
  (coverage 19 %), *tramstop* by protected false positives (88 % inside protection boxes).
- **Cost** (J6, partial). One idle desktop core: 8.3 ms per frame without the verifier, 27.4 ms
  with it (95th percentile 231.9 ms, synchronous verifier); baselines 0.3–79 ms at 160×120.
- **Manuscripts.** Letter (4 pages) and extended version (31 pages); zero LaTeX errors, warnings
  and bad boxes.

## Limitations

- Proposition 1(b) is a calibrated approximation; the leverage ramp over-predicts slightly
  (median ratio of predicted to measured time 1.087 with soft cleaning, 1.053 with release).
- Outlier flicker on real video lets stopped pixels be learned before release; the law does not
  model it.
- The verifier is a pretrained COCO detector: stopped objects outside its vocabulary are absorbed.
- The front end trails the best per-pixel methods on IOM (official SuBSENSE 0.657, PAWCS 0.776).
- Timings are from a desktop core, not an embedded board; the synchronous verifier stalls the
  frames on which it runs.
- Incremental PCP is a re-implementation (its abrupt-change re-initialisation is omitted because
  its threshold is not published).
- LASIESTA was not evaluated (host unreachable on 2026-10-23).

## Next

1. Asynchronous verifier, to remove the stall; measure, do not assume.
2. A random-matrix treatment of Proposition 1(b).
3. Timing on an embedded board (Raspberry Pi 5 or Jetson) if the venue requires it.
