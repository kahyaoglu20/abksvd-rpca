# The Leverage Law of Absorption in Streaming Subspace Background Models, with Design Rules for Feedback

Ömer Kahyaoğlu — Mathematical Engineering Department, Faculty of Science and Letters,
İstanbul Teknik Üniversitesi (kahyaoglu20@itu.edu.tr)

## Read the papers

| [<img src="docs/cover_letter.png" width="330" alt="First page of the letter">](paper/short/main.pdf) | [<img src="docs/cover_extended.png" width="330" alt="First page of the extended version">](paper/extended/main.pdf) |
|:---:|:---:|
| **Letter** · 4 pages + references<br>The law, its tests and what it implies<br>[**Read**](paper/short/main.pdf) · [Download PDF](https://github.com/kahyaoglu20/abksvd-rpca/releases/latest/download/kahyaoglu-leverage-law-letter.pdf) | **Extended version** · 53 pages<br>Full proofs, feedback rules and every experiment<br>[**Read**](paper/extended/main.pdf) · [Download PDF](https://github.com/kahyaoglu20/abksvd-rpca/releases/latest/download/kahyaoglu-leverage-law-extended.pdf) |

> **Preprints, work in progress.** Both papers are unpublished drafts (the letter is prepared for
> *IEEE Signal Processing Letters*). They have not yet been peer-reviewed or reviewed by my advisor,
> and their results and wording may change. Please cite them as preprints.

[Project page](https://kahyaoglu20.github.io/#abksvd-rpca) · [Portfolio](https://kahyaoglu20.github.io)

## What is in this repository

*Release 2.2.1 (2026-12-05). What changed since 1.0.0, and why: `CHANGELOG.md`,
`paper/steps/J11_v2_review_response.md`, `paper/steps/J12_v2_completion.md`,
`paper/steps/J13_gain_and_semantics.md`, `DECISIONS.md` (D30–D56).*

Streaming low-rank background models must forget, and forgetting absorbs targets that stop. This
repository contains the analysis, the system, every experiment and the manuscripts. It is an
analysis: the system does not improve on the best per-pixel and semantic methods on CDnet 2014,
and we do not claim that it does.

* **The leverage law of absorption.** Under the projection approximation, and with scores that
  ignore the target, each pixel of a forgetting subspace model is learned by recursive least
  squares on the model's own scores. A stopped target is absorbed by a ramp whose gain is the
  leverage of the frames if the scores change slowly and smaller if they change fast,
  independently of its size, unless its leak first lifts the top
  uncounted eigenvalue of the weighted window over the rank threshold; we bracket that eigenvalue
  with high probability through a secular equation and a noise-edge lemma. Stated with a generic
  gain, the law predicts that OR-PCA absorbs later the later a target stops and GRASTA does not;
  the authors' code confirms the direction, not the size.
* **Design rules for feedback that protects stopped targets.** No operator driven by residuals
  alone retains stopped targets longer than it fails to adapt to real background changes; every
  causal protection policy is a randomised horizon; a protection clock that the protected error
  can reset makes its persistence exponential in the horizon; verifying a track once makes each
  false confirmation permanent.
* **Tests.** On the implemented estimator (synthetic, including scores of different speed and a
  refinement that failed), across estimators (authors' code), on real video (a stopped object is gone
  a few frames after its learning starts, and what starts it is mostly the front end taking the object
  for a model error), and on CDnet 2014 with intermittent object motion
  (IOM) as a validation category: exact paired tests, event-level confidence intervals, measured
  verifier error rates, baselines equalised in grid size and post-processing, and a
  detector-only ablation, which shows that the pretrained detector, not the tracker loop, carries
  the gain on stopped objects.
* **Clean tests** on two datasets never used in the design, each with its protocol committed
  before the runs: on LASIESTA detector-only
  protection retains stopped objects (recall 0.83 against 0.01 without feedback), while two
  baselines lead in overall F-measure; in the stopped-object category of SBM-RGBD that gain
  does not recur (0.316 against 0.310 without feedback and 0.410 for the verified loop, six videos,
  no significant difference), all three declared predictions fail, and NORST and incremental PCP
  lead among the subspace baselines. SemanticBGS, which corrects our masks without feedback with a segmentation
  network on every frame, has the highest F-measure on both datasets (0.846 and 0.613), but it does not
  stop the learning and loses the object its network does not recognise (recall 0.04 against 0.99).

![The operator console of the abksvd system: synthetic street scene, tracks, pipeline timing and service levels](docs/console.png)

*The operator console (`abksvd demo`): the live scene with confirmed tracks and model verdicts, per-stage pipeline timing, the service-level ladder and scene health.*

## Manuscripts

| Version | Format | Source | PDF |
|---|---|---|---|
| Letter (the law and what it implies for protection) | IEEE Signal Processing Letters | `paper/short/main.tex` | `paper/short/main.pdf` |
| Extended (manuscript of record) | Elsevier preprint (*Signal Processing*) | `paper/extended/main.tex` | `paper/extended/main.pdf` |

The papers overlap: submit one at a time, and whichever goes second cites the first (D39; the
order is the author's decision).

Every number, table and data figure in the papers is written by
`paper/scripts/make_artifacts.py` from the raw results in `experiments/results/` and the data
archive; nothing is typed by hand. They compile with zero LaTeX errors, warnings,
over/underfull boxes and BibTeX warnings (TeX Live 2025).

## Main results

<!-- results:start (written by paper/scripts/make_artifacts.py; do not edit) -->
| Method | IOM F (validation) | Development F | Held-out F | All 11 categories | ms/frame |
|---|---|---|---|---|---|
| Verified loop V2 (frozen; ours) | 0.614 | 0.651 | 0.552 | 0.603 | 27.4 |
| Detector boxes only (post-freeze variant) | 0.646 | 0.706 | -- | -- | -- |
| Re-verifying loop V5 (post-freeze variant) | 0.593 | 0.659 | -- | -- | -- |
| Loop without verifier V0 (ours) | 0.445 | 0.614 | 0.526 | 0.558 | 8.3 |
| No feedback (ours) | 0.417 | 0.564 | 0.546 | 0.542 | -- |
| GRASTA (our run) | 0.241 | 0.462 | 0.413 | 0.419 | 3.0 |
| NORST (our run) | 0.458 | 0.555 | 0.284 | 0.423 | 79 |
| OR-PCA (our run) | 0.439 | 0.594 | 0.417 | 0.500 | 2.6 |
| incPCP (our run) | 0.331 | 0.521 | 0.435 | 0.465 | 0.3 |

Oracle masks (diagnostic reference): IOM F 0.771. Absorption law: median error 2 frames over 2,880 synthetic runs, 89 % within a factor of two (90th-percentile relative error 0.75); the accumulated-leak rule declares 1,200 absorbed runs never absorbed. IOM is a validation category (also used for design diagnostics); exact paired p for V2 vs V0 on IOM: 0.0625 (n = 6). Baselines here use the authors' foreground rules at <= 20,000 cells; equalised results are in the extended paper. Cost: one idle desktop core; ours at 320x240 (V2 95th percentile 231.9 ms, synchronous verifier), baselines at 160x120 in MATLAB.

Clean tests on data never used in the design (protocols committed before the runs; `paper/steps/J12_v2_completion.md`):

| Method | LASIESTA F | LASIESTA stopped-object recall | LASIESTA event recall | SBM-RGBD IntermittentMotion F | SBM-RGBD F, mean over five other categories* |
|---|---|---|---|---|---|
| No feedback | 0.504 | 0.01 | 0.21 | 0.310 | 0.469 |
| V0 | 0.475 | 0.04 | 0.30 | 0.301 | 0.490 |
| V2 (frozen) | 0.502 | 0.19 | 0.51 | 0.410 | 0.540 |
| Detector boxes only | 0.603 | 0.83 | 0.75 | 0.316 | 0.567 |
| SemanticBGS on the masks without feedback (segmentation network on every frame) | 0.846 | 0.85 | 0.83 | 0.613 | -- |
| GRASTA (80k cells + filter) | 0.579 | 0.02 | 0.02 | 0.362 | 0.398 |
| NORST (80k cells + filter) | 0.526 | 0.67 | 0.77 | 0.532 | 0.673 |
| OR-PCA (80k cells + filter) | 0.746 | 0.07 | 0.30 | 0.440 | 0.552 |
| incPCP (80k cells + filter) | 0.734 | 0.30 | 0.55 | 0.536 | 0.624 |

LASIESTA: 20 static-camera sequences, three stops (a person twice, a bag); SBM-RGBD: RGB only, ground truth on a subset of frames; *the secondary categories except Bootstrapping, where NORST and incPCP cannot be initialised (no frame precedes its temporal ROI). Details, tests and diagnostics: Section 8 of the extended paper.
<!-- results:end -->

F-measures follow the official CDnet protocol (our evaluator reproduces the official MATLAB
confusion matrices exactly on 10 of 10 videos). Protection uses a pretrained COCO detector
(YOLOv10s); comparisons should account for that. Failure modes, ghosts and limitations are
reported in the papers.

## Repository layout

```
README.md            this file
CHANGELOG.md         what changed between releases
LICENSE              Apache-2.0 (this repository's code and text)
THIRD_PARTY.md       data, model and baseline code from others, with versions and terms
CITATION.cff         how to cite
MANIFEST.sha256      SHA-256 of every file in the repository (sha256sum -c format)
DECISIONS.md         every methodological decision (D1-D55), dated, with reasons
STATUS.md            what is established, what is uncertain, what comes next
code/abksvd-rpca/    the system: Python package `abksvd`, tests, configs, docs, examples
experiments/         experiment and probe scripts, MATLAB baseline harness, raw results,
                     REGISTRY.md (one card per experiment: question, command, code version,
                     result, conclusion, status)
benchmark/           stopped-target benchmark, versioned separately: synthetic stop episodes,
                     the CDnet IOM stop-event list, event-level recall
paper/               short/ and extended/ manuscripts, figures/, generated/ (numbers and
                     tables), scripts/ (make_artifacts.py, figstyle.py), steps/ (protocols
                     written before the runs they govern), refs.bib (verified references)
lit/                 literature report and the verified bibliography
theory/              derivation notes
third_party/         fetch script for the baseline code (pinned commits) and the YALL1 patch
data/                README for the data archive, which unpacks here
docs/                the console screenshot above
```

## Quick start

Python 3.10 or newer (the results were produced with Python 3.13.3).

```bash
cd code/abksvd-rpca
python -m pip install -e ".[all]"            # NumPy, SciPy, ONNX Runtime, OpenCV, Pillow, pytest
python -m pip install matplotlib              # figures of the papers
PYTHONPATH=src python -m pytest               # 79 tests
cd ../..
```

The theory checks need no data:

```bash
python experiments/e01_absorption_law.py --out experiments/results/e01 --workers 12   # law vs estimator
python experiments/probes/p11_apriori_clean.py --workers 4                             # pre-onset leverages
python experiments/e01s_rescore.py                                                     # secular rule, bracket, a priori
python experiments/probes/p06_masked_precheck.py                                       # masked coefficients
python experiments/probes/p07_loop_precheck.py                                         # persistence, horizon
```

## Data

The data archive `abksvd-database.zip` (distributed beside this repository) unpacks into `data/`:
the CDnet 2014 videos, every mask our method and the baselines produced, the baseline tuning
runs, the timing logs and the verifier model. `data/README.md` lists its contents. Without the
archive, the CDnet 2014 dataset can be downloaded from changedetection.net, and the baseline code
fetched with `bash third_party/fetch_baselines.sh`.

## Reproducing the papers

From the repository root, with the archive unpacked into `data/`:

```bash
python paper/scripts/make_artifacts.py --cdnet data/cdnet2014     # numbers, tables, figures
cd paper/short    && pdflatex main && bibtex main && pdflatex main && pdflatex main && cd ../..
cd paper/extended && pdflatex main && bibtex main && pdflatex main && pdflatex main && cd ../..
```

To rerun an experiment, take its command from `experiments/REGISTRY.md` (placeholders:
`<cdnet>` = `data/cdnet2014`, `<onnx>` = `data/models/yolov10s/model.onnx`,
`<baselines>` = `data/baselines`). The main ones:

| Result | Command (from the repository root) |
|---|---|
| Frozen method on IOM and development (V0–V4) | `python experiments/j4_policy_runs.py --dataset data/cdnet2014/dataset --model data/models/yolov10s/model.onnx --out data/cdnet2014/runs --workers 12` |
| Policy selection (protocol fixed before the runs) | `python experiments/j4_policy_analyse.py` |
| 2.0.0 variants and logged reruns (V5, detector only, horizon sweep, verifier logs, real-video law) | `python experiments/j11_runs.py --dataset data/cdnet2014/dataset --model data/models/yolov10s/model.onnx --out data/cdnet2014/runs --workers 8 --variants V2log V5 DONLY TP1 TP2 TP5 TP10 TP15 TP30 TP60 TPinf OFFlog` |
| Their analysis | `python experiments/j11_analyse.py --dataset data/cdnet2014/dataset --runs data/cdnet2014/runs` |
| Exact tests and stop events | `python experiments/j11_events.py --dataset data/cdnet2014/dataset --runs data/cdnet2014/runs --tags paper_off j4_V0 j4_V2 j11_DONLY j11_V5` |
| Estimator family (MATLAB R2024a) | `matlab -batch "addpath('experiments/baselines'); e10_family('data/baselines', 'experiments/results/e10/raw.csv')"` |
| Held-out categories (masks scored, then deleted) | `python experiments/heldout_runs.py --dataset data/cdnet2014/dataset --model data/models/yolov10s/model.onnx --out data/tmp --workers 12` |
| Baselines (MATLAB R2024a) | `matlab -batch "addpath('experiments/baselines'); run_all('<method>', 'data/cdnet2014/dataset', 'data/cdnet2014/baselines', 'data/baselines', {'<category>'}, struct('lambda', <λ>))"` |
| Baselines at 80 000 cells | `bash experiments/baselines/e14_queue.sh <N> <method>:<λ>:<dev\|iom\|val>` then `python experiments/e14_select.py --tune data/cdnet2014/tune80k --dataset data/cdnet2014/dataset` |
| Baselines with our post-processing | `python experiments/e14_equalise.py --masks <mask root(s)> --cells <20000\|80000> --dataset data/cdnet2014/dataset --out experiments/results/e14/<tag>` |
| Scoring any mask folder | `python experiments/cdnet_run.py --dataset data/cdnet2014/dataset --score-only --tag <name> --out <root>` |
| Cost on an idle core | `python experiments/timing_idle.py --dataset data/cdnet2014/dataset --model data/models/yolov10s/model.onnx` |
| NORST at 80 000 cells (operator-form CGLS) | `bash experiments/baselines/j12_norst_queue.sh <N> 80000 <out root> <category/video> ...` |
| Clean datasets into the CDnet layout | `python experiments/j12_prepare.py lasiesta --raw data/lasiesta/raw --out data/lasiesta/dataset --first 51` (or `sbmrgbd --raw ... --out ...`) |
| Our variants on a clean dataset | `python experiments/j12_clean_runs.py --dataset data/lasiesta/dataset --model data/models/yolov10s/model.onnx --out data/lasiesta/runs --results experiments/results/j12/lasiesta --variants OFFlog V0 V2log DONLY V5` |
| Speed of the scores, causes of early losses (2.2.0) | `python experiments/e17_score_dynamics.py --workers 12`; `python experiments/e18_real_response.py --run --analyse --data data`; `python experiments/e21_early_losses.py --data data` |
| SemanticBGS on our masks (2.2.0; needs a GPU) | `python experiments/e19_semantic_bgs.py <off, select, test> --data data` |
| Baselines on a clean dataset | `bash experiments/baselines/j12_clean_queue.sh <N> data/lasiesta/dataset data/lasiesta/baselines <method>:<λ>:<cells> ...` |
| Their analysis | `python experiments/j12_clean_analyse.py --root data/lasiesta --results experiments/results/j12/lasiesta` (`--no-events` for SBM-RGBD) |

Single-thread settings (`OMP_NUM_THREADS=1` etc.) are set by the scripts themselves. Results were
produced on Windows 11 with Python 3.13.3, NumPy 2.2.5, SciPy 1.17.0, Matplotlib 3.10.3,
Pillow 10.4.0, ONNX Runtime 1.20.1, MATLAB R2024a and TeX Live 2025.

## Methodology

* No number without a script that reproduces it; the registry records the command, code
  version and outputs of every experiment, including negative and exploratory ones.
* Protocols were written, and committed, before the runs they govern (`paper/steps/`);
  deviations are recorded as dated amendments. Post-freeze variants are reported next to the
  frozen method, never in its place.
* The development split selects; IOM is a validation category (it chose among protection
  policies and was used for design diagnostics); the 2014 categories were held out and evaluated
  once with the frozen method. LASIESTA and SBM-RGBD, never used in the design, are the clean
  tests; each protocol and its predictions were committed before the first run.
* Baselines whose defaults fail or are unspecified received one declared tuning budget on the
  development split; incremental PCP is a re-implementation, validated against its published
  result. Baselines are also reported with our post-processing and grid budget.
* Every reference was verified against its primary source (`lit/refs_verified.bib`).

## Licence and citation

The code and text of this repository are released under the Apache License 2.0 (`LICENSE`).
Data, model and baseline code from others keep their own terms (`THIRD_PARTY.md`). To cite, use
`CITATION.cff`; the benchmark has its own (`benchmark/CITATION.cff`).
