# Absorption and Lock-In in Tracker-Guided Streaming Subspace Background Models

> **Preprint — work in progress.** Both manuscripts in `paper/` are unpublished drafts
> (a letter prepared for *IEEE Signal Processing Letters* and an extended version). They
> have not yet been peer-reviewed or reviewed by my advisor, and their results and wording
> may change. Please cite them as preprints.

[Letter (PDF)](paper/short/main.pdf) · [Extended version (PDF)](paper/extended/main.pdf) · [Project page](https://kahyaoglu20.github.io/#abksvd-rpca) · [Portfolio](https://kahyaoglu20.github.io)

Ömer Kahyaoğlu — Mathematical Engineering Department, Faculty of Science and Letters,
İstanbul Teknik Üniversitesi (kahyaoglu20@itu.edu.tr)

Streaming low-rank background models must forget, and forgetting absorbs targets that stop. This
repository contains the analysis, the system, every experiment and both manuscripts:

* **An absorption law.** In a forgetting subspace model each pixel is an exponentially weighted
  least-squares regression on the model's scores, so a stopped target is learned by a per-pixel
  recursive least-squares ramp whose gain is the frame's *leverage*, independent of its size,
  unless a size-dependent *rank crossing* comes first. The law predicts absorption from the
  background alone.
* **A closed-loop analysis of tracker feedback.** Masks from a tracker prevent absorption but
  close a loop: masked fits have an exact error expectation, an expiry clock that the protected
  error can reset makes its persistence exponential in the horizon, the optimal horizon is a
  quantile of the stop durations, and a budgeted semantic verifier makes the horizon non-binding.
* **An evaluation on CDnet 2014** under a protocol fixed before the runs: a front end frozen on a
  development split, policy selection by leave-one-video-out on intermittent object motion (IOM),
  five held-out categories evaluated once, and four online subspace baselines run on the same
  frames.

![The operator console of the abksvd system: synthetic street scene, tracks, pipeline timing and service levels](docs/console.png)

*The operator console (`abksvd demo`): the live scene with confirmed tracks and model verdicts, per-stage pipeline timing, the service-level ladder and scene health.*

## Manuscripts

| Version | Format | Source | PDF |
|---|---|---|---|
| Letter | IEEE Signal Processing Letters, 4 pages | `paper/short/main.tex` | `paper/short/main.pdf` |
| Extended | Elsevier preprint (*Signal Processing*), 31 pages | `paper/extended/main.tex` | `paper/extended/main.pdf` |

Every number, table and data figure in both papers is written by
`paper/scripts/make_artifacts.py` from the raw results in `experiments/results/` and the data
archive; nothing is typed by hand. Both papers compile with zero LaTeX errors, warnings,
over/underfull boxes and BibTeX warnings (TeX Live 2025).

## Main results

<!-- results:start (written by paper/scripts/make_artifacts.py; do not edit) -->
| Method | IOM F (test) | Development F | Held-out F | All 11 categories | ms/frame |
|---|---|---|---|---|---|
| Verified loop V2 (ours) | 0.614 | 0.651 | 0.552 | 0.603 | 27.4 |
| Loop without verifier V0 (ours) | 0.445 | 0.614 | 0.526 | 0.558 | 8.3 |
| No feedback (ours) | 0.417 | 0.564 | 0.546 | 0.542 | -- |
| GRASTA (our run) | 0.241 | 0.462 | 0.413 | 0.419 | 3.0 |
| NORST (our run) | 0.458 | 0.555 | 0.284 | 0.423 | 79 |
| OR-PCA (our run) | 0.439 | 0.594 | 0.417 | 0.500 | 2.6 |
| incPCP (our run) | 0.331 | 0.521 | 0.435 | 0.465 | 0.3 |

Oracle masks (diagnostic reference): IOM F 0.771. Absorption law: median error 2 frames over 2,880 synthetic runs; the accumulated-leak rule declares 1,200 absorbed runs never absorbed. Cost: one idle desktop core; ours at 320x240 (V2 95th percentile 231.9 ms, synchronous verifier), baselines at 160x120 in MATLAB.
<!-- results:end -->

F-measures follow the official CDnet protocol (our evaluator reproduces the official MATLAB
confusion matrices exactly on 10 of 10 videos). The verified loop uses a pretrained COCO detector
(YOLOv10s); comparisons should account for that. Failure modes, ghosts and limitations are
reported in both papers.

## Repository layout

```
README.md            this file
LICENSE              Apache-2.0 (this repository's code and text)
THIRD_PARTY.md       data, model and baseline code from others, with versions and terms
CITATION.cff         how to cite
MANIFEST.sha256      SHA-256 of every file in the repository
DECISIONS.md         every methodological decision (D1-D29), dated, with reasons
STATUS.md            what is established, what is uncertain, what comes next
code/abksvd-rpca/    the system: Python package `abksvd`, tests, configs, docs, examples
experiments/         experiment and probe scripts, MATLAB baseline harness, raw results,
                     REGISTRY.md (one card per experiment: question, command, code version,
                     result, conclusion, status)
paper/               short/ and extended/ manuscripts, figures/, generated/ (numbers and
                     tables), scripts/ (make_artifacts.py, figstyle.py), steps/ (protocols
                     written before the runs they govern), refs.bib (verified references)
lit/                 literature report and the verified bibliography
theory/              derivation notes of the absorption law
third_party/         fetch script for the baseline code (pinned commits) and the YALL1 patch
data/                README for the data archive, which unpacks here
```

## Quick start

Python 3.10 or newer (the results were produced with Python 3.13.3).

```bash
cd code/abksvd-rpca
python -m pip install -e ".[all]"            # NumPy, SciPy, ONNX Runtime, OpenCV, Pillow, pytest
python -m pip install matplotlib              # figures of the papers
PYTHONPATH=src python -m pytest               # 77 tests
cd ../..
```

The theory checks need no data:

```bash
python experiments/e01_absorption_law.py --out experiments/results/e01 --workers 12   # law vs estimator
python experiments/e01_traces.py                                                       # Fig. 2 traces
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
| Held-out categories (masks scored, then deleted) | `python experiments/heldout_runs.py --dataset data/cdnet2014/dataset --model data/models/yolov10s/model.onnx --out data/tmp --workers 12` |
| Baselines (MATLAB R2024a) | `matlab -batch "addpath('experiments/baselines'); run_all('<method>', 'data/cdnet2014/dataset', 'data/cdnet2014/baselines', 'data/baselines', {'<category>'}, struct('lambda', <λ>))"` |
| Baseline λ selection | `python experiments/baselines/select_lambda.py data/cdnet2014/tune` |
| Scoring any mask folder | `python experiments/cdnet_run.py --dataset data/cdnet2014/dataset --score-only --tag <name> --out <root>` |
| Cost on an idle core | `python experiments/timing_idle.py --dataset data/cdnet2014/dataset --model data/models/yolov10s/model.onnx` |

Single-thread settings (`OMP_NUM_THREADS=1` etc.) are set by the scripts themselves. Results were
produced on Windows 11 with Python 3.13.3, NumPy 2.2.5, SciPy 1.17.0, Matplotlib 3.10.3,
Pillow 10.4.0, ONNX Runtime 1.20.1, MATLAB R2024a and TeX Live 2025.

## Methodology

* No number without a script that reproduces it; the registry records the command, code
  version and outputs of every experiment, including negative and exploratory ones.
* Protocols were written, and where possible committed, before the runs they govern
  (`paper/steps/`); deviations are recorded as dated amendments.
* The development split selects; IOM tests (leave-one-video-out); the 2014 categories were held
  out and evaluated once with the frozen method.
* Baselines whose defaults fail or are unspecified received one declared tuning budget on the
  development split; incremental PCP is a re-implementation, validated against its published
  result.
* Every reference was verified against its primary source (`lit/refs_verified.bib`).

## Licence and citation

The code and text of this repository are released under the Apache License 2.0 (`LICENSE`).
Data, model and baseline code from others keep their own terms (`THIRD_PARTY.md`). To cite, use
`CITATION.cff`.
