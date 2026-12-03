# Stopped-target benchmark (version 1.0.0)

A small benchmark for **absorption of stopped targets** by background models, separated from the
paper's code so that it can be cited and versioned on its own (`CITATION.cff`, `VERSION`). It has
three parts; each is the implementation used in the paper, not a re-implementation.

| Part | File | What it gives |
|---|---|---|
| Synthetic stop episodes | `synthetic_stop.py` | One square target of given side and contrast stops at `t0` in a smooth synthetic scene with Gaussian noise; the clean stream with the same noise is written beside it. This is the generator of experiment E1. |
| CDnet IOM stop events | `iom_stop_events.csv` | The stopped-object events of the six CDnet 2014 *intermittent object motion* videos, derived from the ground truth alone (definition below). |
| Event-level recall | `stop_events.py score` | Mean recall over events with a cluster bootstrap over videos, then events; works on any mask folder in CDnet layout. |

## Definitions

* **Absorption time (synthetic).** Frames after `t0` until the median residual of the method's
  background estimate over the target's support falls below the method's detection threshold and
  stays there for 5 frames.
* **Stop event (CDnet).** Ground-truth foreground pixels that have been foreground for at least
  3 s (90 frames; ages counted from frame 1); per frame, their 8-connected components; a component
  inherits the id of the previous-frame event it overlaps most, otherwise it starts a new event.
  Only frames inside the official temporal region of interest are scored. The duration of an event
  is the largest foreground age among its pixels in its last frame (censored at the end of the
  video).
* **Event recall.** The detected share of an event's pixel-frames; the benchmark reports the mean
  over events, with a 95 % interval from 5000 cluster-bootstrap draws (videos, then events within
  each drawn video).

The event list is dominated by *sofa* (see the per-video counts in `iom_stop_events.csv`); report
per-video results next to the pooled mean.

## Use

```bash
python benchmark/synthetic_stop.py --seed 101 --side 8 --contrast 10 --t0 400 --frames 1100 --out episode.npz
python benchmark/stop_events.py list  --dataset <cdnet>/dataset
python benchmark/stop_events.py score --dataset <cdnet>/dataset --runs <root> --tags <method>
```

The scripts import `experiments/absorption_lib.py`, `experiments/j11_events.py` and the evaluator
`abksvd.eval.cdnet` of this repository (Python 3.10+, NumPy, SciPy, Pillow). CDnet 2014 itself is
not redistributed; download it from changedetection.net.

## Versioning

The benchmark's version changes only when a definition, the generator or the event list changes;
it is independent of the paper's release number. Version 1.0.0 was frozen with release 2.0.0 of
the repository (2026-12-03).
