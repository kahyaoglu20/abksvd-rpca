"""Summarise P04: do outline statistics separate protected real objects from protected model errors?"""
import csv
import pathlib

import numpy as np

RES = pathlib.Path(__file__).resolve().parents[1] / "results" / "p04"
rows = list(csv.DictReader(open(RES / "samples.csv")))
for r in rows:
    for k in ("step_frame", "step_model", "gt_motion", "gt_static", "still_s"):
        r[k] = float(r[k])
    r["gt_scored"], r["illumination"] = int(r["gt_scored"]), int(r["illumination"])
obj = [r for r in rows if r["gt_scored"] >= 50 and r["gt_motion"] >= 0.3]
err = [r for r in rows if r["gt_scored"] >= 50 and r["gt_motion"] <= 0.02 and r["gt_static"] >= 0.5]
out = [f"protected samples {len(rows)}; ground-truth classes: real objects {len(obj)}, model errors {len(err)} "
       f"(rest: outside ROI, mixed or too small)"]
for name, sel in (("object", obj), ("error", err)):
    sf = np.array([r["step_frame"] for r in sel])
    sm = np.array([r["step_model"] for r in sel])
    out.append(f"  {name:6s} frame outline/sigma median {np.median(sf):5.2f} IQR [{np.percentile(sf, 25):.2f}, "
               f"{np.percentile(sf, 75):.2f}]  model outline/sigma median {np.median(sm):5.2f}  "
               f"illumination flag {np.mean([r['illumination'] for r in sel]):.2f}")
sf_o = np.array([r["step_frame"] for r in obj])
sf_e = np.array([r["step_frame"] for r in err])
out.append("verifier 'object if frame outline/sigma > theta': theta, alpha (objects rejected), beta (errors confirmed)")
for th in (1, 2, 3, 4, 6, 8):
    out.append(f"  {th:3d}  alpha {np.mean(sf_o <= th):.2f}  beta {np.mean(sf_e > th):.2f}")
for v in sorted({r["video"] for r in rows}):
    out.append(f"  {v:14s} objects {sum(r['video'] == v for r in obj):4d}  errors {sum(r['video'] == v for r in err):4d}")
text = "\n".join(out)
(RES / "analysis.txt").write_text(text + "\n", encoding="utf8")
print(text)
