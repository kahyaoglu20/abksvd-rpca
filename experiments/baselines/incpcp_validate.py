"""Validation of the incPCP re-implementation (J03 amendment 3, check ii).

Scores the full-resolution grayscale runs on CDnet baseline/highway (temporal ROI 470-1700, the
frames used in Rodriguez & Wohlberg 2016, Fig. 3) for each lambda of the grid, native rule
(per-frame unimodal threshold of |S|) and common rule. The paper reports F = 0.7455.

    python experiments/baselines/incpcp_validate.py <cdnet>/dataset <cdnet>/incpcp_validation
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "abksvd-rpca" / "src"))
from abksvd.eval import cdnet  # noqa: E402

PAPER_F = 0.7455


def main() -> None:
    dataset, runs = sys.argv[1], pathlib.Path(sys.argv[2])
    video = next(v for v in cdnet.list_videos(dataset, ["baseline"]) if v.name == "highway")
    out = {"paper_F": PAPER_F, "video": "baseline/highway", "frames": [video.first, video.last], "runs": {}}
    for lam_dir in sorted(runs.glob("lam*")):
        res = {}
        for rule in ("native", "common"):
            cm = cdnet.evaluate_video(video, str(lam_dir / f"incpcp_{rule}" / "baseline" / "highway"))
            m = cdnet.metrics(cm)
            res[rule] = {"F": round(m["fmeasure"], 6), "recall": round(m["recall"], 6),
                         "precision": round(m["precision"], 6)}
        out["runs"][lam_dir.name[3:]] = res
        print(lam_dir.name, res, flush=True)
    dest = ROOT / "experiments" / "results" / "b02_incpcp_validation.json"
    dest.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
