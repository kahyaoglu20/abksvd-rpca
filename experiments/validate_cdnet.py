"""Compare abksvd.eval.cdnet confusion matrices with the official MATLAB code's.

    python experiments/validate_cdnet.py <run>/cm.csv cm_matlab.csv

Exit status 0 only if every video's TP, FP, FN, TN, SE agree exactly.
"""
from __future__ import annotations

import csv
import sys


def load(path: str) -> dict[tuple[str, str], tuple[int, ...]]:
    with open(path) as fh:
        return {(r["category"], r["video"]): tuple(int(r[k]) for k in ("TP", "FP", "FN", "TN", "SE"))
                for r in csv.DictReader(fh)}


def main() -> int:
    ours, ref = load(sys.argv[1]), load(sys.argv[2])
    common = sorted(set(ours) & set(ref))
    bad = [k for k in common if ours[k] != ref[k]]
    for k in common:
        print(f"{k[0]:26s} {k[1]:16s} {'OK ' if ours[k] == ref[k] else 'DIFF'} ours {ours[k]} official {ref[k]}")
    missing = sorted(set(ours) ^ set(ref))
    print(f"\n{len(common)} videos compared, {len(bad)} differ; {len(missing)} present on one side only")
    return 1 if bad or not common else 0


if __name__ == "__main__":
    sys.exit(main())
