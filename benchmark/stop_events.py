"""Stopped-object events of CDnet 2014 intermittent object motion, and event-level recall.

An event is a connected region of ground-truth foreground pixels that have been foreground for at
least 3 s (90 frames at 30 fps; ages counted from frame 1), followed across frames: per frame,
8-connected components of such pixels; a component inherits the id of the previous-frame event it
overlaps most, otherwise it starts a new event. Only frames of the official temporal region of
interest are scored. The recall of an event is the share of its pixel-frames that a method
detects; the benchmark reports the mean event recall with a cluster bootstrap over videos, then
events within each drawn video.

    python benchmark/stop_events.py list  --dataset <cdnet>/dataset --out benchmark/iom_stop_events.csv
    python benchmark/stop_events.py score --dataset <cdnet>/dataset --runs <root> --tags <name> [...]

``score`` expects masks at <root>/<tag>/intermittentObjectMotion/<video>/bin%06d.png (CDnet layout).
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from multiprocessing import Pool

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
import j11_events as ev  # noqa: E402  (the implementation used in the paper)

FIELDS = ("video", "event", "first", "last", "px", "dur")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("list")
    a.add_argument("--dataset", required=True)
    a.add_argument("--out", default=str(HERE / "iom_stop_events.csv"))
    b = sub.add_parser("score")
    b.add_argument("--dataset", required=True)
    b.add_argument("--runs", required=True)
    b.add_argument("--tags", nargs="+", required=True)
    b.add_argument("--draws", type=int, default=5000)
    args = ap.parse_args()
    videos = ev.cdnet.list_videos(args.dataset, ["intermittentObjectMotion"])
    tags = [] if args.cmd == "list" else args.tags
    runs = "" if args.cmd == "list" else args.runs
    with Pool(len(videos)) as pool:
        res = dict(pool.map(ev.events_of, [(v, runs, tags) for v in videos]))
    rows = [r for v in sorted(res) for r in res[v]]
    if args.cmd == "list":
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} events written to {args.out}")
        return
    point, ci, _ = ev.boot(rows, tags, n=args.draws)
    print(json.dumps({"events": len(rows), "event_recall": {t: {"mean": point[t], "ci95": ci[t]} for t in tags}},
                     indent=1))


if __name__ == "__main__":
    main()
