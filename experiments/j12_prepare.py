"""J12 §3: put the clean stopped-object datasets into the CDnet folder layout.

LASIESTA (Cuevas, Yanez, Garcia, CVIU 2016; CC BY-SA 4.0), static-camera sequences:

    <raw>/<seq>/<seq>-<i>.bmp          frames (24-bit BMP, 1-based)
    <raw>/<seq>-GT/<seq>-GT_<i>.png    labels: black background; red, green, yellow moving objects 1-3;
                                       white "moving objects remaining static"; grey (128) uncertain
    <raw>/<seq>.xml                    static periods of the objects that stop (only where they stop)

becomes, under <out>/<category>/<seq>/ (category = the LASIESTA code, e.g. I_CA):

    input/in%06d.png       the frame, losslessly (PNG, RGB)
    groundtruth/gt%06d.png CDnet labels: 255 for red/green/yellow/white, 170 (unknown, ignored by the
                           official rules) for grey, 0 for black; any other colour is an error
    static/st%06d.png      255 where the label is white (a moving object remaining static)
    ROI.bmp                the whole frame
    temporalROI.txt        <first> <last>: frames 1 .. first-1 are the methods' unscored warm-up
    static_periods.json    the XML periods (frame numbers as in the XML, 1-based)

    python experiments/j12_prepare.py lasiesta --raw <lasiesta>/raw --out <lasiesta>/dataset --first 51

SBM-RGBD (Camplani et al., ICIAP Workshops 2017) is already in the CDnet layout but publishes
ground truth for a subset of frames only; ``sbmrgbd`` copies a video's RGB input and fills every
frame without a ground-truth file with 170 (unknown), so the official rules ignore it. The
depth channel is not used.

    python experiments/j12_prepare.py sbmrgbd --raw <sbmrgbd>/raw --out <sbmrgbd>/dataset
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import numpy as np
from PIL import Image

BLACK, GREY = 0x000000, 0x808080
OBJECTS = (0xFF0000, 0x00FF00, 0xFFFF00)
WHITE = 0xFFFFFF


def lasiesta_one(args) -> dict:
    raw, out, seq, first = args
    raw, out = pathlib.Path(raw), pathlib.Path(out)
    cat = seq.rsplit("_", 1)[0]
    vdir = out / cat / seq
    for sub in ("input", "groundtruth", "static"):
        (vdir / sub).mkdir(parents=True, exist_ok=True)
    frames = sorted(raw.joinpath(seq).glob(f"{seq}-*.bmp"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
    n = len(frames)
    assert [int(p.stem.rsplit("-", 1)[1]) for p in frames] == list(range(1, n + 1)), seq
    first_label = None
    static_frames = []
    fg_px = 0
    shape = None
    for i in range(1, n + 1):
        with Image.open(raw / seq / f"{seq}-{i}.bmp") as im:
            rgb = im.convert("RGB")
            shape = rgb.size
            rgb.save(vdir / "input" / f"in{i:06d}.png")
        with Image.open(raw / f"{seq}-GT" / f"{seq}-GT_{i}.png") as im:
            g = np.asarray(im.convert("RGB")).astype(np.int64)
        key = (g[..., 0] << 16) | (g[..., 1] << 8) | g[..., 2]
        known = np.isin(key, (BLACK, GREY, WHITE) + OBJECTS)
        assert known.all(), f"{seq} frame {i}: unexpected label colours {np.unique(key[~known])[:5]}"
        lab = np.zeros(key.shape, np.uint8)
        lab[np.isin(key, OBJECTS + (WHITE,))] = 255
        lab[key == GREY] = 170
        st = np.where(key == WHITE, 255, 0).astype(np.uint8)
        Image.fromarray(lab).save(vdir / "groundtruth" / f"gt{i:06d}.png")
        Image.fromarray(st).save(vdir / "static" / f"st{i:06d}.png")
        if first_label is None and (lab == 255).any():
            first_label = i
        if st.any():
            static_frames.append(i)
        fg_px += int((lab == 255).sum())
    Image.fromarray(np.full((shape[1], shape[0]), 255, np.uint8)).save(vdir / "ROI.bmp")
    (vdir / "temporalROI.txt").write_text(f"{first} {n}\n")
    periods = []
    xml = raw / f"{seq}.xml"
    if xml.exists():
        root = ET.parse(xml).getroot()
        for obj in root.findall("static_moving_object"):
            for p in obj.findall("static_period"):
                periods.append({"object": int(obj.findtext("ID")), "start": int(p.findtext("start_frame")),
                                "end": int(p.findtext("final_frame"))})
    (vdir / "static_periods.json").write_text(json.dumps(periods, indent=1))
    return {"seq": seq, "frames": n, "size": shape, "first_labelled": first_label,
            "static_frames": [static_frames[0], static_frames[-1], len(static_frames)] if static_frames else None,
            "xml_periods": periods, "mean_fg_px": fg_px / n}


def lasiesta(raw: str, out: str, first: int, workers: int) -> list[dict]:
    seqs = sorted(p.name for p in pathlib.Path(raw).iterdir()
                  if p.is_dir() and re.fullmatch(r"[IO]_[A-Z]{2}_\d\d", p.name))
    with Pool(workers) as pool:
        rows = pool.map(lasiesta_one, [(raw, out, s, first) for s in seqs])
    for r in rows:                     # every white frame lies inside an XML period and vice versa
        if r["xml_periods"]:
            inside = set()
            for p in r["xml_periods"]:
                inside |= set(range(p["start"], p["end"] + 1))
            assert r["static_frames"] and r["static_frames"][2] == len(inside), r
        else:
            assert r["static_frames"] is None, r
    return rows


def sbm_one(args) -> dict:
    vsrc, vdir = (pathlib.Path(a) for a in args)
    (vdir / "input").mkdir(parents=True, exist_ok=True)
    (vdir / "groundtruth").mkdir(parents=True, exist_ok=True)
    frames = sorted((vsrc / "input").glob("in*.png"))
    n = len(frames)
    for p in frames:
        shutil.copyfile(p, vdir / "input" / p.name)
    shutil.copyfile(vsrc / "ROI.bmp", vdir / "ROI.bmp")
    shutil.copyfile(vsrc / "temporalROI.txt", vdir / "temporalROI.txt")
    with Image.open(frames[0]) as im:
        w, h = im.size
    have = 0
    odd: dict[int, int] = {}         # label values other than 0/85/170/255 (anti-aliased edges)
    for i in range(1, n + 1):
        src = vsrc / "groundtruth" / f"gt{i:06d}.png"
        dst = vdir / "groundtruth" / f"gt{i:06d}.png"
        if src.exists():
            with Image.open(src) as im:
                g = np.asarray(im.convert("L"))
            # copied unchanged: the official rule (255 positive, <= 50 negative, all else ignored)
            # is applied by the evaluator, so odd values are treated exactly as the dataset's script does
            vals, cnt = np.unique(g, return_counts=True)
            for v, c in zip(vals.tolist(), cnt.tolist()):
                if v not in (0, 85, 170, 255):
                    odd[v] = odd.get(v, 0) + c
            Image.fromarray(g).save(dst)
            have += 1
        else:
            Image.fromarray(np.full((h, w), 170, np.uint8)).save(dst)
    return {"video": f"{vdir.parent.name}/{vdir.name}", "frames": n, "gt_frames": have,
            "roi": (vsrc / "temporalROI.txt").read_text().split(),
            "odd_label_pixels": {str(k): v for k, v in sorted(odd.items())}}


def sbmrgbd(raw: str, out: str, workers: int) -> list[dict]:
    jobs = []
    for cat in sorted(p for p in pathlib.Path(raw).iterdir() if p.is_dir()):
        for v in sorted(p for p in cat.iterdir() if p.is_dir() and (p / "input").is_dir()):
            jobs.append((str(v), str(pathlib.Path(out) / cat.name / v.name)))
    with Pool(workers) as pool:
        return pool.map(sbm_one, jobs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", choices=("lasiesta", "sbmrgbd"))
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--first", type=int, default=51, help="LASIESTA: first scored frame")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--summary", default=None, help="write the per-video summary here (JSON)")
    args = ap.parse_args()
    rows = (lasiesta(args.raw, args.out, args.first, args.workers) if args.dataset == "lasiesta"
            else sbmrgbd(args.raw, args.out, args.workers))
    for r in rows:
        print(json.dumps(r))
    if args.summary:
        pathlib.Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.summary).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
