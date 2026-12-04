"""E19 (J13 §3): semantic background subtraction (Braham et al., ICIP 2017) on the masks of our no-feedback model.

At every pixel, with B the mask of the background model and p the probability the segmentation network gives to the relevant classes:

    p <= tau_bg        -> background
    p - M >= tau_fg    -> foreground       (M: semantic background, M_0 = p_0, M <- p with probability alpha where background)
    otherwise          -> B

Network: MIT CSAIL semantic-segmentation-pytorch, ade20k-resnet50dilated-ppm_deepsup (BSD-3; weights in <data>/models/csail_ppm).

    python experiments/e19_semantic_bgs.py off    --data ../data                 masks of the no-feedback model, development videos
    python experiments/e19_semantic_bgs.py select --data ../data                 threshold pair on the development videos
    python experiments/e19_semantic_bgs.py test   --data ../data                 IOM, LASIESTA, SBM-RGBD IntermittentMotion, once
    python experiments/e19_semantic_bgs.py look   --data ../data --image f.png   the probability map of one image
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "code" / "abksvd-rpca" / "src"))
import j11_analyse as ja  # noqa: E402
import j11_runs as jr  # noqa: E402
from abksvd.eval import cdnet  # noqa: E402

OUT = HERE / "results" / "e19"
TAU_BG = (0.0005, 0.001, 0.00366, 0.01, 0.03, 0.1)
TAU_FG = (0.5, 0.7, 0.8, 0.88627, 0.95)
DEFAULT = (0.00366, 0.88627)
PAIRS = tuple(itertools.product(TAU_BG, TAU_FG))
ALPHA = 0.00024
SHORT = 450
# person, car, cushion, box, book, boat, bus, truck, bottle, van, bag, bicycle (1-based ADE20K indices of the paper's classes)
RELEVANT = (13, 21, 40, 42, 68, 77, 81, 84, 99, 103, 116, 128)
BATCH = 8


# ------------------------------------------------------------------------------------------------ the network

def build_network(weights: pathlib.Path):
    """ResNet-50 (stem of three 3x3 convolutions, output stride 8) and pyramid pooling, with the attribute names of the released weights."""
    import torch
    from torch import nn

    def bn(n):
        return nn.BatchNorm2d(n)

    class Bottleneck(nn.Module):
        def __init__(self, inp, planes, stride, dilation, down):
            super().__init__()
            self.conv1, self.bn1 = nn.Conv2d(inp, planes, 1, bias=False), bn(planes)
            self.conv2 = nn.Conv2d(planes, planes, 3, stride, dilation, dilation, bias=False)
            self.bn2 = bn(planes)
            self.conv3, self.bn3 = nn.Conv2d(planes, 4 * planes, 1, bias=False), bn(4 * planes)
            self.relu = nn.ReLU(inplace=True)
            self.downsample = nn.Sequential(nn.Conv2d(inp, 4 * planes, 1, stride, bias=False), bn(4 * planes)) if down else None

        def forward(self, x):
            y = self.relu(self.bn1(self.conv1(x)))
            y = self.relu(self.bn2(self.conv2(y)))
            y = self.bn3(self.conv3(y))
            return self.relu(y + (x if self.downsample is None else self.downsample(x)))

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1, self.bn1 = nn.Conv2d(3, 64, 3, 2, 1, bias=False), bn(64)
            self.conv2, self.bn2 = nn.Conv2d(64, 64, 3, 1, 1, bias=False), bn(64)
            self.conv3, self.bn3 = nn.Conv2d(64, 128, 3, 1, 1, bias=False), bn(128)
            self.relu, self.maxpool = nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1)
            # the released network removes the strides of layers 3 and 4; the first block of each keeps half the dilation
            self.inp = 128
            self.layer1 = self.stage(64, 3, 1, 1, 1)
            self.layer2 = self.stage(128, 4, 2, 1, 1)
            self.layer3 = self.stage(256, 6, 1, 1, 2)
            self.layer4 = self.stage(512, 3, 1, 2, 4)

        def stage(self, planes, n, stride, first, rest):
            layers = [Bottleneck(self.inp, planes, stride, first, True)]
            self.inp = 4 * planes
            layers += [Bottleneck(self.inp, planes, 1, rest, False) for _ in range(n - 1)]
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.relu(self.bn2(self.conv2(x)))
            x = self.maxpool(self.relu(self.bn3(self.conv3(x))))
            return self.layer4(self.layer3(self.layer2(self.layer1(x))))

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.ppm = nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(s), nn.Conv2d(2048, 512, 1, bias=False), bn(512),
                                                    nn.ReLU(inplace=True)) for s in (1, 2, 3, 6)])
            self.conv_last = nn.Sequential(nn.Conv2d(4096, 512, 3, padding=1, bias=False), bn(512), nn.ReLU(inplace=True),
                                           nn.Dropout2d(0.1), nn.Conv2d(512, 150, 1))

        def forward(self, x):
            size = x.shape[-2:]
            pooled = [nn.functional.interpolate(m(x), size, mode="bilinear", align_corners=False) for m in self.ppm]
            return self.conv_last(torch.cat([x, *pooled], 1))

    enc, dec = Encoder(), Decoder()
    miss = enc.load_state_dict(torch.load(weights / "encoder_epoch_20.pth", map_location="cpu", weights_only=True), strict=False)
    assert not miss.missing_keys, miss
    miss = dec.load_state_dict(torch.load(weights / "decoder_epoch_20.pth", map_location="cpu", weights_only=True), strict=False)
    assert not miss.missing_keys and all("deepsup" in k or "_tmp_running" in k for k in miss.unexpected_keys), miss
    return nn.Sequential(enc, dec).eval()


class Semantics:
    def __init__(self, weights: pathlib.Path) -> None:
        import torch
        self.torch = torch
        self.net = build_network(weights).cuda().half().to(memory_format=torch.channels_last)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
        self.rel = torch.tensor([c - 1 for c in RELEVANT], device="cuda")

    def __call__(self, rgb: np.ndarray):
        """Batch of uint8 RGB frames (n, h, w, 3) -> probability of the relevant classes (n, h, w) on the GPU."""
        t = self.torch
        F = t.nn.functional
        with t.inference_mode():
            x = t.from_numpy(rgb).cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            h, w = x.shape[-2:]
            scale = SHORT / min(h, w)
            th, tw = (max(8, int(round(v * scale / 8)) * 8) for v in (h, w))
            x = F.interpolate(x, (th, tw), mode="bilinear", align_corners=False)
            x = ((x - self.mean) / self.std).half().to(memory_format=t.channels_last)
            logit = self.net(x).float()
            out = []
            for k in range(logit.shape[0]):                  # one at a time: 150 classes at full resolution
                up = F.interpolate(logit[k:k + 1], (h, w), mode="bilinear", align_corners=False)
                out.append(up.softmax(1)[0, self.rel].sum(0))
            return t.stack(out)


# --------------------------------------------------------------------------------------------- the combination

def frame_path(video, i: int) -> pathlib.Path:
    d = pathlib.Path(video.path) / "input"
    p = d / f"in{i:06d}.jpg"
    return p if p.exists() else d / f"in{i:06d}.png"


def load(video, mask_dir, i):
    rgb = np.asarray(Image.open(frame_path(video, i)).convert("RGB"))
    b = cdnet.as_binary(cdnet._read_png(str(mask_dir / f"bin{i:06d}.png"))) == 255
    g = None
    if i >= video.first:
        g = cdnet._read_png(video.gt_file(i))
        g = g[..., 0] if g.ndim == 3 else g
    return rgb, b, g


def combine(sem: Semantics, video, mask_dir, pairs, write=()):
    """Confusion counts [pair, (TP, FP, FN, TN)] over the temporal ROI; ``write``: [(pair index, folder)] masks to keep."""
    t = sem.torch
    gen = t.Generator(device="cuda").manual_seed(0)
    bg = t.tensor([p[0] for p in pairs], device="cuda").view(-1, 1, 1)
    fg = t.tensor([p[1] for p in pairs], device="cuda").view(-1, 1, 1)
    cm = t.zeros((len(pairs), 4), dtype=t.int64, device="cuda")
    M = None
    for _, d in write:
        d.mkdir(parents=True, exist_ok=True)
    idx = list(range(1, video.last + 1))
    with ThreadPoolExecutor(8) as pool:
        ahead = None
        for s in range(0, len(idx), BATCH):
            cur = ahead or [pool.submit(load, video, mask_dir, i) for i in idx[s:s + BATCH]]
            ahead = [pool.submit(load, video, mask_dir, i) for i in idx[s + BATCH:s + 2 * BATCH]]
            data = [c.result() for c in cur]
            P = sem(np.stack([d[0] for d in data]))
            for k, (_, b, g) in enumerate(data):
                p = P[k]
                B = t.from_numpy(b).cuda()
                if M is None:
                    M = p.expand(len(pairs), -1, -1).clone()
                D = t.where(p <= bg, t.zeros_like(B), t.where(p - M >= fg, t.ones_like(B), B))
                draw = t.rand(p.shape, device="cuda", generator=gen) < ALPHA
                M = t.where(draw & ~D, p, M)
                i = idx[s + k]
                if g is not None:
                    G = t.from_numpy(np.ascontiguousarray(g)).cuda()
                    pos, neg = G == cdnet.MOTION, G <= cdnet.SHADOW
                    cm[:, 0] += (D & pos).sum((1, 2))
                    cm[:, 1] += (D & neg).sum((1, 2))
                    cm[:, 2] += (~D & pos).sum((1, 2))
                    cm[:, 3] += (~D & neg).sum((1, 2))
                for j, d in write:
                    cdnet.write_mask(str(d / f"bin{i:06d}.png"), D[j].cpu().numpy())
    return cm.cpu().numpy()


# ------------------------------------------------------------------------------------------------------- steps

def off_masks(args):
    from abksvd.config import Config
    from abksvd.pipeline.engine import Pipeline
    video, out = args
    cfg_file, overrides = jr.variant_spec("OFFlog", "")
    src = {"path": os.path.join(video.path, "input").replace("\\", "/"), "pattern": jr.input_pattern(video), "fps": jr.FPS}
    params = "{" + ", ".join(f"{k}={json.dumps(v)}" for k, v in src.items()) + "}"
    cfg = Config.load(str(jr.CONFIGS / cfg_file), ['source.kind="images"', f"source.params={params}", "realtime=false",
                                                   'device.profile="generic"', *overrides])
    pipe, source = Pipeline.from_config(cfg)
    pipe.governor.pin(0)
    pipe.capture_layers = True
    d = pathlib.Path(out) / video.category / video.name
    d.mkdir(parents=True, exist_ok=True)
    for frame in source:
        i = frame.index + 1
        if i > video.last:
            break
        res = pipe.process(frame)
        cdnet.write_mask(str(d / f"bin{i:06d}.png"),
                         cdnet.upsample_mask(res.layers["foreground"] > 0, pipe.background.factor, np.asarray(frame.data).shape[:2]))
    pipe.close()
    return video.category, video.name, cdnet.evaluate_video(video, str(d)).tolist()


def step_off(data: pathlib.Path, workers: int) -> None:
    videos = cdnet.list_videos(str(data / "cdnet2014" / "dataset"), list(ja.DEV))
    ref = {k: v[:4] for k, v in ja.load_cm(data / "cdnet2014" / "runs" / "paper_off_dev" / "cm.csv").items()}
    with Pool(workers, maxtasksperchild=1) as pool:
        jobs = sorted([(v, data / "cdnet2014" / "runs" / "e19_off_dev") for v in videos], key=lambda j: -j[0].last)
        same = 0
        for cat, name, cm in pool.imap_unordered(off_masks, jobs):
            ok = [int(x) for x in cm[:4]] == [int(x) for x in ref[(cat, name)]]
            same += ok
            print(cat, name, "equal to the archived run" if ok else f"DIFFERENT {cm} {ref[(cat, name)]}", flush=True)
    print(f"{same} of {len(videos)} development videos reproduce the archived confusion matrix")


def step_select(data: pathlib.Path) -> None:
    sem = Semantics(data / "models" / "csail_ppm")
    videos = cdnet.list_videos(str(data / "cdnet2014" / "dataset"), list(ja.DEV))
    OUT.mkdir(parents=True, exist_ok=True)
    done = {}
    path = OUT / "dev_cm.json"
    if path.exists():
        done = json.loads(path.read_text())
    for v in sorted(videos, key=lambda v: v.last):
        key = f"{v.category}/{v.name}"
        if key in done:
            continue
        t0 = time.time()
        done[key] = combine(sem, v, data / "cdnet2014" / "runs" / "e19_off_dev" / v.category / v.name, PAIRS).tolist()
        path.write_text(json.dumps(done))
        print(key, v.last, f"frames {v.last / (time.time() - t0):.0f} fps", flush=True)
    F = np.array([[ja.fmeas(*c[:3]) for c in done[f"{v.category}/{v.name}"]] for v in videos])
    cats = np.array([v.category for v in videos])
    dev = np.mean([F[cats == c].mean(0) for c in ja.DEV], axis=0)
    best = int(np.argmax(dev))
    out = {"pairs": PAIRS, "dev_F": dev.tolist(), "selected": PAIRS[best], "selected_F": float(dev[best]),
           "default": DEFAULT, "default_F": float(dev[PAIRS.index(DEFAULT)]),
           "per_video": {f"{v.category}/{v.name}": F[k].tolist() for k, v in enumerate(videos)}}
    (OUT / "selection.json").write_text(json.dumps(out, indent=1))
    print("selected", out["selected"], round(out["selected_F"], 4), "default", round(out["default_F"], 4))


def step_test(data: pathlib.Path) -> None:
    sem = Semantics(data / "models" / "csail_ppm")
    sel = tuple(json.loads((OUT / "selection.json").read_text())["selected"])
    pairs = [sel, DEFAULT]
    sets = [("iom", data / "cdnet2014", [ja.IOM]), ("las", data / "lasiesta", None), ("sbm", data / "sbmrgbd", ["IntermittentMotion"])]
    rows = []
    for tag, root, cats in sets:
        cats = cats or sorted(p.name for p in (root / "dataset").iterdir() if p.is_dir())
        for v in cdnet.list_videos(str(root / "dataset"), cats):
            src = root / "runs" / "j11_OFFlog" / v.category / v.name
            keep = [(0, root / "runs" / "j11_SEM" / v.category / v.name), (1, root / "runs" / "j11_SEMdef" / v.category / v.name)]
            t0 = time.time()
            cm = combine(sem, v, src, pairs, keep)
            check = cdnet.evaluate_video(v, str(keep[0][1]))            # the official-rule scorer on the written masks
            assert [int(x) for x in check[:4]] == [int(x) for x in cm[0]], (v.name, check, cm[0])
            for name, c in zip(("selected", "default"), cm):
                rows.append([tag, v.category, v.name, name, *map(int, c), f"{ja.fmeas(*c[:3]):.4f}"])
            print(tag, v.name, [round(ja.fmeas(*c[:3]), 3) for c in cm], f"{v.last / (time.time() - t0):.0f} fps", flush=True)
    with open(OUT / "test.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "category", "video", "pair", "TP", "FP", "FN", "TN", "F"])
        w.writerows(rows)


def step_look(data: pathlib.Path, image: str, out: str) -> None:
    sem = Semantics(data / "models" / "csail_ppm")
    rgb = np.asarray(Image.open(image).convert("RGB"))
    t0 = time.time()
    p = sem(rgb[None])[0].cpu().numpy()
    print("probability", p.min(), p.max(), "share > 0.5:", (p > 0.5).mean(), f"{time.time() - t0:.2f} s")
    Image.fromarray(np.hstack([rgb, np.repeat((255 * p).astype(np.uint8)[..., None], 3, 2)])).save(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("off", "select", "test", "look"))
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--image")
    ap.add_argument("--out", default="look.png")
    args = ap.parse_args()
    data = pathlib.Path(args.data)
    if args.step == "off":
        step_off(data, args.workers)
    elif args.step == "select":
        step_select(data)
    elif args.step == "test":
        step_test(data)
    else:
        step_look(data, args.image, args.out)


if __name__ == "__main__":
    main()
