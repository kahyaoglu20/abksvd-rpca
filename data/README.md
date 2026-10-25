# Data

The data archive `abksvd-database.zip` unpacks into this folder (run the unzip from the
repository root). It holds the inputs and every raw output that the papers and the experiment
registry refer to; the repository itself holds the code, the small result files and the
manuscripts. File counts, sizes and the archive's SHA-256 are listed in `DATABASE_MANIFEST.md`,
shipped beside the archive.

```
data/
  cdnet2014/
    dataset/                 CDnet 2014, 11 categories, 53 videos (input frames, ground truth,
                             ROI, temporal ROI), as downloaded from changedetection.net
    runs/<tag>/              masks of our method (bin%06d.png per frame of the temporal ROI),
                             per-video confusion matrices (cm.csv) and summary.json, one folder
                             per registered run: paper_off, paper_off_dev, paper_oracle,
                             paper_P0, paper_relaxed, j4_V0..j4_V4 (IOM masks), and the
                             diagnostic runs of the default front end (w4_*, w4b_*,
                             full_v1_feedback_*, abl_*, diag_oracle_protect)
    baselines/               GRASTA, NORST, OR-PCA, incPCP: native and common-rule masks
                             (<method>_native, <method>_common), per-frame compute times
                             (<method>_timing) and run logs, all 53 videos
    tune/                    OR-PCA and incPCP on the development split for every lambda of
                             the declared grid (J03 amendments 3-4), masks and cm.csv
    incpcp_validation/       incPCP on full-resolution highway for each lambda (validation)
    timing_idle_baselines/   MATLAB per-frame times on the idle machine (J6)
    *.log                    console logs of the runs
  models/yolov10s/           the verifier: onnx-community/yolov10s @ 7485ebdc9f6c (model.onnx,
                             config.json, expected.txt with the SHA-256), AGPL-3.0
  baselines/                 not in the archive: fetch with  bash third_party/fetch_baselines.sh
```

Held-out (2014) runs and the front-end grid kept only their confusion matrices
(`experiments/results/heldout/raw.csv`, `experiments/results/j2/`), as declared in their
protocols; their masks were deleted after scoring and are not part of the archive.

Terms: the CDnet 2014 frames and ground truth belong to the dataset's owners (cite Wang et
al., CVPRW 2014, and follow changedetection.net's terms before redistributing them); the
YOLOv10s weights are AGPL-3.0; everything we produced (runs, baselines' outputs, tuning,
timings) is released with this repository under Apache-2.0. See `../THIRD_PARTY.md`.
