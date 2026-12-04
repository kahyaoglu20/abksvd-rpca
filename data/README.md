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
                             full_v1_feedback_*, abl_*, diag_oracle_protect); release 2.0.0
                             adds j11_V2log, j11_V5, j11_DONLY, j11_TP1..j11_TP60, j11_TPinf
                             and j11_OFFlog (development + IOM; the verifier and leverage logs
                             are in experiments/results/j11/)
    baselines/               GRASTA, NORST, OR-PCA, incPCP: native and common-rule masks
                             (<method>_native, <method>_common), per-frame compute times
                             (<method>_timing) and run logs, all 53 videos
    tune/                    OR-PCA and incPCP on the development split for every lambda of
                             the declared grid (J03 amendments 3-4), masks and cm.csv
    tune80k/<method>_lam<λ>/ release 2.0.0 (E14b): OR-PCA and incPCP on the development split
                             at <= 80 000 cells for every lambda of the grid, native masks
    baselines80k/            release 2.0.0 (E14b, E14c): GRASTA (grasta_native), the selected
                             OR-PCA and incPCP (<method>_lam<λ>/<method>_native, IOM) and
                             NORST through the operator form of its CGLS step (norst_native,
                             norst_timing) at <= 80 000 cells, development + IOM only
    norst_op20k/             E14c check: NORST, operator form, 20 000 cells, IOM
    incpcp_validation/       incPCP on full-resolution highway for each lambda (validation)
    timing_idle_baselines/   MATLAB per-frame times on the idle machine (J6)
    *.log                    console logs of the runs
  lasiesta/                  release 2.0.0 (E15), LASIESTA (Cuevas et al., CVIU 2016; CC BY-SA 4.0):
    rar/                     the downloaded archives and their SHA-256 sums
    raw/                     the archives unpacked (BMP frames, colour labels, XML)
    dataset/<code>/<seq>/    the 20 static-camera sequences in the CDnet layout
                             (experiments/j12_prepare.py lasiesta), with static/ labels and
                             static_periods.json
    runs/j11_<variant>/      masks of our five variants
    baselines/20000|80000/   the four baselines (native masks, timing, logs);
                             80000post/ with the 5x5 majority filter
  sbmrgbd/                   release 2.0.0 (E16), SBM-RGBD (Camplani et al., ICIAP Workshops 2017):
    zip/                     the downloaded archives (and SHA256SUMS.txt)
    raw/, raw2/              IntermittentMotion; the six other categories (update archives
                             applied, J12 §4 amendment 1)
    dataset/, dataset2/      the same in the CDnet layout, RGB only, unlabelled frames = 170
    runs/, runs2/            masks of our five variants
    baselines/, baselines2/  the four baselines, as for LASIESTA
  models/yolov10s/           the verifier: onnx-community/yolov10s @ 7485ebdc9f6c (model.onnx,
                             config.json, expected.txt with the SHA-256), AGPL-3.0
  models/csail_ppm/          release 2.2.0 (E19): the segmentation network of the semantic baseline (see THIRD_PARTY.md)
  baselines/                 not in the archive: fetch with  bash third_party/fetch_baselines.sh
```

Held-out (2014) runs and the front-end grid kept only their confusion matrices
(`experiments/results/heldout/raw.csv`, `experiments/results/j2/`), as declared in their
protocols; their masks were deleted after scoring and are not part of the archive.

Terms: the CDnet 2014 frames and ground truth belong to the dataset's owners (cite Wang et
al., CVPRW 2014, and follow changedetection.net's terms before redistributing them); LASIESTA
is CC BY-SA 4.0 (cite Cuevas et al., CVIU 2016); SBM-RGBD keeps its owners' terms (cite
Camplani et al., 2017; rgbd2017.na.icar.cnr.it); the
YOLOv10s weights are AGPL-3.0; everything we produced (runs, baselines' outputs, tuning,
timings) is released with this repository under Apache-2.0. See `../THIRD_PARTY.md`.
