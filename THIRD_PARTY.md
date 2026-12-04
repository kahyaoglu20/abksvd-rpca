# Third-party components

This repository's own code and text are licensed under Apache-2.0 (`LICENSE`). The components
below belong to their authors and keep their own terms. None of them is needed to read the
papers or to regenerate their numbers from the stored results; they are needed only to rerun
the corresponding experiments.

| Component | Used for | Source and version | Licence / terms | In this repository? |
|---|---|---|---|---|
| CDnet 2014 dataset (Wang et al., CVPRW 2014) | all real-data experiments | changedetection.net; 53 videos, per-category archives, integrity-checked | terms of the dataset owners; cite the CDnet 2014 paper | no: in the data archive (`data/cdnet2014/dataset`), or download it from changedetection.net |
| YOLOv10s, ONNX export | semantic verifier (V1–V3) | onnx-community/yolov10s @ `7485ebdc9f6c`, `model.onnx` SHA-256 `e2df1b4f5190e1ab4b7305181b2a80eb84ed7cc36d11aee0318781e91b0ad0b8` | AGPL-3.0 | no: in the data archive (`data/models/yolov10s`) |
| Semantic segmentation network, ResNet-50 dilated + PPM, trained on ADE20K (Zhou et al., CVPR 2017) | semantic baseline (E19) | github.com/CSAILVision/semantic-segmentation-pytorch, `ade20k-resnet50dilated-ppm_deepsup`, epoch 20; SHA-256 encoder `d7dcb0234a2c1fd23d490d48c2c2fc5c39dc2b0ce39085b2f6f7e867fdd5d304`, decoder `65679b087d78f8da515a30f92443c6f5a4b336f0fd17f082b2a96e14485f5d14` | BSD-3-Clause | no: download from the project's site into `data/models/csail_ppm` |
| LRSLibrary (GRASTA `grasta_stream`, OR-PCA/STOC-RPCA core) | baselines GRASTA, OR-PCA | github.com/andrewssobral/lrslibrary @ `07cb09d` | per algorithm, set by the original authors | no: `third_party/fetch_baselines.sh` |
| NORST (incl. YALL1 v1.4) | baseline NORST | github.com/praneethmurthy/NORST @ `8d4404e` | MIT | no: fetch script; YALL1 compatibility patch `third_party/yall1_r2024a.patch` |
| ReProCS (incl. PROPACK) | NORST initialisation (`ncrpca`, `lansvd`) | github.com/praneethmurthy/ReProCS @ `c8b6218` | MIT | no: fetch script |
| Incremental PCP (Rodríguez & Wohlberg, JMIV 2016) | baseline incPCP | **our re-implementation** of Algorithm 2 in `experiments/baselines/run_baseline.m`, from the authors' preprint (brendt.wohlberg.net/publications/pdf/rodriguez-2015-incremental.pdf, SHA-256 `c7841a64c411db8d163e950b4818f79630a42c29b02e6a2f020b9cc08ca3b1ad`) | our code (Apache-2.0); the paper's method belongs to its authors | yes (code only; the preprint is not redistributed) |
| Official CDnet evaluation code (MatlabCode2014) | validation of our evaluator (V01, `experiments/validate_cdnet_matlab.m`) | changedetection.net, "MatlabCode2014.zip" | terms of the dataset owners | no: download from changedetection.net |
| Official CDnet results of other methods | context in the papers (IOM F of GMM, pROST, SuBSENSE, PAWCS) | changedetection.net, accessed 23 October 2026 | quoted with attribution | numbers only |

Python dependencies (NumPy, SciPy, Pillow, Matplotlib, ONNX Runtime, pytest) are installed from
PyPI under their own licences; see `code/abksvd-rpca/pyproject.toml`.
