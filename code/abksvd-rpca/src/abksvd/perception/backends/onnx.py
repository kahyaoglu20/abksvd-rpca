"""ONNX Runtime detectors: one backend for every board.

ONNX Runtime runs the same exported file on CPU, CUDA, TensorRT (Jetson),
OpenVINO (Intel), CoreML (Apple) and several NPUs through *execution
providers*; the device profile chooses the order. Export your model once::

    yolo export model=yolo11n.pt format=onnx              # Ultralytics YOLO / YOLOE
    python -m rfdetr.export ...                           # RF-DETR (see its docs)

Output layouts understood (``decoder``):

``yolo``      ``(1, 4+C[+M], N)`` or transposed: centre-size boxes in input
              pixels followed by C class scores (mask coefficients ignored).
              Ultralytics v8/v11/YOLOE exports.
``yolo-nms``  ``(1, N, 6)``: ``x1, y1, x2, y2, score, class`` with NMS built in
              (end-to-end exports such as YOLOv10).
``detr``      boxes ``(1, N, 4)`` normalised centre-size + logits ``(1, N, C)``
              (RF-DETR, RT-DETR); sigmoid scores, no NMS needed.

Class names come from the model's own metadata when present (Ultralytics
writes them), else from ``labels``.
"""
from __future__ import annotations

import ast
import os
import time
from dataclasses import replace

import numpy as np

from ...imaging import letterbox, resize_bilinear
from ...registry import MODELS
from ...types import Detection, DetectionSource
from ..model import Crop, ModelCard, VisionModel, nms

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


@MODELS.register("onnx")
class OnnxDetector(VisionModel):
    def __init__(self, path: str, decoder: str = "yolo", input_size: int = 640, labels: list[str] | None = None,
                 score_threshold: float = 0.3, nms_iou: float = 0.5, providers: list[str] | None = None,
                 threads: int = 0, letterbox_input: bool | None = None, normalize: bool | None = None,
                 name: str | None = None, nominal_ms: float = 60.0) -> None:
        if decoder not in ("yolo", "yolo-nms", "detr"):
            raise ValueError("decoder must be 'yolo', 'yolo-nms' or 'detr'")
        self.path = path
        self.decoder = decoder
        self.size = int(input_size)
        self.score_threshold = float(score_threshold)
        self.nms_iou = float(nms_iou)
        self.providers = providers
        self.threads = int(threads)
        # YOLO family: letterbox, [0, 1] input. DETR family: plain resize, ImageNet normalisation.
        self.letterbox = (decoder != "detr") if letterbox_input is None else bool(letterbox_input)
        self.normalize = (decoder == "detr") if normalize is None else bool(normalize)
        self._labels = list(labels) if labels else None
        self._session = None
        self.card = ModelCard(name=name or os.path.splitext(os.path.basename(path))[0], input_size=self.size,
                              labels=tuple(labels) if labels else None, nominal_ms=float(nominal_ms),
                              backend="onnxruntime", batched=False)

    @classmethod
    def available(cls) -> tuple[bool, str]:
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            return False, "pip install onnxruntime (or onnxruntime-gpu / onnxruntime-openvino)"
        return True, ""

    # ------------------------------------------------------------------ setup

    def load(self) -> None:
        import onnxruntime as ort

        if not os.path.isfile(self.path):
            raise FileNotFoundError(f"ONNX model not found: {self.path}")
        opts = ort.SessionOptions()
        if self.threads:
            opts.intra_op_num_threads = self.threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        have = ort.get_available_providers()
        wanted = [p for p in (self.providers or have) if p in have] or ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(self.path, sess_options=opts, providers=wanted)
        self._input = self._session.get_inputs()[0].name
        meta = self._session.get_modelmeta().custom_metadata_map or {}
        if not self._labels and "names" in meta:
            try:
                names = ast.literal_eval(meta["names"])
                self._labels = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
            except (ValueError, SyntaxError):
                pass
        self.card = replace(self.card, labels=tuple(self._labels) if self._labels else None,
                            notes=f"providers: {', '.join(self._session.get_providers())}")

    def close(self) -> None:
        self._session = None

    # -------------------------------------------------------------- inference

    def infer(self, crops: list[Crop]) -> list[list[Detection]]:
        if self._session is None:
            self.load()
        return [self._infer_one(c.image) for c in crops]

    def preprocess(self, image: np.ndarray) -> tuple[np.ndarray, float, float, tuple[int, int]]:
        """HWC uint8 RGB → NCHW float32, plus the transform to undo on the boxes."""
        h, w = image.shape[:2]
        if self.letterbox:
            img, scale, pad = letterbox(image, self.size)
            sx = sy = scale
        else:
            img = resize_bilinear(image, (self.size, self.size))
            sx, sy, pad = self.size / w, self.size / h, (0, 0)
        x = img.astype(np.float32) * (1.0 / 255.0)
        if self.normalize:
            x = (x - np.array(_IMAGENET_MEAN, np.float32)) / np.array(_IMAGENET_STD, np.float32)
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), sx, sy, pad

    def _infer_one(self, image: np.ndarray) -> list[Detection]:
        tensor, sx, sy, (px, py) = self.preprocess(image)
        outputs = self._session.run(None, {self._input: tensor})
        boxes, scores, classes = self.decode(outputs)
        if boxes.size == 0:
            return []
        # Undo letterbox / resize: back to crop pixels.
        boxes = (boxes - np.array([px, py, px, py], np.float32)) / np.array([sx, sy, sx, sy], np.float32)
        h, w = image.shape[:2]
        boxes = np.clip(boxes, 0, [w, h, w, h])
        return [Detection(bbox=tuple(map(float, b)), score=float(s), source=DetectionSource.AI,
                          label=self._label(int(c)), label_score=float(s), model=self.card.name)
                for b, s, c in zip(boxes, scores, classes)]

    def decode(self, outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Raw network outputs → ``(xyxy boxes in input pixels, scores, class ids)``, thresholded and NMS-ed."""
        if self.decoder == "yolo":
            out = np.asarray(outputs[0])[0]
            n_known = len(self._labels) if self._labels else None
            channels = {4 + n_known, 4 + n_known + 32} if n_known else set()   # +32: segmentation heads
            if out.shape[0] in channels or (out.shape[1] not in channels and out.shape[0] < out.shape[1]):
                out = out.T                          # (4+C, N) → (N, 4+C)
            n_cls = n_known or out.shape[1] - 4
            if out.shape[0] == 0:
                return np.zeros((0, 4)), np.zeros(0), np.zeros(0, np.int64)
            cls_scores = out[:, 4:4 + n_cls]
            classes = np.argmax(cls_scores, axis=1)
            scores = cls_scores[np.arange(len(out)), classes]
            keep = scores >= self.score_threshold
            cx, cy, bw, bh = out[keep, :4].T
            boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
            scores, classes = scores[keep], classes[keep]
            # Class-aware NMS via the coordinate-offset trick.
            k = nms(boxes + classes[:, None] * 4096.0, scores, self.nms_iou)
            return boxes[k], scores[k], classes[k]
        if self.decoder == "yolo-nms":
            out = np.asarray(outputs[0])[0]
            keep = out[:, 4] >= self.score_threshold
            return out[keep, :4], out[keep, 4], out[keep, 5].astype(np.int64)
        boxes_n, logits = (np.asarray(o)[0] for o in outputs[:2])
        if boxes_n.shape[-1] != 4:                   # tolerate swapped output order
            boxes_n, logits = logits, boxes_n
        probs = 1.0 / (1.0 + np.exp(-logits))
        classes = np.argmax(probs, axis=1)
        scores = probs[np.arange(len(probs)), classes]
        keep = scores >= self.score_threshold
        cx, cy, bw, bh = (boxes_n[keep] * self.size).T
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        return boxes, scores[keep], classes[keep]

    def _label(self, cls: int) -> str:
        if self._labels and 0 <= cls < len(self._labels):
            return str(self._labels[cls])
        return f"class_{cls}"

    def benchmark(self, runs: int = 10) -> float:
        """Median latency (ms) of one inference on this device."""
        img = np.zeros((self.size, self.size, 3), np.uint8)
        self._infer_one(img)                          # warm-up (graph optimisation, EP init)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            self._infer_one(img)
            times.append((time.perf_counter() - t0) * 1e3)
        return float(np.median(times))
