"""Real-data sources: NumPy recordings, image folders, video files and live cameras.

Heavy libraries are optional and imported lazily; each source reports what
it is missing through ``available()`` so the CLI can list it honestly.
"""
from __future__ import annotations

import glob
import os

import numpy as np

from ..registry import SOURCES
from .base import Source, SourceInfo


@SOURCES.register("npy")
class NpySource(Source):
    """A ``T×H×W[×C]`` array (or ``T×…`` of anything a modality understands), memory-mapped."""

    def __init__(self, path: str, fps: float = 30.0, modality: str = "camera", loop: bool = False) -> None:
        super().__init__()
        self.data = np.load(path, mmap_mode="r")
        self.loop = bool(loop)
        self.info = SourceInfo(f"npy:{os.path.basename(path)}", modality, float(fps),
                               None if loop else len(self.data))

    def _read(self):
        i = self._index
        if i >= len(self.data):
            if not self.loop:
                return None
            i %= len(self.data)
        return np.asarray(self.data[i]), None, {}


@SOURCES.register("images")
class ImageFolderSource(Source):
    """Sorted image files (PNG/JPEG/TIFF via Pillow, ``.npy`` natively)."""

    def __init__(self, path: str, pattern: str = "*", fps: float = 30.0, modality: str = "camera") -> None:
        super().__init__()
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy"}
        self.files = sorted(f for f in glob.glob(os.path.join(path, pattern))
                            if os.path.splitext(f)[1].lower() in exts)
        if not self.files:
            raise FileNotFoundError(f"no images matching {pattern!r} in {path}")
        self.info = SourceInfo(f"images:{os.path.basename(os.path.normpath(path))}", modality,
                               float(fps), len(self.files))

    def _read(self):
        if self._index >= len(self.files):
            return None
        f = self.files[self._index]
        if f.lower().endswith(".npy"):
            return np.load(f), None, {"file": f}
        from PIL import Image  # optional dependency
        with Image.open(f) as im:
            return np.asarray(im), None, {"file": f}

    @classmethod
    def available(cls) -> tuple[bool, str]:
        try:
            import PIL  # noqa: F401
        except ImportError:
            return False, "pip install pillow (only .npy images readable without it)"
        return True, ""


@SOURCES.register("video")
class VideoSource(Source):
    """Video files, V4L2/USB cameras, CSI cameras via GStreamer, RTSP streams (OpenCV).

    ``uri`` is a file path, a device index (``"0"``) or a pipeline string,
    e.g. ``nvarguscamerasrc ! … ! appsink`` on Jetson.
    """

    def __init__(self, uri: str = "0", fps: float | None = None, width: int | None = None,
                 height: int | None = None, modality: str = "camera") -> None:
        super().__init__()
        import cv2  # optional dependency
        self._cv2 = cv2
        target = int(uri) if str(uri).isdigit() else uri
        backend = cv2.CAP_GSTREAMER if isinstance(target, str) and "!" in target else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(target, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video source {uri!r}")
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        live = isinstance(target, int) or str(uri).startswith(("rtsp://", "http://")) or "!" in str(uri)
        rate = fps or self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        count = None if live else int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        self.info = SourceInfo(f"video:{uri}", modality, float(rate), count, live=live)

    def _read(self):
        ok, bgr = self.cap.read()
        if not ok:
            return None
        ts = None if self.info.live else self.cap.get(self._cv2.CAP_PROP_POS_MSEC) / 1000.0
        return bgr[..., ::-1].copy(), ts, {}

    def close(self) -> None:
        super().close()
        self.cap.release()

    @classmethod
    def available(cls) -> tuple[bool, str]:
        try:
            import cv2  # noqa: F401
        except ImportError:
            return False, "pip install opencv-python-headless"
        return True, ""
