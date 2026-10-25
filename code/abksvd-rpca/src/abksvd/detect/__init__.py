"""Statistical detection on the background residual."""
from .cfar import ca_cfar
from .components import Blobs, blob_stats, dilate, label, majority
from .detector import DetectorConfig, MotionDetector, MotionResult

__all__ = ["Blobs", "DetectorConfig", "MotionDetector", "MotionResult", "blob_stats", "ca_cfar",
           "dilate", "label", "majority"]
