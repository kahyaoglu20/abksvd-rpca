"""Built-in model backends; importing registers them."""
from .onnx import OnnxDetector
from .simulated import SimulatedDetector

__all__ = ["OnnxDetector", "SimulatedDetector"]
