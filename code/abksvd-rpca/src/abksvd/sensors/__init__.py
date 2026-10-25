"""Sensors: sources produce frames, modalities turn frames into signal images.

Importing this package registers the built-in sources and modalities.
"""
from . import files, modalities, synthetic  # noqa: F401  (registration side effects)
from .base import Modality, Source, SourceInfo, stretch_to_uint8
from .modalities import CameraModality, LidarBEVModality, RadarModality, ThermalModality
from .synthetic import SyntheticCamera, SyntheticLidar, SyntheticRadar

__all__ = [
    "CameraModality", "LidarBEVModality", "Modality", "RadarModality", "Source", "SourceInfo",
    "SyntheticCamera", "SyntheticLidar", "SyntheticRadar", "ThermalModality", "stretch_to_uint8",
]
