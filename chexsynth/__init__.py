"""
CheXsynth - Synthetic Chest X-ray Generation from 3D CT Volumes

A Python package for generating synthetic chest radiographs from 3D CT volumes
with projected segmentation labels using TotalSegmentator and DiffDRR for fast projection.

Key components:
- segmentation: Complete anatomical structure segmentation pipeline
- projection: Fast GPU-accelerated CT-to-X-ray projection
"""

__version__ = "0.1.0"
__author__ = "Sergios Gatidis"
__email__ = "sgatidis@stanford.edu"

# Import main modules
from . import segmentation
from . import projection

__all__ = ["segmentation", "projection"]