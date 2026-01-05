"""
CheXsynth - Synthetic Chest X-ray Generation from 3D CT Volumes

A Python package for generating synthetic chest radiographs from 3D CT volumes
with projected segmentation labels using TotalSegmentator and DiffDRR for fast projection.

Key components:
- segmentation: Complete anatomical structure segmentation pipeline
- projection: Fast GPU-accelerated CT-to-X-ray projection
- processing: Medical imaging utilities (placeholder)
- utils: Helper functions and utilities
- visualization: Analysis and plotting tools (placeholder)
"""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

# Import main modules
from . import segmentation
from . import projection
from . import processing
from . import utils
from . import visualization

__all__ = ["segmentation", "projection", "processing", "utils", "visualization"]