"""
CheXsynth - Synthetic Chest X-ray Generation from 3D CT Volumes

A Python package for generating synthetic chest radiographs from 3D CT volumes
with projected segmentation labels using TotalSegmentator and CT-to-X-ray projection.
"""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

# Import modules
from . import processing
from . import projection
from . import segmentation
from . import utils
from . import visualization

__all__ = ["processing", "projection", "segmentation", "utils", "visualization"]