"""
Segmentation utilities using TotalSegmentator
"""

from .totalsegmentator import TotalSegmentatorWrapper
from .mask_utils import process_masks, generate_target_structures

__all__ = ["TotalSegmentatorWrapper", "process_masks", "generate_target_structures"]