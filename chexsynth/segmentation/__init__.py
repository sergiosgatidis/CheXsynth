"""
Medical image segmentation module for CheXsynth.

This module provides a complete pipeline for anatomical structure segmentation
including DICOM conversion, TotalSegmentator integration, mask processing,
and volume cropping operations.

Key Components:
- DicomConverter: DICOM to NIfTI conversion
- TotalSegmentatorWrapper: Anatomical segmentation 
- MaskOperator: Mask combination and boolean operations
- VolumeCropper: CT and mask cropping utilities
- TargetStructureGenerator: Post-processing for clinical structures
- SegmentationPipeline: Complete end-to-end pipeline

Example usage:
    from chexsynth.segmentation import SegmentationPipeline
    
    pipeline = SegmentationPipeline()
    results = pipeline.process_dicom_case(
        dicom_dir="path/to/dicom",
        output_dir="path/to/output"
    )
"""

# Import main components
from .pipeline import SegmentationPipeline
from .dicom_converter import DicomConverter
from .totalsegmentator import TotalSegmentatorWrapper
from .mask_operations import MaskOperator
from .crop_utils import VolumeCropper
from .target_structures import TargetStructureGenerator

# Version info
__version__ = "1.0.0"

# Main pipeline interface
__all__ = [
    # Main pipeline
    "SegmentationPipeline",
    
    # Individual components
    "DicomConverter",
    "TotalSegmentatorWrapper", 
    "MaskOperator",
    "VolumeCropper",
    "TargetStructureGenerator",
]

__all__ = ["TotalSegmentatorWrapper", "process_masks", "generate_target_structures"]