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
from .pipeline import SegmentationPipeline, process_case
from .dicom_converter import DicomConverter, convert_dicom_folder_to_nifti
from .totalsegmentator import TotalSegmentatorWrapper, segment_nifti_file
from .mask_operations import MaskOperator, combine_masks, compute_mask_overlap, compute_mask_difference
from .crop_utils import VolumeCropper, crop_and_save_ct_and_masks
from .target_structures import TargetStructureGenerator, generate_target_structures

# Version info
__version__ = "1.0.0"

# Main pipeline interface
__all__ = [
    # Main pipeline
    "SegmentationPipeline",
    "process_case",
    
    # Individual components
    "DicomConverter",
    "TotalSegmentatorWrapper", 
    "MaskOperator",
    "VolumeCropper",
    "TargetStructureGenerator",
    
    # Convenience functions (backward compatibility)
    "convert_dicom_folder_to_nifti",
    "segment_nifti_file",
    "combine_masks",
    "compute_mask_overlap",
    "compute_mask_difference",
    "crop_and_save_ct_and_masks",
    "generate_target_structures",
]
from .mask_utils import process_masks, generate_target_structures

__all__ = ["TotalSegmentatorWrapper", "process_masks", "generate_target_structures"]