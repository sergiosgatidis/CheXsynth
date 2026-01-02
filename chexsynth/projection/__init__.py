"""
Medical image projection module for CheXsynth.

This module provides fast GPU-accelerated projection of 3D CT volumes and
segmentation masks to generate digitally reconstructed radiographs (DRRs)
using the DiffDRR library.

Key Components:
- FastProjector: GPU-accelerated volume projection using DiffDRR
- ProjectionPipeline: High-level pipeline for CT + mask projection
- Standard viewing angles: PA, AP, LR, RL

Example usage:
    from chexsynth.projection import ProjectionPipeline
    
    pipeline = ProjectionPipeline()
    results = pipeline.project_case(
        ct_file="cropped_ct.nii.gz",
        masks_dir="target_structures/",
        output_dir="projections/PA/",
        view="PA"
    )
"""

# Import main components with graceful fallback
try:
    from .fast_projector import FastProjector, normalize_to_uint8
    from .pipeline import ProjectionPipeline, project_case_simple
    PROJECTION_AVAILABLE = True
    
    __all__ = ["FastProjector", "normalize_to_uint8", "ProjectionPipeline", "project_case_simple"]
except ImportError as e:
    PROJECTION_AVAILABLE = False
    import warnings
    warnings.warn(f"Projection capabilities not available due to missing dependencies: {e}")
    
    # Create placeholder classes to avoid import errors
    class FastProjector:
        def __init__(self, *args, **kwargs):
            raise ImportError("DiffDRR not available. Install with: pip install diffdrr")
    
    def normalize_to_uint8(*args, **kwargs):
        raise ImportError("DiffDRR not available. Install with: pip install diffdrr")
        
    class ProjectionPipeline:
        def __init__(self, *args, **kwargs):
            raise ImportError("DiffDRR not available. Install with: pip install diffdrr")
    
    def project_case_simple(*args, **kwargs):
        raise ImportError("DiffDRR not available. Install with: pip install diffdrr")
    
    __all__ = ["FastProjector", "normalize_to_uint8", "ProjectionPipeline", "project_case_simple"]

# Version info
__version__ = "1.0.0"

# Main projection interface
__all__ = [
    # Main components
    "FastProjector",
    "ProjectionPipeline",
    
    # Utility functions
    "normalize_to_uint8",
    "project_case_simple",
    
    # Version
    "__version__",
]