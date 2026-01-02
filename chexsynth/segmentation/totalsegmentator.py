"""
TotalSegmentator wrapper for anatomical structure segmentation.

This module provides a clean interface to TotalSegmentator with improved
error handling, progress tracking, and result management.
"""

import os
import logging
from typing import Optional, List, Dict, Any, Union
from pathlib import Path

try:
    from totalsegmentator.python_api import totalsegmentator
    TOTALSEGMENTATOR_AVAILABLE = True
except ImportError:
    TOTALSEGMENTATOR_AVAILABLE = False
    logging.warning("TotalSegmentator not available. Install with: pip install TotalSegmentator")


class TotalSegmentatorWrapper:
    """
    Wrapper for TotalSegmentator with enhanced functionality and error handling.
    
    Provides methods for single and batch segmentation with configurable tasks,
    device selection, and result validation.
    """
    
    # Default task configurations
    DEFAULT_TASKS = [
        "total", "body", "vertebrae_body", "tissue_types", 
        "heartchambers_highres", "lung_vessels", "lung_nodules"
    ]
    
    AVAILABLE_TASKS = [
        "total", "body", "cerebral_bleed", "hip_implant", "coronary_arteries",
        "body", "lung_vessels", "covid", "cerebral_bleed", "hip_implant",
        "coronary_arteries", "pleural_pericard_effusion", "head", "aortic_branches",
        "heartchambers_highres", "appendicular_bones", "tissue_types", "heartchambers_test",
        "liver_vessels", "bones_extremities", "ribs", "vertebrae_body", 
        "lung_nodules", "bones_tissue", "kidney_cyst", "brain_structures",
        "heart_structures", "aortic_branches_test", "face"
    ]
    
    def __init__(self,
                 device: str = "auto",
                 fast: bool = True,
                 roi_subset: Optional[List[str]] = None,
                 multilabel: bool = True,
                 verbose: bool = True):
        """
        Initialize TotalSegmentator wrapper.
        
        Args:
            device: Device to use ("cpu", "gpu", or "auto")
            fast: Use fast processing mode
            roi_subset: Subset of ROIs to segment (None for all)
            multilabel: Output multilabel segmentation
            verbose: Enable verbose logging
        """
        if not TOTALSEGMENTATOR_AVAILABLE:
            raise ImportError("TotalSegmentator is required. Install with: pip install TotalSegmentator")
        
        self.device = self._resolve_device(device)
        self.fast = fast
        self.roi_subset = roi_subset
        self.multilabel = multilabel
        self.verbose = verbose
        self.logger = logging.getLogger(__name__)
        
    def _resolve_device(self, device: str) -> str:
        """Resolve device string to valid TotalSegmentator device."""
        if device == "auto":
            try:
                import torch
                return "gpu" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device
    
    def segment_file(self,
                    input_file: Union[str, Path],
                    output_dir: Union[str, Path],
                    task: str = "total",
                    **kwargs) -> Dict[str, Any]:
        """
        Segment a single NIfTI file using TotalSegmentator.
        
        Args:
            input_file: Path to input NIfTI file
            output_dir: Directory for segmentation outputs
            task: Segmentation task to run
            **kwargs: Additional arguments for TotalSegmentator
            
        Returns:
            Dict containing segmentation results and metadata
            
        Raises:
            FileNotFoundError: If input file doesn't exist
            ValueError: If task is invalid or segmentation fails
        """
        input_file = Path(input_file)
        output_dir = Path(output_dir)
        
        # Validate inputs
        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")
        
        if task not in self.AVAILABLE_TASKS:
            self.logger.warning(f"Unknown task '{task}'. Available tasks: {self.AVAILABLE_TASKS}")
        
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Prepare arguments for TotalSegmentator
        ts_kwargs = {
            'input': str(input_file),
            'output': str(output_dir),
            'task': task,
            'fast': self.fast,
            'device': self.device,
            'roi_subset': self.roi_subset,
            'ml': self.multilabel,
            'verbose': self.verbose,
            **kwargs
        }
        
        try:
            self.logger.info(f"Starting segmentation: {input_file} -> {output_dir} (task: {task})")
            
            # Run TotalSegmentator
            totalsegmentator(**ts_kwargs)
            
            # Validate outputs
            output_files = self._find_output_files(output_dir)
            
            if not output_files:
                raise ValueError("No segmentation outputs found")
            
            self.logger.info(f"Segmentation completed: {len(output_files)} masks generated")
            
            return {
                'status': 'success',
                'input_file': str(input_file),
                'output_dir': str(output_dir),
                'task': task,
                'output_files': output_files,
                'device_used': self.device,
                'n_masks': len(output_files)
            }
            
        except Exception as e:
            self.logger.error(f"Segmentation failed for {input_file}: {str(e)}")
            raise ValueError(f"TotalSegmentator failed: {str(e)}")
    
    def segment_multiple_tasks(self,
                              input_file: Union[str, Path],
                              output_dir: Union[str, Path],
                              tasks: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
        """
        Run multiple segmentation tasks on the same input file.
        
        Args:
            input_file: Path to input NIfTI file
            output_dir: Base directory for segmentation outputs
            tasks: List of tasks to run (uses DEFAULT_TASKS if None)
            
        Returns:
            Dict mapping task names to segmentation results
        """
        if tasks is None:
            tasks = self.DEFAULT_TASKS.copy()
        
        results = {}
        base_output_dir = Path(output_dir)
        
        for task in tasks:
            task_output_dir = base_output_dir / task
            
            try:
                result = self.segment_file(input_file, task_output_dir, task)
                results[task] = result
                
            except Exception as e:
                self.logger.error(f"Task '{task}' failed: {str(e)}")
                results[task] = {
                    'status': 'error',
                    'input_file': str(input_file),
                    'output_dir': str(task_output_dir),
                    'task': task,
                    'error': str(e)
                }
        
        return results
    
    def _find_output_files(self, output_dir: Path) -> List[str]:
        """Find all segmentation mask files in output directory."""
        if not output_dir.exists():
            return []
        
        mask_files = []
        for file_path in output_dir.rglob("*.nii.gz"):
            mask_files.append(str(file_path.relative_to(output_dir)))
        
        return sorted(mask_files)
    
    def list_available_tasks(self) -> List[str]:
        """Return list of available TotalSegmentator tasks."""
        return self.AVAILABLE_TASKS.copy()
    
    def validate_roi_subset(self, roi_subset: List[str]) -> bool:
        """
        Validate that ROI subset contains valid anatomical structure names.
        
        Args:
            roi_subset: List of ROI names to validate
            
        Returns:
            True if all ROIs are valid (basic validation)
        """
        # This is a basic validation - TotalSegmentator will provide
        # more detailed validation during execution
        if not isinstance(roi_subset, (list, tuple)):
            return False
        
        return all(isinstance(roi, str) for roi in roi_subset)


def segment_nifti_file(nifti_file: Union[str, Path],
                      output_dir: Union[str, Path],
                      tasks: Optional[List[str]] = None,
                      device: str = "auto",
                      fast: bool = True) -> Dict[str, Any]:
    """
    Simple function to segment a NIfTI file (backward compatibility).
    
    Args:
        nifti_file: Path to input NIfTI file
        output_dir: Directory for segmentation outputs
        tasks: List of tasks to run
        device: Device to use for segmentation
        fast: Use fast processing mode
        
    Returns:
        Dict containing segmentation results
    """
    wrapper = TotalSegmentatorWrapper(device=device, fast=fast)
    
    if tasks is None:
        tasks = ["total"]
    
    if len(tasks) == 1:
        return wrapper.segment_file(nifti_file, output_dir, tasks[0])
    else:
        return wrapper.segment_multiple_tasks(nifti_file, output_dir, tasks)