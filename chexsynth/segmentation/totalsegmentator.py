"""
TotalSegmentator wrapper for anatomical structure segmentation.

This module provides a clean interface to TotalSegmentator with improved
error handling, progress tracking, and result management.
"""

import os
import subprocess
import logging
from typing import Optional, List, Dict, Any, Union
from pathlib import Path
import shutil

# Check if TotalSegmentator command is available
TOTALSEGMENTATOR_AVAILABLE = shutil.which("TotalSegmentator") is not None

if not TOTALSEGMENTATOR_AVAILABLE:
    logging.warning("TotalSegmentator command not found. Make sure it's installed and in PATH.")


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
    
    # Tasks that don't work with fast mode
    SLOW_MODE_TASKS = [
        "vertebrae_body", "tissue_types", "heartchambers_highres", 
        "lung_vessels", "lung_nodules"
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
                 device: str = "cpu",  # Default to CPU to avoid CUDA memory issues
                 fast: bool = True,
                 roi_subset: Optional[List[str]] = None,
                 multilabel: bool = False,  # Changed from True to False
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
        Segment a single NIfTI file using TotalSegmentator command-line tool.
        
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
        
        try:
            self.logger.info(f"Starting segmentation: {input_file} -> {output_dir} (task: {task})")
            
            # Build TotalSegmentator command
            cmd = ["TotalSegmentator", "-i", str(input_file), "-o", str(output_dir)]
            
            # Add task
            if task != "total":
                cmd.extend(["-ta", task])
            
            # Add fast mode (disable for incompatible tasks)
            if self.fast and task not in self.SLOW_MODE_TASKS:
                cmd.append("-f")
            
            # Add device
            if self.device != "auto":
                cmd.extend(["-d", self.device])
            
            # Add multilabel
            if self.multilabel:
                cmd.append("-ml")
            
            # Add quiet mode (opposite of verbose)
            if not self.verbose:
                cmd.append("-q")
            
            # Add ROI subset if specified
            if self.roi_subset:
                cmd.extend(["-rs"] + self.roi_subset)
            
            self.logger.info(f"Running command: {' '.join(cmd)}")
            
            # Run TotalSegmentator command
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True, 
                check=True
            )
            
            if result.returncode != 0:
                raise subprocess.CalledProcessError(result.returncode, cmd, result.stdout, result.stderr)
            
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
                'n_masks': len(output_files),
                'stdout': result.stdout,
                'stderr': result.stderr
            }
            
        except subprocess.CalledProcessError as e:
            error_msg = f"TotalSegmentator command failed (exit code {e.returncode}):\n{e.stderr}"
            self.logger.error(f"Segmentation failed for {input_file}: {error_msg}")
            raise ValueError(error_msg)
        except Exception as e:
            self.logger.error(f"Segmentation failed for {input_file}: {str(e)}")
            raise ValueError(f"TotalSegmentator failed: {str(e)}")
    
    def segment_multiple_tasks(self,
                              input_file: Union[str, Path],
                              output_dir: Union[str, Path],
                              tasks: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
        """
        Run multiple segmentation tasks on the same input file.
        All tasks output to the same directory (TotalSegmentator default behavior).
        
        Args:
            input_file: Path to input NIfTI file
            output_dir: Directory for segmentation outputs (single directory for all tasks)
            tasks: List of tasks to run (uses DEFAULT_TASKS if None)
            
        Returns:
            Dict mapping task names to segmentation results
        """
        if tasks is None:
            tasks = self.DEFAULT_TASKS.copy()
        
        results = {}
        output_dir = Path(output_dir)
        
        # Run each task separately to handle fast/slow mode differences
        # but all output to the same directory
        for task in tasks:
            try:
                result = self.segment_file(input_file, output_dir, task)
                results[task] = result
                
            except Exception as e:
                self.logger.error(f"Task '{task}' failed: {str(e)}")
                results[task] = {
                    'status': 'error',
                    'input_file': str(input_file),
                    'output_dir': str(output_dir),
                    'task': task,
                    'error': str(e)
                }
        
        return results
    
    def _find_output_files(self, output_dir: Path) -> List[str]:
        """Find all segmentation mask files in output directory."""
        if not output_dir.exists():
            return []
        
        mask_files = []
        # Look for both .nii.gz and .nii files
        for pattern in ["*.nii.gz", "*.nii"]:
            for file_path in output_dir.rglob(pattern):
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


