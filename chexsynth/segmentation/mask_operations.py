"""
Mask operation utilities for medical image segmentation.

This module provides functions for combining, intersecting, and manipulating
segmentation masks in NIfTI format with proper error handling and validation.
"""

import os
import logging
from typing import List, Union, Optional, Tuple, Dict, Any
from pathlib import Path

try:
    import numpy as np
    import nibabel as nib
    DEPENDENCIES_AVAILABLE = True
except ImportError:
    DEPENDENCIES_AVAILABLE = False
    logging.warning("Required dependencies not available. Install with: pip install numpy nibabel")


class MaskOperator:
    """
    Handles various mask operations for segmentation data.
    
    Provides methods for combining masks, computing overlaps, differences,
    and other boolean operations on medical image segmentation masks.
    """
    
    def __init__(self, validate_shapes: bool = True, dtype: str = 'uint8'):
        """
        Initialize mask operator.
        
        Args:
            validate_shapes: Validate that mask shapes match
            dtype: Output data type for masks
        """
        if not DEPENDENCIES_AVAILABLE:
            raise ImportError("numpy and nibabel are required for mask operations")
        
        self.validate_shapes = validate_shapes
        self.dtype = dtype
        self.logger = logging.getLogger(__name__)
    
    def combine_masks(self,
                     mask_file_paths: List[Union[str, Path]],
                     output_file: Union[str, Path],
                     operation: str = 'union',
                     threshold: float = 0.5) -> Dict[str, Any]:
        """
        Combine multiple segmentation masks into a single mask.
        
        Args:
            mask_file_paths: List of paths to mask NIfTI files
            output_file: Path for combined output mask
            operation: Type of combination ('union', 'intersection', 'majority')
            threshold: Threshold for binarization (default: 0.5)
            
        Returns:
            Dict containing operation results and metadata
            
        Raises:
            ValueError: If no input files or invalid operation
            FileNotFoundError: If mask files don't exist
        """
        if not mask_file_paths:
            raise ValueError("mask_file_paths list is empty")
        
        if operation not in ['union', 'intersection', 'majority']:
            raise ValueError(f"Invalid operation: {operation}. Must be 'union', 'intersection', or 'majority'")
        
        # Validate input files
        mask_paths = [Path(p) for p in mask_file_paths]
        for path in mask_paths:
            if not path.exists():
                raise FileNotFoundError(f"Mask file not found: {path}")
        
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            self.logger.info(f"Combining {len(mask_paths)} masks using {operation} operation")
            
            # Load first mask to initialize
            first_img = nib.load(str(mask_paths[0]))
            first_data = first_img.get_fdata()
            first_binary = (first_data > threshold).astype(self.dtype)
            
            if operation == 'union':
                combined = first_binary.copy()
            elif operation == 'intersection':
                combined = first_binary.copy()
            elif operation == 'majority':
                # For majority voting, we'll accumulate counts
                vote_count = first_binary.astype(np.float32)
            
            # Process remaining masks
            for i, mask_path in enumerate(mask_paths[1:], 1):
                img = nib.load(str(mask_path))
                data = img.get_fdata()
                binary_data = (data > threshold).astype(self.dtype)
                
                if self.validate_shapes and binary_data.shape != first_binary.shape:
                    raise ValueError(f"Shape mismatch: {binary_data.shape} vs {first_binary.shape} for {mask_path}")
                
                if operation == 'union':
                    combined = np.logical_or(combined, binary_data).astype(self.dtype)
                elif operation == 'intersection':
                    combined = np.logical_and(combined, binary_data).astype(self.dtype)
                elif operation == 'majority':
                    vote_count += binary_data.astype(np.float32)
                    
                self.logger.debug(f"Processed mask {i+1}/{len(mask_paths)}: {mask_path.name}")
            
            # Finalize majority voting
            if operation == 'majority':
                majority_threshold = len(mask_paths) / 2.0
                combined = (vote_count > majority_threshold).astype(self.dtype)
            
            # Save combined mask
            out_img = nib.Nifti1Image(combined, first_img.affine, first_img.header)
            nib.save(out_img, str(output_file))
            
            # Compute statistics
            n_voxels = np.prod(combined.shape)
            n_foreground = np.sum(combined > 0)
            fill_ratio = n_foreground / n_voxels if n_voxels > 0 else 0
            
            self.logger.info(f"Combined mask saved: {output_file}")
            self.logger.info(f"Foreground voxels: {n_foreground}/{n_voxels} ({fill_ratio:.2%})")
            
            return {
                'status': 'success',
                'output_file': str(output_file),
                'operation': operation,
                'n_input_masks': len(mask_paths),
                'output_shape': combined.shape,
                'n_foreground_voxels': int(n_foreground),
                'fill_ratio': float(fill_ratio)
            }
            
        except Exception as e:
            self.logger.error(f"Failed to combine masks: {str(e)}")
            raise ValueError(f"Mask combination failed: {str(e)}")
    
    def compute_mask_overlap(self,
                            mask_file1: Union[str, Path],
                            mask_file2: Union[str, Path],
                            output_file: Union[str, Path],
                            threshold: float = 0.5) -> Dict[str, Any]:
        """
        Compute intersection (overlap) of two binary masks.
        
        Args:
            mask_file1: Path to first mask
            mask_file2: Path to second mask
            output_file: Path for overlap output
            threshold: Threshold for binarization
            
        Returns:
            Dict containing overlap statistics and metadata
        """
        return self._binary_operation(
            mask_file1, mask_file2, output_file,
            operation='intersection',
            threshold=threshold
        )
    
    def compute_mask_difference(self,
                               mask_file1: Union[str, Path],
                               mask_file2: Union[str, Path],
                               output_file: Union[str, Path],
                               threshold: float = 0.5) -> Dict[str, Any]:
        """
        Compute difference (mask1 - mask2) of two binary masks.
        
        Args:
            mask_file1: Path to first mask (minuend)
            mask_file2: Path to second mask (subtrahend)
            output_file: Path for difference output
            threshold: Threshold for binarization
            
        Returns:
            Dict containing difference statistics and metadata
        """
        return self._binary_operation(
            mask_file1, mask_file2, output_file,
            operation='difference',
            threshold=threshold
        )
    
    def compute_mask_union(self,
                          mask_file1: Union[str, Path],
                          mask_file2: Union[str, Path],
                          output_file: Union[str, Path],
                          threshold: float = 0.5) -> Dict[str, Any]:
        """
        Compute union of two binary masks.
        
        Args:
            mask_file1: Path to first mask
            mask_file2: Path to second mask
            output_file: Path for union output
            threshold: Threshold for binarization
            
        Returns:
            Dict containing union statistics and metadata
        """
        return self._binary_operation(
            mask_file1, mask_file2, output_file,
            operation='union',
            threshold=threshold
        )
    
    def _binary_operation(self,
                         mask_file1: Union[str, Path],
                         mask_file2: Union[str, Path],
                         output_file: Union[str, Path],
                         operation: str,
                         threshold: float = 0.5) -> Dict[str, Any]:
        """
        Perform binary operation between two masks.
        
        Args:
            mask_file1: Path to first mask
            mask_file2: Path to second mask
            output_file: Path for output
            operation: Binary operation ('intersection', 'union', 'difference')
            threshold: Threshold for binarization
            
        Returns:
            Dict containing operation results and metadata
        """
        mask_file1 = Path(mask_file1)
        mask_file2 = Path(mask_file2)
        output_file = Path(output_file)
        
        # Validate inputs
        if not mask_file1.exists():
            raise FileNotFoundError(f"Mask file not found: {mask_file1}")
        if not mask_file2.exists():
            raise FileNotFoundError(f"Mask file not found: {mask_file2}")
        
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            # Load masks
            img1 = nib.load(str(mask_file1))
            img2 = nib.load(str(mask_file2))
            data1 = (img1.get_fdata() > threshold).astype(bool)
            data2 = (img2.get_fdata() > threshold).astype(bool)
            
            # Validate shapes
            if self.validate_shapes and data1.shape != data2.shape:
                raise ValueError(f"Mask shapes differ: {data1.shape} vs {data2.shape}")
            
            # Perform operation
            if operation == 'intersection':
                result = np.logical_and(data1, data2)
            elif operation == 'union':
                result = np.logical_or(data1, data2)
            elif operation == 'difference':
                result = np.logical_and(data1, np.logical_not(data2))
            else:
                raise ValueError(f"Unknown operation: {operation}")
            
            # Convert to specified dtype
            result = result.astype(self.dtype)
            
            # Save result
            out_img = nib.Nifti1Image(result, img1.affine, img1.header)
            nib.save(out_img, str(output_file))
            
            # Compute statistics
            n_voxels = np.prod(result.shape)
            n_foreground = np.sum(result > 0)
            n_foreground1 = np.sum(data1)
            n_foreground2 = np.sum(data2)
            
            self.logger.info(f"{operation.capitalize()} completed: {output_file}")
            self.logger.debug(f"Input 1: {n_foreground1} voxels, Input 2: {n_foreground2} voxels, Result: {n_foreground} voxels")
            
            return {
                'status': 'success',
                'operation': operation,
                'mask_file1': str(mask_file1),
                'mask_file2': str(mask_file2),
                'output_file': str(output_file),
                'input1_voxels': int(n_foreground1),
                'input2_voxels': int(n_foreground2),
                'result_voxels': int(n_foreground),
                'total_voxels': int(n_voxels)
            }
            
        except Exception as e:
            self.logger.error(f"Binary operation {operation} failed: {str(e)}")
            raise ValueError(f"Mask {operation} failed: {str(e)}")


# Convenience functions for backward compatibility
def combine_masks(mask_file_paths: List[Union[str, Path]],
                 output_file: Union[str, Path],
                 operation: str = 'union') -> None:
    """
    Simple function to combine masks (backward compatibility).
    
    Args:
        mask_file_paths: List of paths to mask files
        output_file: Output path for combined mask
        operation: Combination operation ('union', 'intersection', 'majority')
    """
    operator = MaskOperator()
    operator.combine_masks(mask_file_paths, output_file, operation)


def compute_mask_overlap(mask_file1: Union[str, Path],
                        mask_file2: Union[str, Path],
                        output_file: Union[str, Path]) -> None:
    """
    Simple function to compute mask overlap (backward compatibility).
    
    Args:
        mask_file1: Path to first mask
        mask_file2: Path to second mask
        output_file: Output path for overlap mask
    """
    operator = MaskOperator()
    operator.compute_mask_overlap(mask_file1, mask_file2, output_file)


def compute_mask_difference(mask_file1: Union[str, Path],
                           mask_file2: Union[str, Path],
                           output_file: Union[str, Path]) -> None:
    """
    Simple function to compute mask difference (backward compatibility).
    
    Args:
        mask_file1: Path to first mask (minuend)
        mask_file2: Path to second mask (subtrahend)
        output_file: Output path for difference mask
    """
    operator = MaskOperator()
    operator.compute_mask_difference(mask_file1, mask_file2, output_file)