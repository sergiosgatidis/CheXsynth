"""
Cropping utilities for medical image volumes and segmentation masks.

This module provides functions for cropping CT volumes and associated masks
based on anatomical regions, with support for bounding box detection and
air value replacement.
"""

import logging
from typing import Union, Optional, Tuple, Dict, Any, List
from pathlib import Path

try:
    import numpy as np
    import nibabel as nib
    DEPENDENCIES_AVAILABLE = True
except ImportError:
    DEPENDENCIES_AVAILABLE = False
    logging.warning("Required dependencies not available. Install with: pip install numpy nibabel")


class VolumeCropper:
    """
    Handles cropping operations for medical image volumes and masks.
    
    Provides methods for automatic bounding box detection, cropping based on
    anatomical masks, and applying air values to exterior regions.
    """
    
    def __init__(self, 
                 air_value: float = -1024.0,
                 margin: int = 10,
                 validate_inputs: bool = True):
        """
        Initialize volume cropper.
        
        Args:
            air_value: HU value to use for air/background regions
            margin: Additional margin (in voxels) around bounding box
            validate_inputs: Validate input files and data
        """
        if not DEPENDENCIES_AVAILABLE:
            raise ImportError("numpy and nibabel are required for cropping operations")
        
        self.air_value = air_value
        self.margin = margin
        self.validate_inputs = validate_inputs
        self.logger = logging.getLogger(__name__)
    
    def find_body_bounding_box(self, 
                              body_mask_file: Union[str, Path],
                              margin: Optional[int] = None) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        """
        Find bounding box coordinates from body mask.
        
        Args:
            body_mask_file: Path to body segmentation mask
            margin: Override default margin
            
        Returns:
            Tuple of (min_coords, max_coords) where each is (z, y, x)
            
        Raises:
            FileNotFoundError: If body mask file doesn't exist
            ValueError: If body mask is empty or invalid
        """
        body_mask_file = Path(body_mask_file)
        
        if not body_mask_file.exists():
            raise FileNotFoundError(f"Body mask not found: {body_mask_file}")
        
        if margin is None:
            margin = self.margin
            
        try:
            # Load body mask
            body_img = nib.load(str(body_mask_file))
            body_data = body_img.get_fdata().astype(bool)
            
            if not np.any(body_data):
                raise ValueError("Body mask is empty (no foreground voxels)")
            
            # Find bounding box coordinates
            coords = np.argwhere(body_data)
            min_coords = coords.min(axis=0)
            max_coords = coords.max(axis=0) + 1  # +1 for inclusive indexing
            
            # Apply margin
            shape = body_data.shape
            min_coords_margin = np.maximum(min_coords - margin, 0)
            max_coords_margin = np.minimum(max_coords + margin, shape)
            
            min_z, min_y, min_x = min_coords_margin
            max_z, max_y, max_x = max_coords_margin
            
            self.logger.debug(f"Bounding box: [{min_z}:{max_z}, {min_y}:{max_y}, {min_x}:{max_x}]")
            self.logger.debug(f"Original shape: {shape}, Cropped shape: {(max_z-min_z, max_y-min_y, max_x-min_x)}")
            
            return (int(min_z), int(min_y), int(min_x)), (int(max_z), int(max_y), int(max_x))
            
        except Exception as e:
            self.logger.error(f"Failed to compute bounding box from {body_mask_file}: {str(e)}")
            raise ValueError(f"Bounding box computation failed: {str(e)}")
    
    def crop_ct_volume(self,
                      ct_file: Union[str, Path],
                      body_mask_file: Union[str, Path],
                      output_file: Union[str, Path],
                      apply_body_mask: bool = True,
                      margin: Optional[int] = None) -> Dict[str, Any]:
        """
        Crop CT volume using body mask bounding box.
        
        Args:
            ct_file: Path to CT NIfTI file
            body_mask_file: Path to body mask for bounding box
            output_file: Path for cropped CT output
            apply_body_mask: Apply body mask to set exterior to air_value
            margin: Override default margin
            
        Returns:
            Dict containing cropping results and metadata
        """
        ct_file = Path(ct_file)
        body_mask_file = Path(body_mask_file)
        output_file = Path(output_file)
        
        # Validate inputs
        if not ct_file.exists():
            raise FileNotFoundError(f"CT file not found: {ct_file}")
        if not body_mask_file.exists():
            raise FileNotFoundError(f"Body mask file not found: {body_mask_file}")
        
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            self.logger.info(f"Cropping CT volume: {ct_file} -> {output_file}")
            
            # Load CT data
            ct_img = nib.load(str(ct_file))
            ct_data = ct_img.get_fdata()
            original_shape = ct_data.shape
            
            # Find bounding box
            min_coords, max_coords = self.find_body_bounding_box(body_mask_file, margin)
            min_z, min_y, min_x = min_coords
            max_z, max_y, max_x = max_coords
            
            # Crop CT data
            cropped_ct = ct_data[min_z:max_z, min_y:max_y, min_x:max_x].copy()
            cropped_shape = cropped_ct.shape
            
            # Apply body mask if requested
            if apply_body_mask:
                body_img = nib.load(str(body_mask_file))
                body_data = body_img.get_fdata().astype(bool)
                sub_mask = body_data[min_z:max_z, min_y:max_y, min_x:max_x]
                cropped_ct[~sub_mask] = self.air_value
                masked_voxels = np.sum(~sub_mask)
                self.logger.debug(f"Set {masked_voxels} exterior voxels to air value ({self.air_value})")
            
            # Adjust affine transformation matrix
            new_affine = self._adjust_affine(ct_img.affine, ct_img.header, min_coords)
            
            # Save cropped CT
            cropped_img = nib.Nifti1Image(cropped_ct, new_affine, ct_img.header)
            nib.save(cropped_img, str(output_file))
            
            # Calculate compression ratio
            compression_ratio = np.prod(cropped_shape) / np.prod(original_shape)
            
            self.logger.info(f"CT cropping completed: {original_shape} -> {cropped_shape}")
            self.logger.info(f"Volume reduction: {compression_ratio:.1%}")
            
            return {
                'status': 'success',
                'input_file': str(ct_file),
                'output_file': str(output_file),
                'original_shape': original_shape,
                'cropped_shape': cropped_shape,
                'bounding_box': {'min': min_coords, 'max': max_coords},
                'compression_ratio': float(compression_ratio),
                'margin_used': margin or self.margin,
                'body_mask_applied': apply_body_mask
            }
            
        except Exception as e:
            self.logger.error(f"CT cropping failed: {str(e)}")
            raise ValueError(f"CT cropping failed: {str(e)}")
    
    def crop_mask_volume(self,
                        mask_file: Union[str, Path],
                        reference_ct: Union[str, Path],
                        body_mask_file: Union[str, Path],
                        output_file: Union[str, Path],
                        margin: Optional[int] = None) -> Dict[str, Any]:
        """
        Crop segmentation mask using same bounding box as CT.
        
        Args:
            mask_file: Path to mask NIfTI file
            reference_ct: Path to reference CT file (for affine)
            body_mask_file: Path to body mask for bounding box
            output_file: Path for cropped mask output
            margin: Override default margin
            
        Returns:
            Dict containing cropping results and metadata
        """
        mask_file = Path(mask_file)
        reference_ct = Path(reference_ct)
        output_file = Path(output_file)
        
        # Validate inputs
        if not mask_file.exists():
            raise FileNotFoundError(f"Mask file not found: {mask_file}")
        if not reference_ct.exists():
            raise FileNotFoundError(f"Reference CT not found: {reference_ct}")
        
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            # Load mask data
            mask_img = nib.load(str(mask_file))
            mask_data = mask_img.get_fdata()
            original_shape = mask_data.shape
            
            # Find bounding box (same as used for CT)
            min_coords, max_coords = self.find_body_bounding_box(body_mask_file, margin)
            min_z, min_y, min_x = min_coords
            max_z, max_y, max_x = max_coords
            
            # Crop mask data
            cropped_mask = mask_data[min_z:max_z, min_y:max_y, min_x:max_x]
            cropped_shape = cropped_mask.shape
            
            # Get affine from reference CT
            ct_img = nib.load(str(reference_ct))
            new_affine = self._adjust_affine(ct_img.affine, ct_img.header, min_coords)
            
            # Save cropped mask
            cropped_img = nib.Nifti1Image(cropped_mask, new_affine, mask_img.header)
            nib.save(cropped_img, str(output_file))
            
            # Calculate statistics
            n_foreground = np.sum(cropped_mask > 0)
            compression_ratio = np.prod(cropped_shape) / np.prod(original_shape)
            
            self.logger.debug(f"Cropped mask: {original_shape} -> {cropped_shape}, {n_foreground} foreground voxels")
            
            return {
                'status': 'success',
                'input_file': str(mask_file),
                'output_file': str(output_file),
                'original_shape': original_shape,
                'cropped_shape': cropped_shape,
                'n_foreground_voxels': int(n_foreground),
                'compression_ratio': float(compression_ratio)
            }
            
        except Exception as e:
            self.logger.error(f"Mask cropping failed for {mask_file}: {str(e)}")
            raise ValueError(f"Mask cropping failed: {str(e)}")
    
    def crop_all_masks_in_directory(self,
                                   mask_dir: Union[str, Path],
                                   reference_ct: Union[str, Path],
                                   body_mask_file: Union[str, Path],
                                   output_dir: Union[str, Path],
                                   output_prefix: str = "cropped_",
                                   margin: Optional[int] = None) -> Dict[str, Dict[str, Any]]:
        """
        Crop all masks in a directory using the same bounding box.
        
        Args:
            mask_dir: Directory containing segmentation masks
            reference_ct: Path to reference CT file
            body_mask_file: Path to body mask for bounding box
            output_dir: Output directory for cropped masks
            output_prefix: Prefix for output filenames
            margin: Override default margin
            
        Returns:
            Dict mapping mask names to cropping results
        """
        mask_dir = Path(mask_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results = {}
        
        # Find all NIfTI mask files
        mask_files = sorted(list(mask_dir.glob("*.nii.gz")))
        
        if not mask_files:
            self.logger.warning(f"No .nii.gz files found in {mask_dir}")
            return results
        
        self.logger.info(f"Cropping {len(mask_files)} masks from {mask_dir}")
        
        for mask_file in mask_files:
            try:
                output_name = f"{output_prefix}{mask_file.name}"
                output_path = output_dir / output_name
                
                result = self.crop_mask_volume(
                    mask_file, reference_ct, body_mask_file, 
                    output_path, margin
                )
                results[mask_file.name] = result
                
            except Exception as e:
                self.logger.error(f"Failed to crop {mask_file.name}: {str(e)}")
                results[mask_file.name] = {
                    'status': 'error',
                    'input_file': str(mask_file),
                    'error': str(e)
                }
        
        successful = sum(1 for r in results.values() if r['status'] == 'success')
        self.logger.info(f"Successfully cropped {successful}/{len(mask_files)} masks")
        
        return results
    
    def _adjust_affine(self, 
                      original_affine: np.ndarray,
                      header: nib.nifti1.Nifti1Header,
                      min_coords: Tuple[int, int, int]) -> np.ndarray:
        """
        Adjust affine transformation matrix for cropped volume.
        
        Args:
            original_affine: Original 4x4 affine matrix
            header: NIfTI header for voxel spacing
            min_coords: Minimum coordinates (z, y, x) of crop
            
        Returns:
            Adjusted 4x4 affine matrix
        """
        new_affine = original_affine.copy()
        
        # Get voxel spacing
        zooms = header.get_zooms()[:3]
        min_z, min_y, min_x = min_coords
        
        # Adjust translation components
        # Note: NIfTI uses RAS+ coordinate system
        new_affine[:3, 3] += [min_x * zooms[0], min_y * zooms[1], min_z * zooms[2]]
        
        return new_affine


# Convenience function for backward compatibility
def crop_and_save_ct_and_masks(ct_file_path: Union[str, Path],
                               mask_files_dir: Union[str, Path],
                               output_dir: Union[str, Path],
                               air_value: float = -1024.0,
                               margin: int = 10) -> None:
    """
    Simple function to crop CT and all masks (backward compatibility).
    
    Args:
        ct_file_path: Path to CT NIfTI file
        mask_files_dir: Directory containing segmentation masks
        output_dir: Output directory for cropped files
        air_value: HU value for air/background
        margin: Margin around bounding box
    """
    cropper = VolumeCropper(air_value=air_value, margin=margin)
    
    ct_file_path = Path(ct_file_path)
    mask_files_dir = Path(mask_files_dir)
    output_dir = Path(output_dir)
    
    # Find body mask
    body_mask_file = mask_files_dir / "body.nii.gz"
    if not body_mask_file.exists():
        raise FileNotFoundError(f"Body mask not found: {body_mask_file}")
    
    # Crop CT
    cropped_ct_path = output_dir / "cropped_ct.nii.gz"
    cropper.crop_ct_volume(ct_file_path, body_mask_file, cropped_ct_path)
    
    # Crop all masks
    cropper.crop_all_masks_in_directory(
        mask_files_dir, ct_file_path, body_mask_file, output_dir
    )