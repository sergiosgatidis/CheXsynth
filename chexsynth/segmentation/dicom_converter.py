"""
DICOM to NIfTI conversion utilities for medical imaging pipelines.

This module provides functionality to convert DICOM series to NIfTI format
using the dicom2nifti library with proper error handling and validation.
"""

import os
import logging
from typing import Optional, Union, Dict, Any
from pathlib import Path

try:
    import dicom2nifti
    DICOM2NIFTI_AVAILABLE = True
except ImportError:
    DICOM2NIFTI_AVAILABLE = False
    logging.warning("dicom2nifti not available. Install with: pip install dicom2nifti")

try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
except ImportError:
    NIBABEL_AVAILABLE = False
    logging.warning("nibabel not available. Install with: pip install nibabel")


class DicomConverter:
    """
    Handles conversion of DICOM series to NIfTI format.
    
    Provides methods for single and batch conversions with validation,
    error handling, and metadata preservation.
    """
    
    def __init__(self, 
                 compression: bool = True,
                 force_reconvert: bool = False,
                 validate_output: bool = True):
        """
        Initialize the DICOM converter.
        
        Args:
            compression: Whether to compress output NIfTI files (.nii.gz)
            force_reconvert: Force reconversion even if output file exists
            validate_output: Validate output NIfTI files after conversion
        """
        if not DICOM2NIFTI_AVAILABLE:
            raise ImportError("dicom2nifti is required for DICOM conversion")
        if not NIBABEL_AVAILABLE:
            raise ImportError("nibabel is required for NIfTI handling")
            
        self.compression = compression
        self.force_reconvert = force_reconvert
        self.validate_output = validate_output
        self.logger = logging.getLogger(__name__)
        
    def convert_series(self, 
                      dicom_dir: Union[str, Path], 
                      output_file: Union[str, Path],
                      **kwargs) -> Dict[str, Any]:
        """
        Convert a single DICOM series to NIfTI format.
        
        Args:
            dicom_dir: Path to directory containing DICOM series
            output_file: Path for output NIfTI file
            **kwargs: Additional arguments passed to dicom2nifti
            
        Returns:
            Dict containing conversion results and metadata
            
        Raises:
            FileNotFoundError: If dicom_dir doesn't exist
            ValueError: If conversion fails
            RuntimeError: If output validation fails
        """
        dicom_dir = Path(dicom_dir)
        output_file = Path(output_file)
        
        # Validate input directory
        if not dicom_dir.exists():
            raise FileNotFoundError(f"DICOM directory not found: {dicom_dir}")
        if not dicom_dir.is_dir():
            raise ValueError(f"DICOM path is not a directory: {dicom_dir}")
            
        # Check if output already exists
        if output_file.exists() and not self.force_reconvert:
            self.logger.info(f"Output file already exists, skipping: {output_file}")
            return {
                'status': 'skipped',
                'input_dir': str(dicom_dir),
                'output_file': str(output_file),
                'file_size': output_file.stat().st_size
            }
        
        # Ensure output directory exists
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Add compression extension if needed
        if self.compression and not str(output_file).endswith('.gz'):
            if str(output_file).endswith('.nii'):
                output_file = output_file.with_suffix('.nii.gz')
            else:
                output_file = output_file.with_suffix(f'{output_file.suffix}.gz')
        
        try:
            self.logger.info(f"Converting DICOM series: {dicom_dir} -> {output_file}")
            
            # Perform conversion
            dicom2nifti.dicom_series_to_nifti(
                str(dicom_dir), 
                str(output_file),
                **kwargs
            )
            
            # Validate output if requested
            if self.validate_output:
                self._validate_nifti_output(output_file)
                
            file_size = output_file.stat().st_size
            self.logger.info(f"Successfully converted: {output_file} ({file_size} bytes)")
            
            return {
                'status': 'success',
                'input_dir': str(dicom_dir),
                'output_file': str(output_file),
                'file_size': file_size
            }
            
        except Exception as e:
            self.logger.error(f"Failed to convert {dicom_dir}: {str(e)}")
            # Clean up partial output file if it exists
            if output_file.exists():
                try:
                    output_file.unlink()
                except Exception:
                    pass
            raise ValueError(f"DICOM conversion failed: {str(e)}")
    
    def _validate_nifti_output(self, nifti_file: Path) -> None:
        """
        Validate the output NIfTI file can be loaded and has expected structure.
        
        Args:
            nifti_file: Path to NIfTI file to validate
            
        Raises:
            RuntimeError: If validation fails
        """
        try:
            img = nib.load(str(nifti_file))
            data = img.get_fdata()
            
            # Basic validation checks
            if data.size == 0:
                raise RuntimeError("NIfTI file contains no data")
            if len(data.shape) < 3:
                raise RuntimeError(f"Expected 3D+ data, got shape: {data.shape}")
                
            self.logger.debug(f"Validated NIfTI: shape={data.shape}, dtype={data.dtype}")
            
        except Exception as e:
            raise RuntimeError(f"NIfTI validation failed: {str(e)}")
    
    def batch_convert(self, 
                     input_mapping: Dict[Union[str, Path], Union[str, Path]],
                     continue_on_error: bool = True) -> Dict[str, Dict[str, Any]]:
        """
        Convert multiple DICOM series to NIfTI format.
        
        Args:
            input_mapping: Dict mapping dicom_dir -> output_file
            continue_on_error: Continue processing other files if one fails
            
        Returns:
            Dict mapping output files to conversion results
        """
        results = {}
        
        for dicom_dir, output_file in input_mapping.items():
            try:
                result = self.convert_series(dicom_dir, output_file)
                results[str(output_file)] = result
            except Exception as e:
                error_result = {
                    'status': 'error',
                    'input_dir': str(dicom_dir),
                    'output_file': str(output_file),
                    'error': str(e)
                }
                results[str(output_file)] = error_result
                
                if not continue_on_error:
                    raise
                    
        return results


def convert_dicom_folder_to_nifti(dicom_dir: Union[str, Path], 
                                 output_file: Union[str, Path],
                                 compression: bool = True,
                                 force_reconvert: bool = False) -> None:
    """
    Simple function to convert a DICOM folder to NIfTI (backward compatibility).
    
    Args:
        dicom_dir: Path to directory containing DICOM series
        output_file: Path for output NIfTI file
        compression: Whether to compress output
        force_reconvert: Force reconversion even if output exists
    """
    converter = DicomConverter(
        compression=compression,
        force_reconvert=force_reconvert
    )
    converter.convert_series(dicom_dir, output_file)