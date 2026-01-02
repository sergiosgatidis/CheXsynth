"""
Main segmentation pipeline for medical image processing.

This module provides a complete pipeline that orchestrates DICOM conversion,
anatomical segmentation, mask processing, and volume cropping for medical
image analysis workflows.
"""

import os
import logging
from typing import Dict, List, Union, Optional, Any
from pathlib import Path
import time

try:
    from .dicom_converter import DicomConverter
    from .totalsegmentator import TotalSegmentatorWrapper
    from .mask_operations import MaskOperator
    from .crop_utils import VolumeCropper
    from .target_structures import TargetStructureGenerator
    LOCAL_IMPORTS = True
except ImportError:
    # Fallback for direct execution
    from dicom_converter import DicomConverter
    from totalsegmentator import TotalSegmentatorWrapper
    from mask_operations import MaskOperator
    from crop_utils import VolumeCropper
    from target_structures import TargetStructureGenerator
    LOCAL_IMPORTS = True


class SegmentationPipeline:
    """
    Complete segmentation pipeline for medical image processing.
    
    Orchestrates the full workflow from DICOM input to processed anatomical
    structures ready for projection or further analysis.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize segmentation pipeline with configuration.
        
        Args:
            config: Pipeline configuration dictionary
        """
        # Default configuration
        self.config = {
            'dicom': {
                'compression': True,
                'force_reconvert': False
            },
            'segmentation': {
                'device': 'auto',
                'fast': True,
                'roi_subset': None,
                'tasks': ['total']
            },
            'cropping': {
                'enabled': True,
                'air_value': -1024.0,
                'margin': 10
            },
            'target_structures': {
                'enabled': True
            },
            'output': {
                'keep_intermediate': False,
                'compression': True
            }
        }
        
        # Update with provided config
        if config:
            self._update_config(self.config, config)
        
        # Initialize components
        self.dicom_converter = DicomConverter(
            compression=self.config['dicom']['compression'],
            force_reconvert=self.config['dicom']['force_reconvert']
        )
        
        self.segmentator = TotalSegmentatorWrapper(
            device=self.config['segmentation']['device'],
            fast=self.config['segmentation']['fast'],
            roi_subset=self.config['segmentation']['roi_subset']
        )
        
        self.mask_operator = MaskOperator()
        
        self.cropper = VolumeCropper(
            air_value=self.config['cropping']['air_value'],
            margin=self.config['cropping']['margin']
        )
        
        self.structure_generator = TargetStructureGenerator()
        
        self.logger = logging.getLogger(__name__)
    
    def _update_config(self, base_config: Dict[str, Any], update_config: Dict[str, Any]) -> None:
        """Recursively update configuration dictionary."""
        for key, value in update_config.items():
            if key in base_config and isinstance(base_config[key], dict) and isinstance(value, dict):
                self._update_config(base_config[key], value)
            else:
                base_config[key] = value
    
    def process_dicom_case(self,
                          dicom_dir: Union[str, Path],
                          output_dir: Union[str, Path],
                          case_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Process a complete DICOM case through the segmentation pipeline.
        
        Args:
            dicom_dir: Directory containing DICOM series
            output_dir: Output directory for processed results
            case_id: Optional case identifier for logging
            
        Returns:
            Dict containing processing results and metadata
        """
        dicom_dir = Path(dicom_dir)
        output_dir = Path(output_dir)
        
        if case_id is None:
            case_id = dicom_dir.name
        
        self.logger.info(f"Processing case {case_id}: {dicom_dir}")
        
        # Initialize results tracking
        results = {
            'case_id': case_id,
            'input_dir': str(dicom_dir),
            'output_dir': str(output_dir),
            'status': 'running',
            'start_time': time.time(),
            'steps': {},
            'errors': []
        }
        
        try:
            # Step 1: DICOM to NIfTI conversion
            results['steps']['dicom_conversion'] = self._step_dicom_conversion(
                dicom_dir, output_dir, case_id
            )
            
            # Step 2: Anatomical segmentation
            nifti_file = output_dir / f"{case_id}.nii.gz"
            if nifti_file.exists():
                results['steps']['segmentation'] = self._step_segmentation(
                    nifti_file, output_dir, case_id
                )
                
                # Step 3: Target structure generation
                if self.config['target_structures']['enabled']:
                    results['steps']['target_structures'] = self._step_target_structures(
                        output_dir, case_id
                    )
                
                # Step 4: Volume cropping
                if self.config['cropping']['enabled']:
                    results['steps']['cropping'] = self._step_cropping(
                        output_dir, case_id
                    )
                
            results['status'] = 'completed'
            results['end_time'] = time.time()
            results['total_time'] = results['end_time'] - results['start_time']
            
            self.logger.info(f"Case {case_id} completed in {results['total_time']:.1f}s")
            
        except Exception as e:
            results['status'] = 'failed'
            results['error'] = str(e)
            results['end_time'] = time.time()
            
            self.logger.error(f"Case {case_id} failed: {str(e)}")
            
        return results
    
    def _step_dicom_conversion(self,
                              dicom_dir: Path,
                              output_dir: Path,
                              case_id: str) -> Dict[str, Any]:
        """Execute DICOM to NIfTI conversion step."""
        self.logger.info(f"Step 1: DICOM conversion for {case_id}")
        
        output_file = output_dir / f"{case_id}.nii.gz"
        
        try:
            result = self.dicom_converter.convert_series(dicom_dir, output_file)
            self.logger.info(f"DICOM conversion completed: {result['file_size']} bytes")
            return result
        except Exception as e:
            self.logger.error(f"DICOM conversion failed: {str(e)}")
            raise
    
    def _step_segmentation(self,
                          nifti_file: Path,
                          output_dir: Path,
                          case_id: str) -> Dict[str, Any]:
        """Execute anatomical segmentation step."""
        self.logger.info(f"Step 2: Segmentation for {case_id}")
        
        segmentation_dir = output_dir / "segmentation"
        tasks = self.config['segmentation']['tasks']
        
        try:
            if len(tasks) == 1:
                result = self.segmentator.segment_file(
                    nifti_file, segmentation_dir, tasks[0]
                )
            else:
                result = self.segmentator.segment_multiple_tasks(
                    nifti_file, segmentation_dir, tasks
                )
            
            self.logger.info(f"Segmentation completed: {len(result.get('output_files', []))} masks")
            return result
        except Exception as e:
            self.logger.error(f"Segmentation failed: {str(e)}")
            raise
    
    def _step_target_structures(self,
                               output_dir: Path,
                               case_id: str) -> Dict[str, Any]:
        """Execute target structure generation step."""
        self.logger.info(f"Step 3: Target structure generation for {case_id}")
        
        segmentation_dir = output_dir / "segmentation"
        target_structures_dir = output_dir / "target_structures"
        
        try:
            result = self.structure_generator.generate_target_structures(
                segmentation_dir, target_structures_dir
            )
            
            n_generated = len(result.get('structures_generated', []))
            n_copied = len(result.get('structures_copied', []))
            n_errors = len(result.get('errors', []))
            
            self.logger.info(f"Target structures: {n_generated} generated, {n_copied} copied, {n_errors} errors")
            return result
        except Exception as e:
            self.logger.error(f"Target structure generation failed: {str(e)}")
            raise
    
    def _step_cropping(self,
                      output_dir: Path,
                      case_id: str) -> Dict[str, Any]:
        """Execute volume cropping step."""
        self.logger.info(f"Step 4: Volume cropping for {case_id}")
        
        ct_file = output_dir / f"{case_id}.nii.gz"
        target_structures_dir = output_dir / "target_structures"
        cropped_dir = output_dir / "cropped"
        body_mask_file = target_structures_dir / "body.nii.gz"
        
        try:
            # Check if body mask exists
            if not body_mask_file.exists():
                # Try segmentation directory as fallback
                body_mask_file = output_dir / "segmentation" / "body.nii.gz"
                if not body_mask_file.exists():
                    raise FileNotFoundError("Body mask not found for cropping")
            
            # Crop CT volume
            cropped_ct_file = cropped_dir / "cropped_ct.nii.gz"
            ct_result = self.cropper.crop_ct_volume(
                ct_file, body_mask_file, cropped_ct_file
            )
            
            # Crop all target structure masks
            mask_results = self.cropper.crop_all_masks_in_directory(
                target_structures_dir, ct_file, body_mask_file, cropped_dir
            )
            
            combined_result = {
                'status': 'success',
                'ct_cropping': ct_result,
                'mask_cropping': mask_results,
                'cropped_dir': str(cropped_dir)
            }
            
            successful_masks = sum(1 for r in mask_results.values() if r.get('status') == 'success')
            total_masks = len(mask_results)
            
            self.logger.info(f"Cropping completed: CT + {successful_masks}/{total_masks} masks")
            
            return combined_result
        except Exception as e:
            self.logger.error(f"Volume cropping failed: {str(e)}")
            raise
    
    def process_nifti_case(self,
                          nifti_file: Union[str, Path],
                          output_dir: Union[str, Path],
                          case_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Process a case starting from NIfTI file (skip DICOM conversion).
        
        Args:
            nifti_file: Path to input NIfTI file
            output_dir: Output directory for processed results
            case_id: Optional case identifier
            
        Returns:
            Dict containing processing results and metadata
        """
        nifti_file = Path(nifti_file)
        output_dir = Path(output_dir)
        
        if case_id is None:
            case_id = nifti_file.stem.replace('.nii', '')
        
        if not nifti_file.exists():
            raise FileNotFoundError(f"NIfTI file not found: {nifti_file}")
        
        self.logger.info(f"Processing NIfTI case {case_id}: {nifti_file}")
        
        # Initialize results (skip DICOM conversion step)
        results = {
            'case_id': case_id,
            'input_file': str(nifti_file),
            'output_dir': str(output_dir),
            'status': 'running',
            'start_time': time.time(),
            'steps': {},
            'errors': []
        }
        
        try:
            # Copy NIfTI file to output directory if needed
            output_nifti = output_dir / f"{case_id}.nii.gz"
            if nifti_file != output_nifti:
                output_dir.mkdir(parents=True, exist_ok=True)
                import shutil
                shutil.copy(nifti_file, output_nifti)
            
            # Execute remaining steps
            results['steps']['segmentation'] = self._step_segmentation(
                output_nifti, output_dir, case_id
            )
            
            if self.config['target_structures']['enabled']:
                results['steps']['target_structures'] = self._step_target_structures(
                    output_dir, case_id
                )
            
            if self.config['cropping']['enabled']:
                results['steps']['cropping'] = self._step_cropping(
                    output_dir, case_id
                )
            
            results['status'] = 'completed'
            results['end_time'] = time.time()
            results['total_time'] = results['end_time'] - results['start_time']
            
            self.logger.info(f"NIfTI case {case_id} completed in {results['total_time']:.1f}s")
            
        except Exception as e:
            results['status'] = 'failed'
            results['error'] = str(e)
            results['end_time'] = time.time()
            
            self.logger.error(f"NIfTI case {case_id} failed: {str(e)}")
            
        return results
    
    def batch_process_cases(self,
                           input_cases: Dict[str, Union[str, Path]],
                           output_base_dir: Union[str, Path],
                           continue_on_error: bool = True) -> Dict[str, Dict[str, Any]]:
        """
        Process multiple cases in batch mode.
        
        Args:
            input_cases: Dict mapping case_id -> input_path (DICOM dir or NIfTI file)
            output_base_dir: Base directory for all outputs
            continue_on_error: Continue processing if one case fails
            
        Returns:
            Dict mapping case_ids to processing results
        """
        output_base_dir = Path(output_base_dir)
        results = {}
        
        self.logger.info(f"Starting batch processing of {len(input_cases)} cases")
        
        for case_id, input_path in input_cases.items():
            try:
                case_output_dir = output_base_dir / case_id
                input_path = Path(input_path)
                
                if input_path.is_dir():
                    # DICOM directory
                    result = self.process_dicom_case(input_path, case_output_dir, case_id)
                elif input_path.suffix.lower() in ['.nii', '.gz']:
                    # NIfTI file
                    result = self.process_nifti_case(input_path, case_output_dir, case_id)
                else:
                    raise ValueError(f"Unknown input type: {input_path}")
                
                results[case_id] = result
                
            except Exception as e:
                error_result = {
                    'case_id': case_id,
                    'status': 'failed',
                    'error': str(e)
                }
                results[case_id] = error_result
                
                if not continue_on_error:
                    break
        
        # Summary statistics
        successful = sum(1 for r in results.values() if r.get('status') == 'completed')
        failed = sum(1 for r in results.values() if r.get('status') == 'failed')
        
        self.logger.info(f"Batch processing completed: {successful} successful, {failed} failed")
        
        return results


# Convenience functions for backward compatibility
def process_case(dicom_dir: Union[str, Path],
                output_dir: Union[str, Path],
                config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Simple function to process a case (backward compatibility).
    
    Args:
        dicom_dir: Directory containing DICOM series
        output_dir: Output directory for processed results
        config: Optional pipeline configuration
        
    Returns:
        Dict containing processing results
    """
    pipeline = SegmentationPipeline(config)
    return pipeline.process_dicom_case(dicom_dir, output_dir)