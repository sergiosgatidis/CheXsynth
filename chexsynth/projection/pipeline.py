"""
Complete projection pipeline for CT volumes and segmentation masks.

This module provides high-level functionality for projecting CT volumes and their
corresponding segmentation masks to generate synthetic X-ray images with anatomical
structure overlays.
"""

import os
import logging
from typing import Union, Optional, List, Dict, Any, Tuple
from pathlib import Path

try:
    from .fast_projector import FastProjector
    LOCAL_IMPORTS = True
except ImportError:
    # Fallback for direct execution
    from fast_projector import FastProjector
    LOCAL_IMPORTS = True


class ProjectionPipeline:
    """
    Complete pipeline for projecting CT volumes and masks to generate synthetic X-rays.
    
    Orchestrates the projection of CT data and segmentation masks using consistent
    viewing parameters to create aligned medical images.
    """
    
    def __init__(self, 
                 projector_config: Optional[Dict[str, Any]] = None,
                 default_view: str = 'PA'):
        """
        Initialize projection pipeline.
        
        Args:
            projector_config: Configuration for FastProjector
            default_view: Default viewing angle for projections
        """
        # Default projector configuration
        self.projector_config = {
            'device': 'auto',
            'sdd': 1800.0,
            'height': 896,
            'delx': 0.5,
            'renderer': 'trilinear',
            'bone_attenuation_multiplier': 2.0,
            'n_points': 500
        }
        self.image_format = 'png'
        self.jpeg_quality = 95
        self.save_mask_projections = True
        
        # Update with provided config
        if projector_config:
            config = dict(projector_config)
            self.image_format = config.pop('image_format', self.image_format).lstrip('.').lower()
            self.jpeg_quality = int(config.pop('jpeg_quality', self.jpeg_quality))
            self.save_mask_projections = bool(config.pop('save_mask_projections', self.save_mask_projections))
            self.projector_config.update(config)
        
        self.default_view = default_view
        self.projector = FastProjector(**self.projector_config)
        self.logger = logging.getLogger(__name__)
    
    def project_case(self,
                    ct_file: Union[str, Path],
                    masks_dir: Union[str, Path],
                    output_dir: Union[str, Path],
                    view: str = None,
                    ct_filename: str = 'cropped_ct.nii.gz',
                    exclude_masks: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Project a complete case (CT + all masks) using consistent parameters.
        
        Args:
        
            ct_file: Path to CT NIfTI file
            masks_dir: Directory containing segmentation masks
            output_dir: Output directory for projections
            view: Viewing angle (uses default_view if None)
            ct_filename: Expected CT filename in masks_dir (if ct_file is dir)
            exclude_masks: List of mask filenames to exclude
            
        Returns:
            Dict containing projection results for CT and all masks
        """
        ct_file = Path(ct_file)
        masks_dir = Path(masks_dir)
        output_dir = Path(output_dir)
        
        if view is None:
            view = self.default_view
        
        if exclude_masks is None:
            exclude_masks = []
        
        # Handle case where ct_file is actually a directory (cropped case directory)
        if ct_file.is_dir():
            actual_ct_file = ct_file / ct_filename
            if not actual_ct_file.exists():
                raise FileNotFoundError(f"CT file not found: {actual_ct_file}")
            ct_file = actual_ct_file
            # If masks_dir wasn't explicitly set, use same directory
            if masks_dir == Path(masks_dir):
                masks_dir = ct_file.parent
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Projecting case: CT + masks from {masks_dir} -> {output_dir} ({view} view)")
        
        results = {
            'ct_file': str(ct_file),
            'masks_dir': str(masks_dir),
            'output_dir': str(output_dir),
            'view': view,
            'ct_projection': {},
            'mask_projections': {},
            'total_files': 0,
            'successful_projections': 0,
            'failed_projections': 0,
            'errors': []
        }
        
        try:
            # Project CT volume
            ct_output_name = ct_file.stem.replace('cropped_', '').replace('.nii', '')
            ct_output = output_dir / f"{ct_output_name}.{self.image_format}"
            ct_result = self.projector.project_standard_view(
                input_file=ct_file,
                output_file=ct_output,
                view=view,
                is_mask=False,
                jpeg_quality=self.jpeg_quality
            )
            results['ct_projection'] = ct_result
            results['total_files'] += 1
            
            if ct_result['status'] == 'success':
                results['successful_projections'] += 1
            else:
                results['failed_projections'] += 1
            
            # Find and project all mask files
            if self.save_mask_projections:
                mask_files = self._find_mask_files(masks_dir, exclude_masks + [ct_file.name])
                
                for mask_file in mask_files:
                    try:
                        mask_output_name = mask_file.stem.replace('cropped_', '').replace('.nii', '')
                        mask_output = output_dir / f"{mask_output_name}.{self.image_format}"
                        
                        mask_result = self.projector.project_standard_view(
                            input_file=mask_file,
                            output_file=mask_output,
                            view=view,
                            is_mask=True,
                            jpeg_quality=self.jpeg_quality
                        )
                        
                        results['mask_projections'][mask_file.name] = mask_result
                        results['total_files'] += 1
                        
                        if mask_result['status'] == 'success':
                            results['successful_projections'] += 1
                        else:
                            results['failed_projections'] += 1
                            
                    except Exception as e:
                        error_msg = f"Failed to project mask {mask_file.name}: {str(e)}"
                        self.logger.error(error_msg)
                        results['errors'].append(error_msg)
                        results['mask_projections'][mask_file.name] = {
                            'status': 'error',
                            'error': str(e)
                        }
                        results['failed_projections'] += 1
                        results['total_files'] += 1
            
            self.logger.info(f"Projection completed: {results['successful_projections']}/{results['total_files']} successful")
            
            return results
            
        except Exception as e:
            error_msg = f"Case projection failed: {str(e)}"
            self.logger.error(error_msg)
            results['errors'].append(error_msg)
            results['status'] = 'failed'
            return results
    
    def _find_mask_files(self, 
                        masks_dir: Path, 
                        exclude_files: List[str]) -> List[Path]:
        """
        Find all NIfTI mask files in directory, excluding specified files.
        
        Args:
            masks_dir: Directory to search for mask files
            exclude_files: List of filenames to exclude
            
        Returns:
            List of mask file paths
        """
        if not masks_dir.exists():
            self.logger.warning(f"Masks directory not found: {masks_dir}")
            return []
        
        mask_files = []
        for file_path in masks_dir.glob("*.nii.gz"):
            if file_path.name not in exclude_files:
                mask_files.append(file_path)
        
        return sorted(mask_files)
    
    def project_multiple_views(self,
                              ct_file: Union[str, Path],
                              masks_dir: Union[str, Path],
                              output_base_dir: Union[str, Path],
                              views: List[str],
                              ct_filename: str = 'cropped_ct.nii.gz') -> Dict[str, Dict[str, Any]]:
        """
        Project case using multiple standard views.
        
        Args:
            ct_file: Path to CT NIfTI file
            masks_dir: Directory containing segmentation masks
            output_base_dir: Base output directory (subdirs created per view)
            views: List of view names to generate
            ct_filename: Expected CT filename
            
        Returns:
            Dict mapping view names to projection results
        """
        output_base_dir = Path(output_base_dir)
        results = {}
        
        for view in views:
            view_output_dir = output_base_dir / view
            
            try:
                result = self.project_case(
                    ct_file=ct_file,
                    masks_dir=masks_dir,
                    output_dir=view_output_dir,
                    view=view,
                    ct_filename=ct_filename
                )
                results[view] = result
                
            except Exception as e:
                self.logger.error(f"Failed to generate {view} view: {str(e)}")
                results[view] = {
                    'status': 'failed',
                    'view': view,
                    'error': str(e)
                }
        
        return results
    
    def batch_project_cases(self,
                           case_dirs: List[Union[str, Path]],
                           output_base_dir: Union[str, Path],
                           view: str = None,
                           ct_filename: str = 'cropped_ct.nii.gz',
                           continue_on_error: bool = True) -> Dict[str, Dict[str, Any]]:
        """
        Project multiple cases in batch mode.
        
        Args:
            case_dirs: List of case directories (each containing CT + masks)
            output_base_dir: Base output directory
            view: Viewing angle (uses default_view if None)
            ct_filename: Expected CT filename in each case directory
            continue_on_error: Continue processing if one case fails
            
        Returns:
            Dict mapping case names to projection results
        """
        output_base_dir = Path(output_base_dir)
        results = {}
        
        if view is None:
            view = self.default_view
        
        self.logger.info(f"Starting batch projection of {len(case_dirs)} cases ({view} view)")
        
        for case_dir in case_dirs:
            case_dir = Path(case_dir)
            case_name = case_dir.name
            case_output_dir = output_base_dir / case_name
            
            try:
                result = self.project_case(
                    ct_file=case_dir / ct_filename,
                    masks_dir=case_dir,
                    output_dir=case_output_dir,
                    view=view,
                    ct_filename=ct_filename
                )
                results[case_name] = result
                
            except Exception as e:
                error_result = {
                    'status': 'failed',
                    'case_name': case_name,
                    'error': str(e)
                }
                results[case_name] = error_result
                
                if not continue_on_error:
                    break
        
        # Summary statistics
        successful = sum(1 for r in results.values() if r.get('successful_projections', 0) > 0)
        failed = sum(1 for r in results.values() if r.get('status') == 'failed')
        
        self.logger.info(f"Batch projection completed: {successful} successful, {failed} failed cases")
        
        return results


# Convenience function for simple case projection
def project_case_simple(ct_file: Union[str, Path],
                       masks_dir: Union[str, Path],
                       output_dir: Union[str, Path],
                       view: str = 'PA',
                       projector_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Simple function to project a case with default settings.
    
    Args:
        ct_file: Path to CT NIfTI file or case directory
        masks_dir: Directory containing segmentation masks
        output_dir: Output directory for projections
        view: Viewing angle
        projector_config: Optional projector configuration
        
    Returns:
        Dict containing projection results
    """
    pipeline = ProjectionPipeline(projector_config, view)
    return pipeline.project_case(ct_file, masks_dir, output_dir, view)