"""
Target structure generation for anatomical segmentation post-processing.

This module provides functionality to combine and process TotalSegmentator outputs
into clinically relevant anatomical structures for medical imaging applications.
"""

import os
import logging
import shutil
from typing import Dict, List, Union, Optional, Any
from pathlib import Path

try:
    from .mask_operations import MaskOperator
    MASK_OPERATIONS_AVAILABLE = True
except ImportError:
    try:
        from mask_operations import MaskOperator
        MASK_OPERATIONS_AVAILABLE = True
    except ImportError:
        MASK_OPERATIONS_AVAILABLE = False
        logging.warning("MaskOperator not available. Check mask_operations.py")


class TargetStructureGenerator:
    """
    Generates target anatomical structures from TotalSegmentator outputs.
    
    Combines individual segmentation masks into clinically relevant structures
    and applies post-processing operations like overlaps and differences.
    """
    
    # Anatomical structure definitions
    BONE_PREFIXES = (
        'clavicula', 'femur', 'hip', 'humerus',
        'rib_left_', 'rib_right_', 'sacrum', 'scapula', 
        'skull', 'sternum', 'vertebrae_'
    )
    
    RIGHT_LUNG_COMPONENTS = [
        'lung_lower_lobe_right',
        'lung_middle_lobe_right', 
        'lung_upper_lobe_right'
    ]
    
    LEFT_LUNG_COMPONENTS = [
        'lung_lower_lobe_left',
        'lung_upper_lobe_left'
    ]
    
    # Structures to copy unchanged (excluding heart which gets processed)
    STRUCTURES_TO_COPY = [
        'aorta', 'body', 'brachiocephalic_vein_left', 'brachiocephalic_vein_right',
        'clavicula_left', 'clavicula_right', 'colon', 'costal_cartilages', 'esophagus',
        'humerus_left', 'humerus_right', 'inferior_vena_cava',
        'intervertebral_discs', 'liver', 'spleen', 'lung_lower_lobe_left', 
        'lung_lower_lobe_right', 'lung_middle_lobe_right', 'lung_upper_lobe_left', 
        'lung_upper_lobe_right', 'pulmonary_vein', 'heart_atrium_left', 
        'heart_atrium_right', 'heart_ventricle_left', 'heart_ventricle_right',
        'lung_vessels', 'scapula_left', 'scapula_right', 'sternum', 'stomach',
        'subcutaneous_fat', 'superior_vena_cava', 'torso_fat', 'trachea', 
        'vertebrae_body'
    ] + [f'rib_left_{i}' for i in range(1, 13)] + [f'rib_right_{i}' for i in range(1, 13)]
    
    def __init__(self, verbose: bool = True):
        """
        Initialize target structure generator.
        
        Args:
            verbose: Enable verbose logging
        """
        if not MASK_OPERATIONS_AVAILABLE:
            raise ImportError("MaskOperator required for target structure generation")
        
        self.mask_operator = MaskOperator()
        self.verbose = verbose
        self.logger = logging.getLogger(__name__)
    
    def generate_target_structures(self,
                                  segmentation_dir: Union[str, Path],
                                  target_dir: Union[str, Path]) -> Dict[str, Any]:
        """
        Generate all target anatomical structures from segmentation outputs.
        
        Args:
            segmentation_dir: Directory containing TotalSegmentator outputs
            target_dir: Directory for processed target structures
            
        Returns:
            Dict containing generation results and statistics
        """
        segmentation_dir = Path(segmentation_dir)
        target_dir = Path(target_dir)
        
        if not segmentation_dir.exists():
            raise FileNotFoundError(f"Segmentation directory not found: {segmentation_dir}")
        
        target_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Generating target structures: {segmentation_dir} -> {target_dir}")
        
        results = {
            'status': 'success',
            'input_dir': str(segmentation_dir),
            'output_dir': str(target_dir),
            'structures_generated': [],
            'structures_copied': [],
            'errors': []
        }
        
        try:
            # Generate combined structures
            self._generate_bones(segmentation_dir, target_dir, results)
            self._generate_lungs(segmentation_dir, target_dir, results)
            self._generate_vertebral_bodies(segmentation_dir, target_dir, results)
            self._generate_heart(segmentation_dir, target_dir, results)
            self._generate_bronchia(segmentation_dir, target_dir, results)
            
            # Copy individual structures
            self._copy_individual_structures(segmentation_dir, target_dir, results)
            
            total_structures = len(results['structures_generated']) + len(results['structures_copied'])
            self.logger.info(f"Generated {total_structures} target structures ({len(results['errors'])} errors)")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Target structure generation failed: {str(e)}")
            results['status'] = 'error'
            results['error'] = str(e)
            return results
    
    def _generate_bones(self,
                       segmentation_dir: Path,
                       target_dir: Path,
                       results: Dict[str, Any]) -> None:
        """Generate combined bone structure."""
        try:
            # Find all bone-related files
            bone_files = []
            for file_path in segmentation_dir.glob("*.nii.gz"):
                if file_path.stem.startswith(self.BONE_PREFIXES):
                    bone_files.append(file_path)
            
            if bone_files:
                output_file = target_dir / "bones.nii.gz"
                self.mask_operator.combine_masks(
                    bone_files, output_file, operation='union'
                )
                results['structures_generated'].append('bones')
                self.logger.debug(f"Combined {len(bone_files)} bone structures")
            else:
                self.logger.warning("No bone structures found for combination")
                
        except Exception as e:
            error_msg = f"Failed to generate bones: {str(e)}"
            self.logger.error(error_msg)
            results['errors'].append(error_msg)
    
    def _generate_lungs(self,
                       segmentation_dir: Path,
                       target_dir: Path,
                       results: Dict[str, Any]) -> None:
        """Generate combined lung structures."""
        # Right lung
        try:
            right_lung_files = []
            for component in self.RIGHT_LUNG_COMPONENTS:
                file_path = segmentation_dir / f"{component}.nii.gz"
                if file_path.exists():
                    right_lung_files.append(file_path)
            
            if right_lung_files:
                output_file = target_dir / "lung_right.nii.gz"
                self.mask_operator.combine_masks(
                    right_lung_files, output_file, operation='union'
                )
                results['structures_generated'].append('lung_right')
                self.logger.debug(f"Combined {len(right_lung_files)} right lung components")
            
        except Exception as e:
            error_msg = f"Failed to generate right lung: {str(e)}"
            self.logger.error(error_msg)
            results['errors'].append(error_msg)
        
        # Left lung
        try:
            left_lung_files = []
            for component in self.LEFT_LUNG_COMPONENTS:
                file_path = segmentation_dir / f"{component}.nii.gz"
                if file_path.exists():
                    left_lung_files.append(file_path)
            
            if left_lung_files:
                output_file = target_dir / "lung_left.nii.gz"
                self.mask_operator.combine_masks(
                    left_lung_files, output_file, operation='union'
                )
                results['structures_generated'].append('lung_left')
                self.logger.debug(f"Combined {len(left_lung_files)} left lung components")
                
        except Exception as e:
            error_msg = f"Failed to generate left lung: {str(e)}"
            self.logger.error(error_msg)
            results['errors'].append(error_msg)
    
    def _generate_vertebral_bodies(self,
                                  segmentation_dir: Path,
                                  target_dir: Path,
                                  results: Dict[str, Any]) -> None:
        """Generate vertebral body overlaps with individual vertebrae."""
        vertebrae_body_file = segmentation_dir / "vertebrae_body.nii.gz"
        
        if not vertebrae_body_file.exists():
            self.logger.warning("vertebrae_body.nii.gz not found, skipping vertebral body generation")
            return
        
        # Find individual vertebrae files
        vertebrae_files = []
        for file_path in segmentation_dir.glob("vertebrae_*.nii.gz"):
            if file_path.name != "vertebrae_body.nii.gz":
                vertebrae_files.append(file_path)
        
        for vertebrae_file in vertebrae_files:
            try:
                # Create output name by replacing 'vertebrae_' with 'vertebral_body_'
                output_name = vertebrae_file.name.replace('vertebrae_', 'vertebral_body_')
                output_file = target_dir / output_name
                
                self.mask_operator.compute_mask_overlap(
                    vertebrae_file, vertebrae_body_file, output_file
                )
                
                structure_name = output_name.replace('.nii.gz', '')
                results['structures_generated'].append(structure_name)
                self.logger.debug(f"Generated vertebral body overlap: {structure_name}")
                
            except Exception as e:
                error_msg = f"Failed to generate {vertebrae_file.name} overlap: {str(e)}"
                self.logger.error(error_msg)
                results['errors'].append(error_msg)
    
    def _generate_heart(self,
                       segmentation_dir: Path,
                       target_dir: Path,
                       results: Dict[str, Any]) -> None:
        """Generate heart structure by removing pulmonary artery."""
        heart_file = segmentation_dir / "heart.nii.gz"
        pulmonary_artery_file = segmentation_dir / "pulmonary_artery.nii.gz"
        output_file = target_dir / "heart.nii.gz"
        
        try:
            if heart_file.exists() and pulmonary_artery_file.exists():
                self.mask_operator.compute_mask_difference(
                    heart_file, pulmonary_artery_file, output_file
                )
                results['structures_generated'].append('heart')
                self.logger.debug("Generated heart structure (heart - pulmonary_artery)")
            elif heart_file.exists():
                # Copy heart as-is if pulmonary artery not available
                shutil.copy(heart_file, output_file)
                results['structures_copied'].append('heart')
                self.logger.debug("Copied heart structure (pulmonary_artery not available)")
            else:
                self.logger.warning("Heart structure not found")
                
        except Exception as e:
            error_msg = f"Failed to generate heart structure: {str(e)}"
            self.logger.error(error_msg)
            results['errors'].append(error_msg)
    
    def _generate_bronchia(self,
                          segmentation_dir: Path,
                          target_dir: Path,
                          results: Dict[str, Any]) -> None:
        """Generate bronchia structure by removing trachea."""
        lung_trachea_bronchia_file = segmentation_dir / "lung_trachea_bronchia.nii.gz"
        trachea_file = segmentation_dir / "trachea.nii.gz"
        output_file = target_dir / "bronchia.nii.gz"
        
        try:
            if lung_trachea_bronchia_file.exists() and trachea_file.exists():
                self.mask_operator.compute_mask_difference(
                    lung_trachea_bronchia_file, trachea_file, output_file
                )
                results['structures_generated'].append('bronchia')
                self.logger.debug("Generated bronchia structure (lung_trachea_bronchia - trachea)")
            else:
                self.logger.warning("Required files for bronchia generation not found")
                
        except Exception as e:
            error_msg = f"Failed to generate bronchia structure: {str(e)}"
            self.logger.error(error_msg)
            results['errors'].append(error_msg)
    
    def _copy_individual_structures(self,
                                   segmentation_dir: Path,
                                   target_dir: Path,
                                   results: Dict[str, Any]) -> None:
        """Copy individual structures without modification."""
        for structure_name in self.STRUCTURES_TO_COPY:
            src_file = segmentation_dir / f"{structure_name}.nii.gz"
            dst_file = target_dir / f"{structure_name}.nii.gz"
            
            try:
                if src_file.exists():
                    shutil.copy(src_file, dst_file)
                    results['structures_copied'].append(structure_name)
                    self.logger.debug(f"Copied structure: {structure_name}")
                else:
                    self.logger.debug(f"Structure not found (skipped): {structure_name}")
                    
            except Exception as e:
                error_msg = f"Failed to copy {structure_name}: {str(e)}"
                self.logger.error(error_msg)
                results['errors'].append(error_msg)
    
    def generate_custom_structure(self,
                                 segmentation_dir: Union[str, Path],
                                 output_file: Union[str, Path],
                                 components: List[str],
                                 operation: str = 'union') -> Dict[str, Any]:
        """
        Generate custom anatomical structure from specified components.
        
        Args:
            segmentation_dir: Directory containing segmentation masks
            output_file: Path for custom structure output
            components: List of component mask names (without .nii.gz)
            operation: Combination operation ('union', 'intersection', 'majority')
            
        Returns:
            Dict containing generation results
        """
        segmentation_dir = Path(segmentation_dir)
        output_file = Path(output_file)
        
        try:
            # Find component files
            component_files = []
            missing_components = []
            
            for component in components:
                component_file = segmentation_dir / f"{component}.nii.gz"
                if component_file.exists():
                    component_files.append(component_file)
                else:
                    missing_components.append(component)
            
            if not component_files:
                raise ValueError(f"No valid components found from: {components}")
            
            if missing_components:
                self.logger.warning(f"Missing components: {missing_components}")
            
            # Generate structure
            result = self.mask_operator.combine_masks(
                component_files, output_file, operation=operation
            )
            
            result['components_used'] = [f.name.replace('.nii.gz', '') for f in component_files]
            result['components_missing'] = missing_components
            
            self.logger.info(f"Generated custom structure: {output_file.name}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Failed to generate custom structure: {str(e)}")
            return {
                'status': 'error',
                'output_file': str(output_file),
                'error': str(e)
            }


# Convenience function for backward compatibility
def generate_target_structures(segmentation_dir: Union[str, Path],
                              target_dir: Union[str, Path]) -> None:
    """
    Simple function to generate target structures (backward compatibility).
    
    Args:
        segmentation_dir: Directory containing TotalSegmentator outputs
        target_dir: Directory for processed target structures
    """
    generator = TargetStructureGenerator()
    generator.generate_target_structures(segmentation_dir, target_dir)