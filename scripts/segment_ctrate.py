#!/usr/bin/env python3
"""
CT-RATE Dataset Segmentation Processing Script

This script processes the CT-RATE dataset using the modular CheXsynth segmentation pipeline.
It handles the complete workflow from NIfTI files through segmentation, target structure 
generation, and cropping.

Dataset Structure:
CT-RATE dataset contains NIfTI files in nested directories:
/dataset/train_fixed/case_id/subdir/file.nii.gz

Processing Steps:
1. Discover and validate NIfTI files
2. Segment anatomical structures using TotalSegmentator
3. Generate target clinical structures
4. Crop volumes to body region
5. Quality control and validation
"""

import os
import sys
import logging
import glob
from pathlib import Path
from typing import List, Dict, Any
import nibabel as nib

# Add the project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from chexsynth.segmentation import SegmentationPipeline


class CTRateProcessor:
    """
    Processor for CT-RATE dataset using CheXsynth segmentation pipeline.
    """
    
    def __init__(self, 
                 dataset_base_path: str,
                 output_base_path: str,
                 config: Dict[str, Any] = None):
        """
        Initialize CT-RATE processor.
        
        Args:
            dataset_base_path: Base path to CT-RATE dataset
            output_base_path: Base path for processed outputs
            config: Optional configuration for segmentation pipeline
        """
        self.dataset_base_path = Path(dataset_base_path)
        self.output_base_path = Path(output_base_path)
        
        # Default configuration optimized for CT-RATE
        self.config = {
            'dicom': {
                'compression': True,
                'force_reconvert': False
            },
            'segmentation': {
                'device': 'auto',
                'fast': True,
                'roi_subset': None,
                'tasks': ['total']  # Use 'total' task for comprehensive segmentation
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
        
        # Initialize pipeline
        self.pipeline = SegmentationPipeline(self.config)
        
        # Setup logging
        self.logger = self._setup_logging()
        
        # Define output directories
        self.output_dirs = self._setup_output_directories()
        
    def _update_config(self, base_config: Dict[str, Any], update_config: Dict[str, Any]) -> None:
        """Recursively update configuration dictionary."""
        for key, value in update_config.items():
            if key in base_config and isinstance(base_config[key], dict) and isinstance(value, dict):
                self._update_config(base_config[key], value)
            else:
                base_config[key] = value
    
    def _setup_logging(self) -> logging.Logger:
        """Setup logging for CT-RATE processing."""
        # Create logs directory
        log_dir = self.output_base_path / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_dir / "ctrate_processing.log"),
                logging.StreamHandler()
            ]
        )
        
        return logging.getLogger(__name__)
    
    def _setup_output_directories(self) -> Dict[str, Path]:
        """Create and return output directory structure."""
        output_dirs = {
            'segmentations': self.output_base_path / "segmentations",
            'target_structures': self.output_base_path / "target_structures", 
            'cropped': self.output_base_path / "cropped",
            'logs': self.output_base_path / "logs",
            'reports': self.output_base_path / "reports"
        }
        
        # Create all output directories
        for dir_path in output_dirs.values():
            dir_path.mkdir(parents=True, exist_ok=True)
            
        return output_dirs
    
    def discover_nifti_files(self) -> List[Dict[str, str]]:
        """
        Discover all NIfTI files in the CT-RATE dataset.
        
        Returns:
            List of dictionaries with case info and file paths
        """
        self.logger.info(f"Discovering NIfTI files in {self.dataset_base_path}")
        
        if not self.dataset_base_path.exists():
            raise FileNotFoundError(f"Dataset path not found: {self.dataset_base_path}")
        
        nifti_cases = []
        
        # Find all case directories
        case_dirs = [d for d in self.dataset_base_path.iterdir() 
                    if d.is_dir() and not d.name.startswith('.')]
        
        for case_dir in sorted(case_dirs):
            case_id = case_dir.name
            
            # Find subdirectories within case directory
            subdirs = [d for d in case_dir.iterdir() if d.is_dir()]
            
            if not subdirs:
                self.logger.warning(f"No subdirectories found in {case_dir}")
                continue
                
            # Look for NIfTI files in subdirectories
            for subdir in subdirs:
                nifti_files = list(subdir.glob("*.nii.gz"))
                
                for nifti_file in nifti_files:
                    nifti_cases.append({
                        'case_id': case_id,
                        'nifti_path': str(nifti_file),
                        'subdir': subdir.name
                    })
        
        self.logger.info(f"Found {len(nifti_cases)} NIfTI files in {len(case_dirs)} case directories")
        
        return nifti_cases
    
    def validate_nifti_file(self, nifti_path: str) -> bool:
        """
        Validate a NIfTI file for processing.
        
        Args:
            nifti_path: Path to NIfTI file
            
        Returns:
            True if file is valid for processing
        """
        try:
            img = nib.load(nifti_path)
            data = img.get_fdata()
            
            # Basic validation checks
            if data.size == 0:
                self.logger.warning(f"Empty NIfTI file: {nifti_path}")
                return False
                
            if len(data.shape) != 3:
                self.logger.warning(f"Not a 3D volume: {nifti_path} (shape: {data.shape})")
                return False
                
            # Check for reasonable CT value range
            data_min, data_max = data.min(), data.max()
            if data_max - data_min < 100:  # Very narrow range might indicate issues
                self.logger.warning(f"Narrow intensity range: {nifti_path} ({data_min:.1f} to {data_max:.1f})")
                
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to validate NIfTI file {nifti_path}: {str(e)}")
            return False
    
    def validate_chest_anatomy(self, segmentation_dir: Path) -> bool:
        """
        Check if CT volume contains chest anatomy by validating sternum segmentation.
        
        This method verifies that the CT scan is actually of the chest region by
        checking for the presence of a valid sternum mask. The sternum is a key
        anatomical structure in chest CT scans, so its absence indicates the 
        volume may not contain chest anatomy or segmentation failed.
        
        Args:
            segmentation_dir: Directory containing segmentation masks
            
        Returns:
            True if sternum mask is present and contains segmented anatomy,
            indicating the CT volume is of the chest region
        """
        sternum_mask_path = segmentation_dir / "sternum.nii.gz"
        
        if not sternum_mask_path.exists():
            self.logger.warning(f"Sternum mask not found: {sternum_mask_path}")
            return False
            
        try:
            sternum_img = nib.load(str(sternum_mask_path))
            sternum_data = sternum_img.get_fdata()
            
            if sternum_data.sum() == 0:
                self.logger.warning(f"Empty sternum mask: {sternum_mask_path}")
                return False
                
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to check sternum mask {sternum_mask_path}: {str(e)}")
            return False
    
    def process_single_case(self, case_info: Dict[str, str], skip_existing: bool = True) -> Dict[str, Any]:
        """
        Process a single CT-RATE case.
        
        Args:
            case_info: Dictionary with case_id and nifti_path
            skip_existing: Skip processing if output already exists
            
        Returns:
            Processing results dictionary
        """
        case_id = case_info['case_id']
        nifti_path = case_info['nifti_path']
        
        self.logger.info(f"\n→ Processing case: {case_id}")
        
        # Check if already processed
        case_output_dir = self.output_dirs['cropped'] / case_id
        if skip_existing and case_output_dir.exists():
            self.logger.info(f"   Skipping {case_id} - already processed")
            return {'case_id': case_id, 'status': 'skipped', 'reason': 'already_processed'}
        
        # Validate input file
        if not self.validate_nifti_file(nifti_path):
            return {'case_id': case_id, 'status': 'failed', 'reason': 'invalid_nifti'}
        
        try:
            # Process using segmentation pipeline
            result = self.pipeline.process_nifti_case(
                nifti_file=nifti_path,
                output_dir=self.output_dirs['segmentations'] / case_id,
                case_id=case_id
            )
            
            # Quality control: verify this is a chest CT scan
            if result['status'] == 'completed':
                segmentation_dir = self.output_dirs['segmentations'] / case_id / "segmentation"
                if not self.validate_chest_anatomy(segmentation_dir):
                    self.logger.warning(f"Quality control failed for {case_id} - CT may not contain chest anatomy")
                    result['quality_warning'] = 'no_chest_anatomy'
            
            return result
            
        except Exception as e:
            self.logger.error(f"Failed to process case {case_id}: {str(e)}")
            return {
                'case_id': case_id,
                'status': 'failed',
                'error': str(e)
            }
    
    def process_all_cases(self, skip_existing: bool = True, max_cases: int = None) -> Dict[str, Any]:
        """
        Process all cases in the CT-RATE dataset.
        
        Args:
            skip_existing: Skip cases that are already processed
            max_cases: Maximum number of cases to process (None for all)
            
        Returns:
            Overall processing results
        """
        # Discover all cases
        nifti_cases = self.discover_nifti_files()
        
        if max_cases:
            nifti_cases = nifti_cases[:max_cases]
            
        self.logger.info(f"Starting batch processing of {len(nifti_cases)} cases")
        
        results = {
            'total_cases': len(nifti_cases),
            'completed': 0,
            'failed': 0,
            'skipped': 0,
            'quality_warnings': 0,
            'case_results': {},
            'failed_cases': [],
            'quality_warning_cases': []
        }
        
        for i, case_info in enumerate(nifti_cases, 1):
            case_id = case_info['case_id']
            
            self.logger.info(f"\nProgress: {i}/{len(nifti_cases)} cases")
            
            try:
                result = self.process_single_case(case_info, skip_existing)
                results['case_results'][case_id] = result
                
                # Update counters
                if result['status'] == 'completed':
                    results['completed'] += 1
                    if 'quality_warning' in result:
                        results['quality_warnings'] += 1
                        results['quality_warning_cases'].append(case_id)
                elif result['status'] == 'failed':
                    results['failed'] += 1
                    results['failed_cases'].append(case_id)
                elif result['status'] == 'skipped':
                    results['skipped'] += 1
                    
            except Exception as e:
                self.logger.error(f"Unexpected error processing {case_id}: {str(e)}")
                results['failed'] += 1
                results['failed_cases'].append(case_id)
                results['case_results'][case_id] = {
                    'case_id': case_id,
                    'status': 'failed',
                    'error': str(e)
                }
        
        # Generate summary report
        self.generate_processing_report(results)
        
        return results
    
    def generate_processing_report(self, results: Dict[str, Any]) -> None:
        """Generate a processing summary report."""
        report_path = self.output_dirs['reports'] / "processing_summary.txt"
        
        with open(report_path, 'w') as f:
            f.write("CT-RATE Dataset Processing Summary\n")
            f.write("=" * 40 + "\n\n")
            
            f.write(f"Total cases: {results['total_cases']}\n")
            f.write(f"Completed: {results['completed']}\n")
            f.write(f"Failed: {results['failed']}\n") 
            f.write(f"Skipped: {results['skipped']}\n")
            f.write(f"Quality warnings: {results['quality_warnings']}\n\n")
            
            if results['failed_cases']:
                f.write("Failed cases:\n")
                for case in results['failed_cases']:
                    f.write(f"  - {case}\n")
                f.write("\n")
                
            if results['quality_warning_cases']:
                f.write("Quality warning cases:\n")
                for case in results['quality_warning_cases']:
                    f.write(f"  - {case}\n")
        
        self.logger.info(f"Processing report saved to: {report_path}")


def main():
    """Main processing function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='CT-RATE segmentation processing pipeline')
    parser.add_argument('--input-dir', required=True, help='Input directory containing CT-RATE data')
    parser.add_argument('--output-dir', required=True, help='Output directory for processed data')
    parser.add_argument('--limit', type=int, help='Limit number of cases to process (for testing)')
    parser.add_argument('--workers', type=int, default=4, help='Number of parallel workers')
    parser.add_argument('--skip-existing', action='store_true', default=True, help='Skip already processed cases')
    
    args = parser.parse_args()
    
    # Custom configuration for CT-RATE processing
    config = {
        'segmentation': {
            'device': 'cpu',  # Use CPU to avoid CUDA memory issues
            'fast': True,     # Fast mode for compatible tasks
            'tasks': ["total", "body", "vertebrae_body", "tissue_types", "heartchambers_highres", "lung_vessels", "lung_nodules"] # All needed masks
        },
        'cropping': {
            'enabled': True,
            'air_value': -1024.0,
            'margin': 10
        }
    }
    
    # Initialize processor
    processor = CTRateProcessor(
        dataset_base_path=args.input_dir,
        output_base_path=args.output_dir,
        config=config
    )
    
    # Process all cases
    results = processor.process_all_cases(
        skip_existing=args.skip_existing,
        max_cases=args.limit
    )
    
    # Print summary
    print(f"\n{'='*50}")
    print("PROCESSING COMPLETE")
    print(f"{'='*50}")
    print(f"Total cases: {results['total_cases']}")
    print(f"Completed: {results['completed']}")
    print(f"Failed: {results['failed']}")
    print(f"Skipped: {results['skipped']}")
    print(f"Quality warnings: {results['quality_warnings']}")
    
    if results['failed'] > 0:
        print(f"\nFailed cases: {', '.join(results['failed_cases'][:10])}")
        if len(results['failed_cases']) > 10:
            print(f"... and {len(results['failed_cases']) - 10} more")


if __name__ == "__main__":
    main()