#!/usr/bin/env python3
"""
Example script to test CT-RATE processing on a small subset.

This script demonstrates how to use the CTRateProcessor for testing
and development purposes with a limited number of cases.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.segment_ctrate import CTRateProcessor


def test_ctrate_processing():
    """Test CT-RATE processing on a small subset."""
    
    # Configuration for testing
    DATASET_PATH = "/mnt/SSD1/CT-RATE/dataset/data_volumes/dataset/train_fixed"
    OUTPUT_PATH = "/mnt/SSD2/CT-RATE/test_processed_chexsynth"
    
    # Test configuration
    config = {
        'segmentation': {
            'device': 'gpu',
            'fast': True,
            'tasks': ['total']
        },
        'cropping': {
            'enabled': True,
            'air_value': -1024.0,
            'margin': 10
        }
    }
    
    print("Initializing CT-RATE processor for testing...")
    processor = CTRateProcessor(
        dataset_base_path=DATASET_PATH,
        output_base_path=OUTPUT_PATH,
        config=config
    )
    
    print("\nDiscovering cases...")
    cases = processor.discover_nifti_files()
    print(f"Found {len(cases)} total cases")
    
    if cases:
        print(f"\nExample case: {cases[0]}")
        
        # Test processing on first case only
        print("\nTesting processing on first case...")
        result = processor.process_single_case(cases[0], skip_existing=False)
        print(f"Result: {result}")
        
        # Test batch processing on first 3 cases
        print("\nTesting batch processing on first 3 cases...")
        results = processor.process_all_cases(
            skip_existing=True,
            max_cases=3
        )
        
        print(f"\nBatch processing results:")
        print(f"Completed: {results['completed']}")
        print(f"Failed: {results['failed']}")
        print(f"Skipped: {results['skipped']}")
        
    else:
        print("No cases found! Check dataset path.")


if __name__ == "__main__":
    test_ctrate_processing()