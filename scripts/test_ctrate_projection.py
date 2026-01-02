#!/usr/bin/env python3
"""
Test script for CT-RATE projection pipeline.

This script helps test the projection functionality with a few sample cases.
"""

import sys
from pathlib import Path

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent))

from scripts.project_ctrate import CTRateProjector


def test_projection_pipeline():
    """Test the projection pipeline with sample cases."""
    # Example usage - you'll need to adjust these paths
    input_dir = "/path/to/cropped/ctrate/data"  # Output from segment_ctrate.py
    output_dir = "/tmp/test_ctrate_projections"
    
    print("Testing CT-RATE projection pipeline...")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    
    # Test PA projection
    print("\n=== Testing PA Projection ===")
    try:
        projector_pa = CTRateProjector(
            base_dir=input_dir,
            output_dir=f"{output_dir}/PA",
            projection_view='PA'
        )
        
        # Process just a few cases for testing
        projector_pa.process_all_cases(max_workers=2, limit=2)
        
        # Show stats
        stats = projector_pa.get_processing_stats()
        print(f"PA Projection Stats: {stats}")
        
    except Exception as e:
        print(f"Error testing PA projection: {e}")
    
    # Test LR projection
    print("\n=== Testing LR Projection ===")
    try:
        projector_lr = CTRateProjector(
            base_dir=input_dir,
            output_dir=f"{output_dir}/LR",
            projection_view='LR'
        )
        
        # Process just a few cases for testing
        projector_lr.process_all_cases(max_workers=2, limit=2)
        
        # Show stats
        stats = projector_lr.get_processing_stats()
        print(f"LR Projection Stats: {stats}")
        
    except Exception as e:
        print(f"Error testing LR projection: {e}")
    
    print("\nTest complete!")


def show_usage():
    """Show usage examples."""
    print("CT-RATE Projection Script Usage Examples:")
    print()
    print("1. Create PA projections from cropped data:")
    print("   python project_ctrate.py --input-dir /path/to/cropped/data --output-dir /output/PA --view PA --workers 8")
    print()
    print("2. Create LR projections:")
    print("   python project_ctrate.py --input-dir /path/to/cropped/data --output-dir /output/LR --view LR --workers 8")
    print()
    print("3. Test with limited cases:")
    print("   python project_ctrate.py --input-dir /path/to/cropped/data --output-dir /test/output --view PA --limit 5")
    print()
    print("4. Check processing statistics:")
    print("   python project_ctrate.py --input-dir /path/to/cropped/data --output-dir /output/PA --stats")
    print()
    print("5. Use custom configuration:")
    print("   python project_ctrate.py --input-dir /path/to/cropped/data --output-dir /output --view PA --config config/projection.yaml")


if __name__ == '__main__':
    show_usage()
    
    # Uncomment the line below to run the test (after updating paths)
    # test_projection_pipeline()