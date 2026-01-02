# CheXsynth

**Synthetic Chest X-ray Generation from 3D CT Volumes**

CheXsynth is a Python package for generating synthetic chest radiographs from 3D CT volumes with projected segmentation labels. The package integrates TotalSegmentator for anatomical segmentation and advanced projection algorithms to create realistic synthetic X-rays.

## Features

- **DICOM to NIfTI Conversion**: Robust handling of medical imaging formats
- **TotalSegmentator Integration**: Automatic anatomical structure segmentation
- **CT-to-X-ray Projection**: Advanced algorithms for realistic X-ray synthesis
- **Segmentation Label Projection**: 3D-to-2D projection of anatomical labels
- **Flexible Pipeline**: Configurable processing workflows
- **Visualization Tools**: Built-in plotting and analysis utilities

## Installation

### From Source

```bash
git clone https://github.com/yourusername/chexsynth.git
cd CheXsynth
pip install -e .
```

### Dependencies

The package requires Python 3.8+ and several dependencies including:

- Core scientific packages (NumPy, SciPy, pandas)
- Medical imaging libraries (nibabel, pydicom, SimpleITK)
- TotalSegmentator for anatomical segmentation
- PyTorch for deep learning components
- VTK/PyVista for 3D processing and visualization

See `requirements.txt` for the complete list.

## Quick Start

```python
from chexsynth.core import CheXsynthPipeline

# Initialize the pipeline
pipeline = CheXsynthPipeline(config_path="config/default.yaml")

# Process a CT volume
pipeline.process_case(
    dicom_dir="/path/to/dicom/folder",
    output_dir="/path/to/output"
)
```

## Project Structure

```
CheXsynth/
├── chexsynth/              # Main package
│   ├── core/              # Core pipeline functionality
│   ├── processing/        # DICOM/NIfTI processing
│   ├── projection/        # CT-to-X-ray projection
│   ├── segmentation/      # TotalSegmentator integration
│   ├── utils/            # Utility functions
│   └── visualization/    # Plotting and analysis
├── config/               # Configuration files
├── data/                # Data directories
├── examples/            # Example scripts and notebooks
├── tests/               # Unit tests
└── docs/                # Documentation
```

## Usage Examples

### Basic Pipeline

```python
import os
from chexsynth.core import CheXsynthPipeline

# Set up paths
dicom_dir = "/path/to/ct/dicom"
output_dir = "/path/to/output"

# Run pipeline
pipeline = CheXsynthPipeline()
pipeline.run_complete_workflow(dicom_dir, output_dir)
```

### Custom Processing

```python
from chexsynth.processing import convert_dicom_to_nifti
from chexsynth.segmentation import TotalSegmentatorWrapper
from chexsynth.projection import DRRGenerator

# Convert DICOM to NIfTI
nifti_path = convert_dicom_to_nifti(dicom_dir, "output.nii.gz")

# Segment anatomical structures
segmentator = TotalSegmentatorWrapper()
masks = segmentator.segment(nifti_path, output_dir="segments/")

# Generate synthetic X-rays
drr_gen = DRRGenerator()
xray = drr_gen.project(nifti_path, angle="PA")
```

## Configuration

CheXsynth uses YAML configuration files to manage processing parameters. See `config/default.yaml` for available options.

## Contributing

We welcome contributions! Please see `CONTRIBUTING.md` for guidelines.

## License

This project is licensed under the MIT License - see the `LICENSE` file for details.

## Acknowledgments

- [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) for anatomical segmentation
- Medical imaging community for open-source tools and datasets

## Citation

If you use CheXsynth in your research, please cite:

```bibtex
@software{chexsynth,
  title={CheXsynth: Synthetic Chest X-ray Generation from 3D CT Volumes},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/chexsynth}
}
```