# CheXsynth

**Synthetic Chest X-ray Generation from 3D CT Volumes**

CheXsynth is a Python package for generating synthetic chest radiographs from 3D CT volumes with projected segmentation labels. The package integrates TotalSegmentator for comprehensive anatomical segmentation and DiffDRR for fast GPU-accelerated projection to create realistic synthetic X-rays.

## Features

- **NIfTI Processing Pipeline**: Streamlined workflow for medical imaging data
- **TotalSegmentator Integration**: 889 anatomical structures with automatic task selection
- **Fast GPU Projection**: DiffDRR-powered projection with PA/LR views
- **Comprehensive Segmentation**: Multiple tasks including organs, bones, vessels, and tissues
- **Volume Cropping**: Automatic body-region cropping with air value replacement
- **Target Structure Generation**: Clinically relevant structure combinations and post-processing

## Installation

### Conda Environment Setup (Recommended)

```bash
# Create conda environment
conda create -n chexsynth python=3.10
conda activate chexsynth

# Clone and install
git clone https://github.com/sergiosgatidis/chexsynth.git
cd CheXsynth
pip install -r requirements.txt
pip install -e .
```

### Key Dependencies

- **Python 3.8+** (tested with 3.10)
- **TotalSegmentator 2.12.0+**: Anatomical structure segmentation
- **DiffDRR 0.6.0+**: Fast GPU projection
- **PyTorch**: Deep learning backend
- **Medical imaging**: nibabel, SimpleITK
- **Scientific computing**: NumPy, SciPy, PIL

See `requirements.txt` for the complete dependency list.

## Quick Start

```python
from chexsynth.segmentation import SegmentationPipeline
from chexsynth.projection import ProjectionPipeline

# Process CT volume with segmentation
seg_pipeline = SegmentationPipeline()
result = seg_pipeline.process_nifti_case(
    nifti_file="/path/to/volume.nii.gz",
    output_dir="/path/to/output",
    case_id="case_001"
)

# Generate projections
proj_pipeline = ProjectionPipeline()
proj_result = proj_pipeline.project_case(
    ct_file="/path/to/output/cropped/cropped_ct.nii.gz",
    masks_dir="/path/to/output/cropped/",
    output_dir="/path/to/projections",
    view="PA"
)
```

## Project Structure

```
CheXsynth/
├── chexsynth/              # Main package
│   ├── segmentation/      # TotalSegmentator pipeline
│   │   ├── pipeline.py          # Complete segmentation workflow
│   │   ├── totalsegmentator.py  # TotalSegmentator wrapper
│   │   ├── mask_operations.py   # Mask combining operations
│   │   ├── crop_utils.py        # Volume cropping utilities
│   │   └── target_structures.py # Clinical structure generation
│   ├── projection/        # Fast projection pipeline
│   │   ├── pipeline.py          # Complete projection workflow
│   │   └── fast_projector.py    # DiffDRR wrapper
│   ├── core/              # Core functionality (placeholder)
│   ├── processing/        # Processing utilities (placeholder)
│   ├── utils/            # Utility functions
│   └── visualization/    # Plotting and analysis
├── scripts/              # Processing scripts
│   ├── segment_ctrate.py      # CT-RATE segmentation script
│   └── project_ctrate.py      # CT-RATE projection script
├── config/               # Configuration files
├── examples/             # Example usage
└── tests/               # Unit tests
```

## Usage Examples

### Processing CT-RATE Dataset

```bash
# Run complete segmentation pipeline
python scripts/segment_ctrate.py \
    --input-dir /path/to/ctrate/dataset \
    --output-dir /path/to/processed \
    --limit 10

# Generate PA projections
python scripts/project_ctrate.py \
    --input-dir /path/to/processed \
    --output-dir /path/to/projections/PA \
    --view PA

# Generate LR projections  
python scripts/project_ctrate.py \
    --input-dir /path/to/processed \
    --output-dir /path/to/projections/LR \
    --view LR
```

### Python API Usage

```python
from chexsynth.segmentation import SegmentationPipeline, TotalSegmentatorWrapper
from chexsynth.projection import ProjectionPipeline, FastProjector

# Custom segmentation
segmentator = TotalSegmentatorWrapper(device='cpu', fast=True)
result = segmentator.segment_file(
    input_file="volume.nii.gz",
    output_dir="segmentation/",
    task="total"
)

# Fast projection
projector = FastProjector(device='auto')
proj_result = projector.project_standard_view(
    input_file="cropped_ct.nii.gz",
    output_file="projection_PA.png", 
    view="PA"
)
```

## Configuration

CheXsynth uses YAML configuration files to manage processing parameters. See `config/ctrate_projection.yaml` for projection settings and examples in the scripts for segmentation configuration.

## Contributing

We welcome contributions! Please see `CONTRIBUTING.md` for guidelines.

## License

This project is licensed under the MIT License - see the `LICENSE` file for details.

## Acknowledgments

- [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) for comprehensive anatomical segmentation
- [DiffDRR](https://github.com/eigenvivek/DiffDRR) for fast GPU-accelerated projection
- [CT-RATE](https://www.nature.com/articles/s41597-023-02174-3) dataset for chest CT data
- Medical imaging community for open-source tools and datasets

## Citation

If you use CheXsynth in your research, please cite:

```bibtex
@software{chexsynth,
  title={CheXsynth: Synthetic Chest X-ray Generation from 3D CT Volumes},
  author={Your Name},
  year={2026},
  url={https://github.com/sergiosgatidis/chexsynth}
}
```