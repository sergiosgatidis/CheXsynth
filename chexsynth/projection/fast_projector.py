"""
Fast projection utilities for medical image volumes using DiffDRR.

This module provides functionality for generating digitally reconstructed radiographs (DRRs)
from 3D CT volumes using the DiffDRR library for fast GPU-accelerated projection.
"""

import logging
from typing import Union, Optional, Tuple, Dict, Any, List
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from diffdrr.data import read
from diffdrr.drr import DRR


def normalize_to_uint8(
    img: np.ndarray,
    clip_values: Optional[Tuple[float, float]] = None,
    normalize_method: str = "uint8",
) -> np.ndarray:
    """
    Normalize image to uint8 using min-max scaling.
    
    Args:
        img: Input image array
        clip_values: Optional min/max clip range to apply before normalization
        normalize_method: Either `uint8` or `minmax`
        
    Returns:
        Normalized uint8 image array
    """
    img_processed = img.astype(np.float32, copy=True)
    if clip_values is not None:
        clip_min, clip_max = clip_values
        img_processed = np.clip(img_processed, clip_min, clip_max)

    method = normalize_method.lower()
    if method not in {"uint8", "minmax"}:
        raise ValueError(f"Unsupported normalize_method: {normalize_method}")

    img_min = float(img_processed.min())
    img_max = float(img_processed.max())
    
    if img_max == img_min:
        return np.zeros_like(img_processed, dtype=np.uint8)  # Avoid divide by zero

    # Normalize to [0, 255]
    img_norm = (img_processed - img_min) / (img_max - img_min) * 255
    img_norm = np.clip(img_norm, 0, 255)
    return img_norm.astype(np.uint8)


class FastProjector:
    """
    Fast projection of CT volumes using DiffDRR for generating digitally reconstructed radiographs.
    
    Provides GPU-accelerated projection with configurable parameters for medical imaging applications.
    """
    
    # Standard projection angles
    STANDARD_PROJECTIONS = {
        'PA': {'alpha': 0, 'beta': 0, 'gamma': 0},       # Posterior-Anterior (preferred)
        #'AP': {'alpha': 0, 'beta': 180, 'gamma': -90},   # Anterior-Posterior  
        'LR': {'alpha': 0, 'beta': 0, 'gamma': 1.5708},  # Left-to-Right (preferred) - pi/2 radians
        #'RL': {'alpha': 0, 'beta': 90, 'gamma': -90},    # Right-to-Left
    }
    
    def __init__(self,
                 device: str = "auto",
                 sdd: float = 1800.0,
                 height: int = 896,
                 width: Optional[int] = None,
                 delx: float = 0.5,
                 renderer: str = "trilinear",
                 bone_attenuation_multiplier: float = 2.0,
                 n_points: int = 500,
                 clip_values: Optional[Tuple[float, float]] = None,
                 normalize_method: str = "uint8",
                 standard_projections: Optional[Dict[str, Dict[str, float]]] = None):
        """
        Initialize fast projector.
        
        Args:
            device: Device to use ("cpu", "cuda", or "auto")
            sdd: Source-to-detector distance in mm
            height: Height of output DRR (width will be same if not specified)
            width: Optional output DRR width
            delx: Pixel spacing in mm
            renderer: Rendering method ("trilinear" or "siddon")
            bone_attenuation_multiplier: Multiplier for bone attenuation
            n_points: Number of points for ray casting
            clip_values: Optional preprocessing clip range
            normalize_method: Output normalization method
            standard_projections: Optional standard view angles in radians
        """
        self.device = self._resolve_device(device)
        self.sdd = sdd
        self.height = height
        self.width = width
        self.delx = delx
        self.renderer = renderer
        self.bone_attenuation_multiplier = bone_attenuation_multiplier
        self.n_points = n_points
        self.clip_values = tuple(clip_values) if clip_values is not None else None
        self.normalize_method = normalize_method
        self.standard_projections = {
            view.upper(): {
                'alpha': float(angles['alpha']),
                'beta': float(angles['beta']),
                'gamma': float(angles['gamma'])
            }
            for view, angles in (standard_projections or self.STANDARD_PROJECTIONS).items()
        }
        
        self.logger = logging.getLogger(__name__)
        
    def _resolve_device(self, device: str) -> torch.device:
        """Resolve device string to torch device."""
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)
    
    def project_volume(self,
                      input_file: Union[str, Path],
                      output_file: Union[str, Path],
                      alpha: float = 0,
                      beta: float = 0, 
                      gamma: float = -90,
                      is_mask: bool = False,
                      orientation: str = "AP",
                      source_position: Optional[Tuple[float, float, float]] = None,
                      jpeg_quality: int = 95) -> Dict[str, Any]:
        """
        Project a 3D volume to generate a 2D DRR image.
        
        Args:
            input_file: Path to input NIfTI file
            output_file: Path for output PNG file
            alpha, beta, gamma: Rotation angles in radians (Euler angles)
            is_mask: Whether input is a binary mask
            orientation: Volume orientation ("AP", "PA", etc.)
            source_position: Custom source position (x, y, z)
            jpeg_quality: JPEG quality when saving .jpg/.jpeg outputs
            
        Returns:
            Dict containing projection results and metadata
        """
        input_file = Path(input_file)
        output_file = Path(output_file)
        
        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")
        
        # Create output directory
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            self.logger.info(f"Projecting volume: {input_file} -> {output_file}")
            
            # Load volume using DiffDRR
            subject = read(
                str(input_file),
                labels=None,
                orientation=orientation,
                bone_attenuation_multiplier=self.bone_attenuation_multiplier,
            )
            
            # Initialize DRR projector
            drr = DRR(
                subject=subject,
                sdd=self.sdd,
                height=self.height,
                delx=self.delx,
                width=self.width,
                renderer=self.renderer
            ).to(self.device)
            
            # Set up projection geometry
            if source_position is None:
                source_position = (0.0, 1350.0, 0.0)  # Default source position
            
            # Angles are already expressed in radians.
            rot = torch.tensor([[alpha, beta, gamma]], device=self.device, dtype=torch.float32)
            xyz = torch.tensor([list(source_position)], device=self.device, dtype=torch.float32)
            
            # Generate projection
            with torch.no_grad():
                img = drr(rot, xyz, parameterization="euler_angles", convention="ZXY", n_points=self.n_points)
            
            # Process output image
            img_np = img.cpu().numpy()[0, 0]  # Remove batch and channel dimensions
            img_normalized = normalize_to_uint8(
                img_np,
                clip_values=self.clip_values,
                normalize_method=self.normalize_method,
            )
            
            # Apply mask processing if needed
            if is_mask:
                img_normalized[img_normalized > 10] = 255
            
            # Save image
            img_pil = Image.fromarray(img_normalized)
            save_kwargs = {}
            if output_file.suffix.lower() in {'.jpg', '.jpeg'}:
                save_kwargs['quality'] = jpeg_quality
            img_pil.save(str(output_file), **save_kwargs)
            
            # Calculate statistics
            file_size = output_file.stat().st_size
            
            self.logger.info(f"Projection completed: {output_file} ({file_size} bytes)")
            
            return {
                'status': 'success',
                'input_file': str(input_file),
                'output_file': str(output_file),
                'projection_angles': {'alpha': alpha, 'beta': beta, 'gamma': gamma},
                'source_position': source_position,
                'output_size': img_normalized.shape,
                'file_size': file_size,
                'device_used': str(self.device),
                'is_mask': is_mask,
                'normalize_method': self.normalize_method,
                'clip_values': self.clip_values,
            }
            
        except Exception as e:
            self.logger.error(f"Projection failed for {input_file}: {str(e)}")
            raise ValueError(f"Volume projection failed: {str(e)}")
    
    def project_standard_view(self,
                             input_file: Union[str, Path],
                             output_file: Union[str, Path],
                             view: str,
                             is_mask: bool = False,
                             jpeg_quality: int = 95) -> Dict[str, Any]:
        """
        Project volume using standard clinical view angles.
        
        Args:
            input_file: Path to input NIfTI file
            output_file: Path for output PNG file
            view: Standard view name from the configured standard projections
            is_mask: Whether input is a binary mask
            jpeg_quality: JPEG quality when saving .jpg/.jpeg outputs
            
        Returns:
            Dict containing projection results
        """
        view = view.upper()
        if view not in self.standard_projections:
            raise ValueError(f"Unknown view: {view}. Available: {list(self.standard_projections.keys())}")
        
        angles = self.standard_projections[view]
        
        return self.project_volume(
            input_file=input_file,
            output_file=output_file,
            alpha=angles['alpha'],
            beta=angles['beta'],
            gamma=angles['gamma'],
            is_mask=is_mask,
            jpeg_quality=jpeg_quality
        )
    
    def project_batch(self,
                     input_files: List[Union[str, Path]],
                     output_dir: Union[str, Path],
                     view: str = 'PA',
                     is_mask_list: Optional[List[bool]] = None,
                     continue_on_error: bool = True) -> Dict[str, Dict[str, Any]]:
        """
        Project multiple volumes using the same view parameters.
        
        Args:
            input_files: List of input NIfTI file paths
            output_dir: Output directory for projections
            view: Standard view name or custom angles
            is_mask_list: List indicating which files are masks
            continue_on_error: Continue processing if one file fails
            
        Returns:
            Dict mapping input files to projection results
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if is_mask_list is None:
            is_mask_list = [False] * len(input_files)
        
        if len(is_mask_list) != len(input_files):
            raise ValueError("is_mask_list length must match input_files length")
        
        results = {}
        
        for input_file, is_mask in zip(input_files, is_mask_list):
            input_path = Path(input_file)
            output_file = output_dir / f"{input_path.stem}.png"
            
            try:
                result = self.project_standard_view(
                    input_file=input_path,
                    output_file=output_file,
                    view=view,
                    is_mask=is_mask
                )
                results[str(input_path)] = result
                
            except Exception as e:
                error_result = {
                    'status': 'error',
                    'input_file': str(input_path),
                    'error': str(e)
                }
                results[str(input_path)] = error_result
                
                if not continue_on_error:
                    break
                    
        return results