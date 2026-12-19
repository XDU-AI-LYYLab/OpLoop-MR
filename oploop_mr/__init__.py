"""OpLoop-MR: Operator-Conditioned Weight-Shared Unfolding for Multi-Coil MRI Reconstruction."""
from __future__ import annotations

from .model import OpLoopMR, OpLoopMRConfig, build_oploop_mr, set_module_channels_last
from .modules import (
    CoarseSpectralBlock,
    FourWaySSM2D,
    FullResFiLMBlock,
    HaarWavelet2D,
    OperatorScheduler,
    SpectralRegularizer,
    SphericalCoilCalibrator,
    UnmeasuredKSpaceRefiner,
    WaveletJointNorm,
    WaveletSSMRestorer,
    haar_dwt2,
    haar_iwt2,
)
from .physics import (
    center_to_uncentered_kspace,
    complex_abs,
    compute_density_norm_scale,
    compute_reference_sensitivity_maps,
    compute_sampling_psf,
    csm_alignment_metrics,
    estimate_acs_sensitivity_maps,
    fft2_uncentered,
    fft2c,
    global_coil_phasor,
    ifft2_uncentered,
    ifft2c,
    multicoil_adjoint,
    multicoil_forward,
    ortho_coil_projection,
    preconditioned_cg,
    uncentered_to_center_kspace,
    unit_phasor,
)
from .scan import (
    HAS_TRITON,
    fast_assoc_scan,
    fused_nhwc_4way_scan,
    pytorch_assoc_scan,
    pytorch_nhwc_4way_scan,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    # Model & configuration
    "OpLoopMRConfig",
    "OpLoopMR",
    "build_oploop_mr",
    "set_module_channels_last",
    # Core architectural modules
    "OperatorScheduler",
    "HaarWavelet2D",
    "WaveletJointNorm",
    "FourWaySSM2D",
    "CoarseSpectralBlock",
    "FullResFiLMBlock",
    "UnmeasuredKSpaceRefiner",
    "WaveletSSMRestorer",
    "SphericalCoilCalibrator",
    "SpectralRegularizer",
    "haar_dwt2",
    "haar_iwt2",
    # Multi-coil physics operators
    "fft2c",
    "ifft2c",
    "fft2_uncentered",
    "ifft2_uncentered",
    "center_to_uncentered_kspace",
    "uncentered_to_center_kspace",
    "complex_abs",
    "unit_phasor",
    "global_coil_phasor",
    "multicoil_forward",
    "multicoil_adjoint",
    "compute_sampling_psf",
    "estimate_acs_sensitivity_maps",
    "compute_reference_sensitivity_maps",
    "csm_alignment_metrics",
    "compute_density_norm_scale",
    "ortho_coil_projection",
    "preconditioned_cg",
    # Linear SSM scan
    "HAS_TRITON",
    "pytorch_assoc_scan",
    "fast_assoc_scan",
    "pytorch_nhwc_4way_scan",
    "fused_nhwc_4way_scan",
]
