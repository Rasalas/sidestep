"""SideStep: Walkable <10 MB 3D Gaussian scenes & epipolar parallax diagnostics."""

from .physics import (
    DepthMetrics,
    EpipolarBudget,
    compute_depth_metrics,
    epipolar_depth_shift_px,
    epipolar_budget,
    min_resolvable_gap_px,
    pose_depth_snr,
)
from .spz import SpzInfo, inspect_spz

__all__ = [
    "DepthMetrics",
    "EpipolarBudget",
    "SpzInfo",
    "compute_depth_metrics",
    "epipolar_budget",
    "epipolar_depth_shift_px",
    "inspect_spz",
    "min_resolvable_gap_px",
    "pose_depth_snr",
]
__version__ = "0.1.0"
