"""Analytical epipolar parallax equations and depth-evaluation metrics used in SideStep."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EpipolarBudget:
    """Analytical parallax sensitivity for a given camera geometry and relative depth error."""

    focal_px: float
    baseline_m: float
    depth_m: float
    rel_depth_error: float
    pose_error_px: float
    depth_shift_px: float
    snr: float
    min_resolvable_gap_px: float


@dataclass(frozen=True)
class DepthMetrics:
    """Multi-axis geometric depth accuracy evaluated against held-out laser ground truth."""

    valid_points: int
    within_5pct: float
    within_2pct: float
    gap_rate: float
    scale_adjusted_5pct: float
    optimal_scale: float


def epipolar_depth_shift_px(
    focal_px: float,
    baseline_m: float,
    depth_m: float,
    rel_error: float,
) -> float:
    """Compute epipolar pixel shift Δu ≈ f * (B / z) * ε for a relative depth error ε = Δz / z."""
    if depth_m <= 0:
        raise ValueError("depth_m must be strictly positive")
    if focal_px <= 0 or baseline_m < 0 or rel_error < 0:
        raise ValueError("focal_px must be positive; baseline_m and rel_error must be non-negative")
    return focal_px * (baseline_m / depth_m) * rel_error


def pose_depth_snr(depth_shift_px: float, pose_error_px: float) -> float:
    """Signal-to-noise ratio comparing depth parallax shift against camera pose reprojection error."""
    if pose_error_px <= 0:
        raise ValueError("pose_error_px must be strictly positive")
    return depth_shift_px / pose_error_px


def min_resolvable_gap_px(edge_shift_px: float) -> float:
    """Minimum image-space gap width (2 * Δu_edge) required so two edges do not merge under side-stepping."""
    if edge_shift_px < 0:
        raise ValueError("edge_shift_px must be non-negative")
    return 2.0 * edge_shift_px


def epipolar_budget(
    focal_px: float = 530.0,
    baseline_m: float = 0.11,
    depth_m: float = 2.0,
    rel_depth_error: float = 0.05,
    pose_error_px: float = 5.24,
) -> EpipolarBudget:
    """Compute the full SideStep epipolar signal-to-noise and gap-collapse budget."""
    shift = epipolar_depth_shift_px(focal_px, baseline_m, depth_m, rel_depth_error)
    return EpipolarBudget(
        focal_px=focal_px,
        baseline_m=baseline_m,
        depth_m=depth_m,
        rel_depth_error=rel_depth_error,
        pose_error_px=pose_error_px,
        depth_shift_px=shift,
        snr=pose_depth_snr(shift, pose_error_px),
        min_resolvable_gap_px=min_resolvable_gap_px(shift),
    )


def compute_depth_metrics(pred: np.ndarray, gt: np.ndarray) -> DepthMetrics:
    """Evaluate predicted depths against held-out laser ground truth (missing pred <= 0 counts as error)."""
    pred_arr = np.asarray(pred, dtype=np.float64).ravel()
    gt_arr = np.asarray(gt, dtype=np.float64).ravel()
    if pred_arr.shape != gt_arr.shape:
        raise ValueError("pred and gt must have identical shapes")

    valid_gt = np.isfinite(gt_arr) & (gt_arr > 0)
    n_valid = int(np.sum(valid_gt))
    if n_valid == 0:
        raise ValueError("gt contains no valid positive depth points")

    p = pred_arr[valid_gt]
    g = gt_arr[valid_gt]
    has_pred = np.isfinite(p) & (p > 0)
    gaps = 1.0 - float(np.mean(has_pred))

    rel = np.full(n_valid, np.inf, dtype=np.float64)
    rel[has_pred] = np.abs(p[has_pred] - g[has_pred]) / g[has_pred]

    within_5 = float(np.mean(rel <= 0.05))
    within_2 = float(np.mean(rel <= 0.02))

    if np.any(has_pred):
        opt_scale = float(np.median(g[has_pred] / p[has_pred]))
        rel_scaled = np.full(n_valid, np.inf, dtype=np.float64)
        rel_scaled[has_pred] = np.abs(p[has_pred] * opt_scale - g[has_pred]) / g[has_pred]
        scaled_5 = float(np.mean(rel_scaled <= 0.05))
    else:
        opt_scale = 1.0
        scaled_5 = 0.0

    return DepthMetrics(
        valid_points=n_valid,
        within_5pct=within_5,
        within_2pct=within_2,
        gap_rate=gaps,
        scale_adjusted_5pct=scaled_5,
        optimal_scale=opt_scale,
    )
