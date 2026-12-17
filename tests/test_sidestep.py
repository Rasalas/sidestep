"""Core test suite for SideStep SPZ inspector, epipolar physics, and CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sidestep import (
    compute_depth_metrics,
    epipolar_budget,
    epipolar_depth_shift_px,
    inspect_spz,
    min_resolvable_gap_px,
    pose_depth_snr,
)
from sidestep.cli import build_parser

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = REPO_ROOT / "docs" / "demos"


def test_epipolar_depth_shift_matches_paper_numbers() -> None:
    # At f=530 px, B=0.1087 m, z=2.0 m, eps=5%: shift ≈ 1.44 px
    shift = epipolar_depth_shift_px(focal_px=530.0, baseline_m=0.1087, depth_m=2.0, rel_error=0.05)
    assert shift == pytest.approx(1.440, abs=0.01)
    snr = pose_depth_snr(shift, pose_error_px=5.24)
    assert snr == pytest.approx(0.275, abs=0.01)


def test_gap_collapse_scales_linearly_with_depth_error() -> None:
    s_half = epipolar_depth_shift_px(640.0, 0.41, 2.0, 0.005)
    s_five = epipolar_depth_shift_px(640.0, 0.41, 2.0, 0.05)
    assert s_five == pytest.approx(10.0 * s_half, rel=1e-9)
    assert min_resolvable_gap_px(6.93) == pytest.approx(13.86, rel=1e-9)


def test_epipolar_budget_defaults() -> None:
    b = epipolar_budget()
    assert b.depth_shift_px > 0
    assert b.snr < 0.35
    assert b.min_resolvable_gap_px == pytest.approx(2.0 * b.depth_shift_px)


def test_compute_depth_metrics_handles_scale_and_gaps() -> None:
    gt = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # Predicted depths scaled by 0.90 (10% too close -> 0% raw within 5%, 80% after scale, 20% gap)
    pred = np.array([0.90, 1.80, 2.70, 3.60, 0.0])
    m = compute_depth_metrics(pred, gt)
    assert m.valid_points == 5
    assert m.gap_rate == pytest.approx(0.20)
    assert m.within_5pct == pytest.approx(0.0)
    assert m.scale_adjusted_5pct == pytest.approx(0.80)
    assert m.optimal_scale == pytest.approx(1.0 / 0.90, rel=1e-4)


def test_inspect_public_demo_spz_files() -> None:
    spz_files = sorted(DEMO_DIR.glob("*.spz"))
    assert len(spz_files) >= 3
    for path in spz_files:
        info = inspect_spz(path)
        assert info.version in (2, 3)
        assert info.num_points > 100_000
        assert info.file_mb < 10.0
        assert info.bytes_per_point > 8.0


def test_cli_physics_and_inspect(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    args = parser.parse_args(["physics"])
    assert args.func(args) == 0
    out = capsys.readouterr().out
    assert "Depth/Pose SNR:" in out

    sample = DEMO_DIR / "room-42897501.spz"
    args_i = parser.parse_args(["inspect", str(sample)])
    assert args_i.func(args_i) == 0
    out_i = capsys.readouterr().out
    assert "SPZ version:" in out_i
