"""Pure-NumPy inspector for Niantic SPZ (v2/v3) compressed 3D Gaussian Splat files."""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPZ_MAGIC = 0x5053474E  # "NGSP" little-endian
HEADER_STRUCT = struct.Struct("<IIIBBBB")  # magic, version, num_points, sh_degree, fractional_bits, flags, reserved


@dataclass(frozen=True)
class SpzInfo:
    """Summary metadata extracted from a compressed .spz file."""

    path: Path
    file_bytes: int
    version: int
    num_points: int
    sh_degree: int
    fractional_bits: int
    flags: int
    bytes_per_point: float
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    centroid: tuple[float, float, float]

    @property
    def file_mb(self) -> float:
        return self.file_bytes / 1_000_000.0


def inspect_spz(path: str | Path) -> SpzInfo:
    """Parse an SPZ v2/v3 file header and decode 3D splat positions into summary bounds."""
    spz_path = Path(path)
    raw_size = spz_path.stat().st_size

    with gzip.open(spz_path, "rb") as fh:
        header_bytes = fh.read(HEADER_STRUCT.size)
        if len(header_bytes) != HEADER_STRUCT.size:
            raise ValueError(f"Truncated SPZ header in {spz_path}")

        magic, version, num_points, sh_degree, frac_bits, flags, _reserved = HEADER_STRUCT.unpack(
            header_bytes
        )
        if magic != SPZ_MAGIC:
            raise ValueError(f"Invalid SPZ magic 0x{magic:08x} in {spz_path}")
        if version not in (2, 3):
            raise ValueError(f"Unsupported SPZ version {version} (expected 2 or 3)")

        pos_bytes = fh.read(num_points * 9)
        if len(pos_bytes) != num_points * 9:
            raise ValueError(f"Truncated SPZ position payload in {spz_path}")

    # Decode 24-bit signed fixed-point coordinates (3 bytes per axis)
    arr = np.frombuffer(pos_bytes, dtype=np.uint8).reshape(num_points, 3, 3)
    b0 = arr[:, :, 0].astype(np.int32)
    b1 = arr[:, :, 1].astype(np.int32) << 8
    b2 = arr[:, :, 2].astype(np.int32) << 16
    raw = b0 | b1 | b2
    # Sign-extend 24-bit two's complement
    raw = np.where(raw & 0x800000, raw | ~0xFFFFFF, raw)
    scale = float(1 << frac_bits)
    xyz = raw.astype(np.float64) / scale

    if num_points > 0:
        bmin = tuple(float(v) for v in np.percentile(xyz, 1.0, axis=0))
        bmax = tuple(float(v) for v in np.percentile(xyz, 99.0, axis=0))
        center = tuple(float(v) for v in np.median(xyz, axis=0))
    else:
        bmin = bmax = center = (0.0, 0.0, 0.0)

    return SpzInfo(
        path=spz_path,
        file_bytes=raw_size,
        version=version,
        num_points=num_points,
        sh_degree=sh_degree,
        fractional_bits=frac_bits,
        flags=flags,
        bytes_per_point=raw_size / max(num_points, 1),
        bbox_min=bmin,
        bbox_max=bmax,
        centroid=center,
    )
