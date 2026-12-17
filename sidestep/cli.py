"""Command-line interface for SideStep: instant SPZ viewer, inspector, and epipolar diagnostics."""

from __future__ import annotations

import argparse
import functools
import http.server
import socketserver
import threading
import urllib.parse
import webbrowser
from pathlib import Path

from .physics import epipolar_budget
from .spz import inspect_spz


def _find_viewer_dir() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    for candidate in (repo_root / "viewer", repo_root / "docs" / "viewer"):
        if (candidate / "index.html").is_file():
            return candidate
    raise FileNotFoundError("Could not locate viewer/index.html next to the sidestep package.")


def cmd_inspect(args: argparse.Namespace) -> int:
    info = inspect_spz(args.file)
    print(f"File:        {info.path}")
    print(f"SPZ version: v{info.version} (SH degree {info.sh_degree}, {info.fractional_bits} frac bits)")
    print(f"Splats:      {info.num_points:,}")
    print(f"Size:        {info.file_mb:.2f} MB ({info.bytes_per_point:.2f} bytes/splat)")
    print(f"Centroid:    ({info.centroid[0]:.2f}, {info.centroid[1]:.2f}, {info.centroid[2]:.2f}) m")
    print(
        f"Bounds (1%-99%): min=({info.bbox_min[0]:.2f}, {info.bbox_min[1]:.2f}, {info.bbox_min[2]:.2f}) "
        f"max=({info.bbox_max[0]:.2f}, {info.bbox_max[1]:.2f}, {info.bbox_max[2]:.2f}) m"
    )
    return 0


def cmd_physics(args: argparse.Namespace) -> int:
    budget = epipolar_budget(
        focal_px=args.focal,
        baseline_m=args.baseline,
        depth_m=args.depth,
        rel_depth_error=args.error,
        pose_error_px=args.pose_err,
    )
    print("SideStep Epipolar Parallax Budget")
    print("---------------------------------")
    print(f"Focal length:          {budget.focal_px:.1f} px")
    print(f"Baseline:              {budget.baseline_m:.3f} m")
    print(f"Scene depth:           {budget.depth_m:.2f} m")
    print(f"Relative depth error:  ±{budget.rel_depth_error * 100:.2f} %")
    print(f"Epipolar depth shift:  {budget.depth_shift_px:.2f} px")
    print(f"Camera pose error:     {budget.pose_error_px:.2f} px")
    print(f"Depth/Pose SNR:        {budget.snr:.2f}x")
    print(f"Min resolvable gap:    {budget.min_resolvable_gap_px:.2f} px")
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    viewer_dir = _find_viewer_dir()
    serve_root = viewer_dir.parent
    scene_query = ""
    if args.file:
        scene_path = Path(args.file).resolve()
        if not scene_path.is_file():
            raise FileNotFoundError(f"Scene file not found: {scene_path}")
        try:
            rel = scene_path.relative_to(serve_root.resolve())
            scene_query = "?" + urllib.parse.urlencode({"scene": f"/{rel.as_posix()}", "name": scene_path.name})
        except ValueError:
            print(f"Note: {scene_path.name} is outside {serve_root}; drag & drop it onto the opened browser tab.")

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(serve_root))

    class QuietServer(socketserver.TCPServer):
        allow_reuse_address = True

    with QuietServer(("127.0.0.1", args.port), handler) as httpd:
        port = httpd.server_address[1]
        rel_viewer = viewer_dir.relative_to(serve_root).as_posix()
        url = f"http://127.0.0.1:{port}/{rel_viewer}/index.html{scene_query}"
        print(f"SideStep Viewer running at {url}")
        print("Press Ctrl+C to stop.")
        if not args.no_browser:
            threading.Timer(0.3, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nViewer stopped.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sidestep",
        description="SideStep: Walkable <10 MB 3D Gaussian scenes & epipolar parallax diagnostics.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_view = sub.add_parser("view", help="Launch the browser drag-and-drop 60 FPS SPZ viewer")
    p_view.add_argument("file", nargs="?", help="Optional .spz or .ply file to open")
    p_view.add_argument("--port", type=int, default=0, help="Local HTTP port (default: auto)")
    p_view.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    p_view.set_defaults(func=cmd_view)

    p_insp = sub.add_parser("inspect", help="Inspect header and bounds of a .spz file")
    p_insp.add_argument("file", help="Path to a .spz file")
    p_insp.set_defaults(func=cmd_inspect)

    p_phys = sub.add_parser("physics", help="Compute epipolar depth shift, pose SNR, and gap collapse")
    p_phys.add_argument("--focal", type=float, default=530.0, help="Focal length in pixels (default: 530)")
    p_phys.add_argument("--baseline", type=float, default=0.11, help="Camera baseline in meters (default: 0.11)")
    p_phys.add_argument("--depth", type=float, default=2.0, help="Scene depth in meters (default: 2.0)")
    p_phys.add_argument("--error", type=float, default=0.05, help="Relative depth error (default: 0.05 = 5%%)")
    p_phys.add_argument("--pose-err", type=float, default=5.24, help="Pose reprojection error in px (default: 5.24)")
    p_phys.set_defaults(func=cmd_physics)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
