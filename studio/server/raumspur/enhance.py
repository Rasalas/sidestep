"""Automatic local post-processing, with safe fallbacks for unsupported footage."""

import platform
import shutil
import tempfile
import traceback
from pathlib import Path

from . import jobs
from .media import CaptureError


def motion(root, info):
    if not (0.2 <= info["duration"] <= 30 and abs(info["aspect"] - 16 / 9) <= 0.02):
        return None
    if platform.system() != "Darwin" or not shutil.which("swift"):
        return None
    from .layers import prepare_layers

    jobs.update(root, stage="depth", message="Personen und Kamerabewegung trennen")
    try:
        with tempfile.TemporaryDirectory(dir=root) as work:
            folder = Path(work) / "layers"
            meta = prepare_layers(
                root / "spatial",
                folder,
                lambda: jobs.update(
                    root, stage="depth", message="Wiederkehrende Oberflächen zuordnen"
                ),
            )
            folder.rename(root / "layers")
            return meta
    except CaptureError as exc:
        print("4D:", exc, flush=True)
    except Exception:  # noqa: BLE001 - optional processing must preserve the main reconstruction
        traceback.print_exc()
    return None


def details(root, source):
    from experiments.detail import prepare

    with tempfile.TemporaryDirectory(dir=root) as work:
        target = Path(work) / "detail"
        # Only match a decoded local clip. Other inputs use the calibrated
        # undistorted images and sparse geometry directly.
        if source is not None:
            try:
                prepare(root, target, source)
                target.rename(root / "detail")
                return "burst"
            except Exception:  # noqa: BLE001 - optional processing must preserve the main reconstruction
                traceback.print_exc()
                shutil.rmtree(target, ignore_errors=True)
        prepare(root, target)
        target.rename(root / "detail")
        return "registered"


def structure(root, source):
    """Install persistent surfaces only after the entire pass succeeds."""
    import json

    from experiments.structure import build

    with tempfile.TemporaryDirectory(dir=root) as work:
        target = Path(work) / "structure"
        result = build(root, source, target)
        if not result:
            return None
        path = root / "cameras.json"
        data = json.loads(path.read_text())
        data["structure"] = result
        temp = Path(work) / "cameras.json"
        temp.write_text(json.dumps(data, allow_nan=False))
        target.rename(root / "structure")
        temp.replace(path)
        return {
            "frames": result["frames"],
            "aligned": result["aligned"],
            "surfaces": len(result["planes"]),
        }
