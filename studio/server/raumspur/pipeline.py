"""Isolated worker for native reconstruction and Metal training."""

import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .jobs import BRUSH, PROFILES, clean_scratch, state, update
from .media import VIDEOS, CaptureError, prepare
from .reconstruct import reconstruct


def read_splats(file):
    with file.open("rb") as stream:
        header, end, _ = stream.read(16384).partition(b"end_header\n")
    match = re.search(rb"element vertex (\d+)", header)
    if not end or not match or b"property float opacity" not in header:
        raise CaptureError("Die Splat-Datei konnte nicht vollständig gelesen werden.")
    count = int(match[1])
    stride = 4 * header.count(b"property float ")
    if count == 0 or file.stat().st_size < len(header) + len(end) + count * stride:
        raise CaptureError("Unvollständige Splat-Datei. Bitte Speicherplatz prüfen.")
    return count


def train(root, profile):
    folder = root / "train"
    folder.mkdir()
    steps = profile.steps
    fine = profile == PROFILES["detail"]
    cmd = [
        str(BRUSH),
        str(root / "dataset"),
        "--total-steps",
        str(steps),
        "--max-resolution",
        str(profile.size),
        "--max-splats",
        str(profile.splats),
        "--refine-every",
        "64" if fine else "50",
        "--growth-select-fraction",
        "0.18" if fine else "0.25",
        "--growth-stop-iter",
        str(int(steps * 0.8)),
        "--sh-degree",
        "0" if fine and state(root)["sources"] == 1 else "2",
        "--export-path",
        str(folder),
        "--export-every",
        str(steps // 4),
    ]
    checkpoint = 0
    with subprocess.Popen(cmd) as child:
        while child.poll() is None:
            time.sleep(1)
            for path in sorted(folder.glob("export_*.ply")):
                n = int(path.stem.split("_")[1])
                if checkpoint < n < steps:
                    try:
                        count = read_splats(path)
                    except CaptureError:
                        continue  # Brush is still writing
                    path.replace(folder / "preview.ply")
                    update(root, step=n, preview=count)
                    checkpoint = n
        if child.returncode:
            raise CaptureError(
                "Brush konnte das Training nicht abschließen. Die Punktwolke bleibt verfügbar. Details in process.log."
            )
    result = folder / f"export_{steps}.ply"
    count = read_splats(result)
    result.replace(root / "scene.ply")
    return count


def run(root):
    def report(stage, message, frames):
        update(root, stage=stage, message=message, frames=frames)

    try:
        job = state(root)
        profile = PROFILES[job["profile"]]
        sources = sorted((root / "sources").iterdir())
        from .enhance import details, motion, structure

        ordered = len(sources) == 1 and sources[0].suffix in VIDEOS
        extra = {}

        def ready(message, **data):
            update(
                root,
                stage="ready",
                message=message,
                seconds=round(time.time() - job["created"]),
                **extra,
                **data,
            )

        if ordered and job["profile"] in {"depth", "detail"}:
            from .depth import build_video

            update(root, stage="prepare", message="Videospur vorbereiten")

            def progress(current, total):
                update(
                    root,
                    stage="depth",
                    message=f"Tiefe schätzen · {current} von {total} Bildern",
                )

            try:
                info = build_video(sources[0], root, progress)
            except Exception:
                if job["profile"] == "depth":
                    raise
                traceback.print_exc()
            else:
                extra["spatial"] = info
                layers = motion(root, info)
                if layers:
                    extra["layers"] = layers
                if job["profile"] == "depth":
                    ready("4D bereit" if layers else "Tiefenvideo bereit")
                    return
        try:
            names = prepare(root, sources, profile.size, profile.frames, report)
            stats = reconstruct(root, names, ordered, report)
        except CaptureError:
            if "spatial" not in extra:
                raise
            ready(
                "Räumliches Video bereit",
                note="Die Kamerapositionen reichen nicht für ein statisches 3D-Modell. Die Aufnahme bleibt räumlich abspielbar.",
            )
            return
        update(root, stage="geometry", message="Kameradetails und Ferne berechnen")
        try:
            source = root / "spatial/clip.mp4" if "spatial" in extra else None
            extra["textureSource"] = details(root, source)
            extra["detail"] = True
            if source is not None:
                update(
                    root,
                    stage="geometry",
                    message="Videobilder auf feste Flächen ausrichten",
                )
                summary = structure(root, sources[0])
                if summary:
                    extra["structure"] = summary
        except Exception:  # noqa: BLE001 - optional processing must preserve the main reconstruction
            traceback.print_exc()
        clean_scratch(root)
        update(
            root,
            stage="training",
            message="Gaussian Splats trainieren",
            step=0,
            **extra,
            **stats,
        )
        count = train(root, profile)
        if job["profile"] == "detail":
            try:
                import tempfile

                from experiments.instances import infer

                update(
                    root,
                    stage="training",
                    step=profile.steps,
                    message="Zusammengehörige 3D-Bereiche finden",
                )
                with tempfile.TemporaryDirectory(dir=root) as work:
                    extra["instances"] = len(infer(root, Path(work)))
            except Exception:  # noqa: BLE001 - preserve the completed model
                traceback.print_exc()
        update(
            root,
            stage="ready",
            message="Szene bereit",
            splats=count,
            step=profile.steps,
            seconds=round(time.time() - job["created"]),
        )
    except Exception as exc:  # noqa: BLE001 - worker boundary, log native errors without exposing them over HTTP
        traceback.print_exc()
        error = (
            str(exc)
            if isinstance(exc, CaptureError)
            else "Berechnung fehlgeschlagen. Details in process.log im Szenenordner."
        )
        update(root, stage="error", message=error)
    finally:
        clean_scratch(root)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
