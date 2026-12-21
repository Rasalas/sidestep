"""Local relative depth inference. Depth video preserves time, not unseen surfaces."""

import json
import math
import subprocess
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np

from .jobs import BASE
from .media import MOVIE_INPUT, CaptureError
from .parallax import add_motion

WEIGHTS = BASE / ".tools/depth-small.onnx"
FPS = 12
MAX_SECONDS = 120


class DepthEstimator:
    def __init__(self):
        import onnxruntime as rt

        if not WEIGHTS.is_file():
            raise CaptureError("Das Tiefenmodell fehlt. Bitte setup.sh ausführen.")
        opts = rt.SessionOptions()
        opts.intra_op_num_threads = 4
        self.model = rt.InferenceSession(
            str(WEIGHTS), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def predict(self, bgr, width=448):
        shape = np.array(bgr.shape[:2])
        h, w = np.maximum(4, np.rint(shape / shape.max() * width / 14).astype(int)) * 14
        rgb = cv.resize(bgr, (int(w), int(h)), interpolation=cv.INTER_CUBIC)[:, :, ::-1]
        data = rgb.astype(np.float32) / 255
        data -= np.array([0.485, 0.456, 0.406], np.float32)
        data /= np.array([0.229, 0.224, 0.225], np.float32)
        disparity = self.model.run(
            None, {"pixel_values": np.ascontiguousarray(data.transpose(2, 0, 1)[None])}
        )[0][0]
        if not np.isfinite(disparity).all():
            raise CaptureError("Ungültige Tiefenschätzung.")
        return disparity


def temporal_filter(gray, depth, previous):
    """Warp the preceding depth field onto this image; reject disocclusions and cuts."""
    if previous is None:
        return depth
    old, prior = previous
    flow = cv.calcOpticalFlowFarneback(gray, old, None, 0.5, 3, 13, 3, 5, 1.1, 0)
    y, x = np.indices(gray.shape, dtype=np.float32)
    coords = flow + np.stack((x, y), axis=-1)
    warped = cv.remap(prior, coords, None, cv.INTER_LINEAR)
    diff = cv.absdiff(gray, cv.remap(old, coords, None, cv.INTER_LINEAR))
    confidence = np.exp(-diff.astype(np.float32) / 14 - np.abs(warped - depth) * 10)
    confidence[
        (coords[:, :, 0] < 0)
        | (coords[:, :, 0] >= gray.shape[1] - 1)
        | (coords[:, :, 1] < 0)
        | (coords[:, :, 1] >= gray.shape[0] - 1)
    ] = 0
    return depth + 0.65 * confidence * (warped - depth)


def prepare_video(source, folder, progress):
    # Re-encode just the video stream. Never copy location, sound or file metadata.
    model = DepthEstimator()
    cv.setNumThreads(2)
    folder.mkdir()
    video = folder / "clip.mp4"
    try:
        meta = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    *MOVIE_INPUT,
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "json",
                    str(source),
                ],
                timeout=30,
            )
        )
        seconds = float(meta["format"].get("duration", 0))
        if not math.isfinite(seconds) or seconds > MAX_SECONDS + 0.1:
            raise CaptureError(
                "Für Tiefenvideos bitte einen Abschnitt von höchstens zwei Minuten wählen."
            )
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                *MOVIE_INPUT,
                "-threads",
                "3",
                "-i",
                str(source),
                "-map",
                "0:V:0",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-t",
                str(MAX_SECONDS + 1),
                "-vf",
                "fps=30,scale=w='min(iw,1920)':h='min(ih,1920)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "3",
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-movflags",
                "+faststart",
                str(video),
            ],
            check=True,
            timeout=300,
        )
    except (subprocess.SubprocessError, ValueError, KeyError, OSError) as exc:
        raise CaptureError(
            "Video nicht lesbar. Bitte als MP4 mit Videospur exportieren."
        ) from exc
    track = cv.VideoCapture(str(video))
    try:
        if not track.isOpened():
            raise CaptureError("Videospur konnte nicht gelesen werden.")
        length = int(track.get(cv.CAP_PROP_FRAME_COUNT))
        if length > MAX_SECONDS * 30 + 2:
            raise CaptureError(
                "Für Tiefenvideos bitte einen Abschnitt von höchstens zwei Minuten wählen."
            )
        width, height = (
            int(track.get(key))
            for key in (cv.CAP_PROP_FRAME_WIDTH, cv.CAP_PROP_FRAME_HEIGHT)
        )
        if min(width, height) < 96 or length < 3:
            raise CaptureError(
                "Für die Tiefenschätzung ist das Video zu klein oder zu kurz."
            )
        size = tuple(
            max(2, round(k * 224 / max(width, height))) for k in (width, height)
        )
        cover_scale = min(1, 840 / max(width, height))
        cover_size = (round(width * cover_scale), round(height * cover_scale))
        previous = limits = None
        count = 0
        with (folder / "depth.bin").open("wb") as stream:
            for index in range(length):
                success, frame = track.read()
                if not success:
                    raise CaptureError("Videospur vorzeitig beendet.")
                if index != round(count * 30 / FPS):
                    continue
                if count == 0:
                    cv.imwrite(
                        str(folder / "cover.jpg"),
                        cv.resize(frame, cover_size, interpolation=cv.INTER_AREA),
                    )
                depth = cv.resize(
                    model.predict(frame), size, interpolation=cv.INTER_AREA
                )
                gray = cv.cvtColor(
                    cv.resize(frame, size, interpolation=cv.INTER_AREA),
                    cv.COLOR_BGR2GRAY,
                )
                bounds = np.percentile(depth, (1, 99))
                if limits is None or np.mean(cv.absdiff(gray, previous[0])) > 35:
                    limits = bounds
                else:
                    limits = limits * 0.78 + bounds * 0.22
                normalized = np.clip(
                    (depth - float(limits[0]))
                    / max(0.001, float(limits[1] - limits[0])),
                    0,
                    1,
                )
                result = temporal_filter(gray, normalized, previous)
                previous = (gray, result)
                np.rint(255 * result).astype(np.uint8).tofile(stream)
                count += 1
                if count % 6 == 1:
                    progress(count, math.ceil(length * FPS / 30))
    finally:
        track.release()
    info = {
        "width": size[0],
        "height": size[1],
        "fps": FPS,
        "count": count,
        "duration": length / 30,
        "aspect": width / height,
    }
    add_motion(folder, info)
    (folder / "info.json").write_text(json.dumps(info))
    return info


def build_video(source, root, progress):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / "spatial"
        info = prepare_video(source, path, progress)
        path.rename(root / "spatial")
    return info
