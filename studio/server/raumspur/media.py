"""Decode private media locally. Keep a bounded, temporally spread set of frames."""

import hashlib
import json
import math
import shutil
import subprocess

import numpy as np
import pillow_heif
from PIL import Image, ImageOps, UnidentifiedImageError

pillow_heif.register_heif_opener()

PHOTOS = {".jpg", ".jpeg", ".heic", ".heif", ".png", ".webp", ".avif"}
VIDEOS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
MAX_FILES = 180
# Restrict demuxing to local movie files, excluding playlists.
MOVIE_INPUT = [
    "-v",
    "error",
    "-protocol_whitelist",
    "file",
    "-format_whitelist",
    "mov,matroska,webm,avi",
]


class CaptureError(Exception):
    """Actionable feedback suitable for display in the app."""


def detail(image):
    """High frequency energy, for comparing nearby frames of the same view only."""
    thumb = image.convert("L")
    thumb.thumbnail((512, 512))
    gray = np.asarray(thumb, dtype=np.float32)
    if min(gray.shape) < 3:
        return 0
    laplacian = (
        4 * gray[1:-1, 1:-1]
        - gray[1:-1, :-2]
        - gray[1:-1, 2:]
        - gray[:-2, 1:-1]
        - gray[2:, 1:-1]
    )
    return float(laplacian.var())


def video_frames(path, folder, count, size):
    folder.mkdir()
    try:
        meta = subprocess.check_output(
            [
                "ffprobe",
                *MOVIE_INPUT,
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(path),
            ],
            timeout=45,
        )
        duration = json.loads(meta)["format"].get("duration")
        if duration in (None, "N/A"):
            # Browser MediaRecorders can emit streaming WebM without a duration.
            # Let the demuxer count packets without decoding the full video.
            stats = subprocess.check_output(
                [
                    "ffprobe",
                    *MOVIE_INPUT,
                    "-select_streams",
                    "V:0",
                    "-count_packets",
                    "-show_entries",
                    "stream=nb_read_packets,avg_frame_rate,r_frame_rate",
                    "-of",
                    "json",
                    str(path),
                ],
                timeout=90,
            )
            video = json.loads(stats)["streams"][0]
            fps = 30
            for field in ("avg_frame_rate", "r_frame_rate"):
                num, den = map(int, video.get(field, "0/0").split("/"))
                if den and 1 <= num / den <= 240:
                    fps = num / den
                    break
            seconds = int(video["nb_read_packets"]) / fps
        else:
            seconds = float(duration)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError()
        rate = min(8, 3 * count / seconds)
        filters = (
            f"fps={rate:.7f},scale=w='min(iw,{size})':h='min(ih,{size})':"
            "force_original_aspect_ratio=decrease,setsar=1"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                *MOVIE_INPUT,
                "-threads",
                "4",
                "-i",
                str(path),
                "-map",
                "0:V:0",
                "-vf",
                filters,
                "-frames:v",
                str(3 * count),
                "-q:v",
                "2",
                str(folder / "%06d.jpg"),
            ],
            check=True,
        )
    except (
        subprocess.SubprocessError,
        KeyError,
        IndexError,
        ValueError,
        OSError,
    ) as exc:
        raise CaptureError(
            "Video nicht lesbar. Bitte als MP4 oder MOV mit Videospur exportieren."
        ) from exc

    files = sorted(folder.glob("*.jpg"))
    if not files:
        raise CaptureError("Das Video enthält keine lesbaren Einzelbilder.")
    for group in np.array_split(files, min(count, len(files))):

        def score(file):
            with Image.open(file) as frame:
                return detail(frame)

        yield max(group, key=score)


def prepare(root, sources, size, cap, report):
    images = root / "images"
    images.mkdir()
    photos = [p for p in sources if p.suffix.lower() in PHOTOS]
    videos = [p for p in sources if p.suffix.lower() in VIDEOS]
    if len(photos) + 4 * len(videos) > cap:
        raise CaptureError(
            f"Zu viele Aufnahmen für dieses Profil. Bis zu {cap} Fotos oder weniger Videos auswählen."
        )
    budget = (cap - len(photos)) // max(1, len(videos))
    cameras, names, seen = {}, [], set()
    last_thumbnail = {}

    def add(file, source):
        with Image.open(file) as raw:
            exif = raw.getexif()
            key = (
                (source.name,)
                if source.suffix.lower() in VIDEOS
                else (
                    exif.get(271),
                    exif.get(272),
                    str(exif.get_ifd(34665).get(37386)),
                    str(exif.get_ifd(34665).get(41989)),
                    str(exif.get_ifd(34665).get(41988)),
                )
            )
            raw.draft("RGB", (size, size))
            rgb = ImageOps.exif_transpose(raw).convert("RGB")
            rgb.thumbnail((size, size), Image.Resampling.LANCZOS)
            if min(rgb.size) < 96:
                raise CaptureError(
                    "Bild zu klein. Bitte höher aufgelöste Aufnahmen verwenden."
                )
            digest = hashlib.sha256(rgb.tobytes()).digest()
            if digest in seen:
                return
            # Compression can change the bytes of an otherwise stationary frame.
            # Compare to the last accepted frame, so slow motion can accumulate.
            if source.suffix.lower() in VIDEOS:
                thumb = np.asarray(rgb.convert("L").resize((64, 64)), dtype=np.int16)
                previous = last_thumbnail.get(source)
                if previous is not None and np.abs(thumb - previous).mean() < 1:
                    return
                last_thumbnail[source] = thumb
            seen.add(digest)
            camera = cameras.setdefault((key, rgb.size), len(cameras))
            name = f"cam{camera:03d}/{len(names):05d}.jpg"
            (images / name).parent.mkdir(exist_ok=True)
            rgb.save(images / name, quality=95)
            names.append(name)

    for i, source in enumerate(sources):
        report("prepare", f"Aufnahme {i + 1} von {len(sources)}", len(names))
        if source.suffix.lower() in VIDEOS:
            scratch = root / "extract"
            try:
                for file in video_frames(source, scratch, budget, size):
                    add(file, source)
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
        else:
            try:
                add(source, source)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                raise CaptureError(
                    f"Foto {i + 1} konnte nicht gelesen werden."
                ) from exc
    if len(names) < 5:
        raise CaptureError(
            "Mindestens fünf unterschiedliche Ansichten nötig. Beim Filmen seitlich bewegen und dieselben Details im Bild behalten."
        )
    return names
