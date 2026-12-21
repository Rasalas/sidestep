"""Find a repeat in recorded motion within a short, nearly stationary shot."""

import base64
import io
import subprocess

import cv2 as cv
import numpy as np
from PIL import Image

from .media import MOVIE_INPUT, CaptureError

FPS = 12
SECONDS = 12
cv.setNumThreads(3)


def decode(source, folder, start):
    # Bound the decode independently of source resolution, duration and frame rate.
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                *MOVIE_INPUT,
                "-threads",
                "4",
                "-ss",
                str(start),
                "-i",
                str(source),
                "-map",
                "0:V:0",
                "-t",
                str(SECONDS),
                "-vf",
                f"fps={FPS},scale=w='min(iw,640)':h='min(ih,640)':force_original_aspect_ratio=decrease,setsar=1",
                "-frames:v",
                str(SECONDS * FPS),
                "-q:v",
                "2",
                str(folder / "%04d.jpg"),
            ],
            check=True,
            timeout=90,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CaptureError("Der Videoabschnitt konnte nicht gelesen werden.") from exc
    for file in sorted(folder.glob("*.jpg")):
        frame = cv.imread(str(file))
        if frame is None or min(frame.shape[:2]) < 96:
            break
        yield frame


def stabilize(frames, region=None):
    """Align each frame directly to the reference, so drift cannot accumulate."""
    first = next(frames, None)
    if first is None:
        raise CaptureError("Kein Bild an dieser Startzeit. Wähle eine frühere Stelle.")
    gray = cv.cvtColor(first, cv.COLOR_BGR2GRAY)
    h, w = gray.shape
    support = np.full((h, w), 255, np.uint8)
    area = support.copy()
    if region:
        x, y, width, height = region
        area.fill(0)
        area[
            round(y * h) : round((y + height) * h),
            round(x * w) : round((x + width) * w),
        ] = 255
    corners = cv.goodFeaturesToTrack(
        gray, 550, 0.008, 8, mask=255 - area if region else None
    )
    if corners is None or len(corners) < 18:
        raise CaptureError(
            "Zu wenige feste Details. Lass auch etwas ruhigen Hintergrund im Bild."
        )
    aligned = [first]
    for frame in frames:
        current = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        if current.shape != gray.shape:
            break
        pts, status, error = cv.calcOpticalFlowPyrLK(
            gray,
            current,
            corners,
            None,
            winSize=(21, 21),
            maxLevel=2 if min(h, w) < 300 else 3,
        )
        ok = (status.ravel() == 1) & (error.ravel() < 24)
        if ok.sum() < max(14, len(corners) * 0.4):
            break
        transform, inliers = cv.estimateAffinePartial2D(
            pts[ok], corners[ok], method=cv.RANSAC, ransacReprojThreshold=1.6
        )
        if transform is None or inliers.mean() < 0.52:
            break
        fixed = corners[ok][inliers.ravel() == 1]
        if cv.contourArea(cv.convexHull(fixed)) < 0.12 * w * h:
            break
        visible = cv.warpAffine(np.full_like(gray, 255), transform, (w, h))
        overlap = cv.bitwise_and(support, visible)
        if np.mean(overlap == 255) < 0.7:
            break
        support = overlap
        aligned.append(cv.warpAffine(frame, transform, (w, h)))
    if len(aligned) < 2 * FPS:
        raise CaptureError(
            "Weniger als zwei stabile Sekunden. Wähle einen längeren Abschnitt mit wenig Kamerabewegung."
        )
    return aligned, (cv.erode(support, np.ones((9, 9), np.uint8)) == 255) & (area > 0)


def variation(frames, valid):
    """Suppress global exposure changes and residual jitter along strong edges."""
    stack = []
    for frame in frames:
        gray = cv.GaussianBlur(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), (5, 5), 1.1)
        level = np.median(gray[::8, ::8][valid[::8, ::8]])
        if not stack:
            reference = level
        stack.append(cv.add(gray, float(reference - level)))
    stack = np.stack(stack)
    spread = stack.std(axis=0, dtype=np.float32)
    avg = stack.mean(axis=0, dtype=np.float32)
    gradient = cv.magnitude(
        cv.Sobel(avg, cv.CV_32F, 1, 0), cv.Sobel(avg, cv.CV_32F, 0, 1)
    )
    active = (
        (spread > max(6, np.median(spread[valid]) * 3.5) + 0.04 * gradient) & valid
    ).astype(np.uint8)
    closed = cv.morphologyEx(active, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv.connectedComponentsWithStats(closed)
    sizes = stats[:, cv.CC_STAT_AREA]
    sizes[0] = 0
    mask = (sizes[labels] >= max(32, valid.size * 0.0003)) & valid
    if mask.sum() < max(60, valid.size * 0.0006):
        raise CaptureError(
            "Keine deutliche lokale Bewegung. Probiere einen anderen Ausschnitt oder eine andere Startzeit."
        )
    if mask.mean() > 0.60:
        raise CaptureError(
            "Zu viel vom Bild bewegt sich. Wähle ein kleineres Motiv oder eine ruhigere Kameraposition."
        )
    return stack, mask


def find_loop(stack, mask):
    """Compare motion over a short window, including the direction at a seam."""
    n = len(stack)
    indices = np.flatnonzero(mask)
    samples = stack.reshape(n, -1)[:, indices[:: max(1, len(indices) // 4096)]].astype(
        np.float32
    )
    samples -= samples.mean(axis=0)
    gram = samples @ samples.T / samples.shape[1]
    energy = gram.diagonal()
    dist = np.maximum(0, energy[:, None] + energy[None, :] - 2 * gram)
    typical = max(1.0, float(dist.mean()))
    dist /= typical
    # A true period should recur across the clip, not just at one good cut.
    errors = [float(np.mean(dist.diagonal(k))) for k in range(n // 2 + 1)]
    candidates = [
        k
        for k in range(FPS // 2, n // 2 + 1)
        if errors[k] < 0.28
        and errors[k] <= min(errors[k - 2 : k + 3])
        and max(errors[1:k]) > 0.7
    ]
    period = None
    if candidates:
        threshold = min(errors[k] for k in candidates) + 0.05
        period = next(k for k in candidates if errors[k] <= threshold)
    best = None
    for lag in [period] if period else range(FPS, n - 4):
        seams = np.convolve(dist.diagonal(lag), np.ones(5) / 5, mode="valid")
        for index, value in enumerate(seams):
            start = index + 2
            # Exclude an easy "match" between two portions of still background.
            if dist[start : start + lag, start : start + lag].mean() < 0.35:
                continue
            cost = float(value) - 0.055 * lag / n
            if best is None or cost < best[0]:
                best = (cost, start, lag, float(value))
    if best is None or (not period and best[3] > 0.45):
        return 0, n, "excerpt"
    _, start, lag, _ = best
    return start, start + lag, "period" if period else "cut"


def encode(frames, mask, valid, begin, end):
    # Keep one still background. Only the union of moving regions plays back.
    matte = cv.dilate(mask.astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
    matte = cv.GaussianBlur(matte, (13, 13), 2.6)
    matte[~valid] = 0
    alpha = matte[:, :, None].astype(np.float32) / 255
    images = []
    for frame in frames[begin:end]:
        mixed = (frames[0] * (1 - alpha) + frame * alpha).astype(np.uint8)
        images.append(Image.fromarray(cv.cvtColor(mixed, cv.COLOR_BGR2RGB)))

    def payload(image, fmt, **opts):
        out = io.BytesIO()
        image.save(out, format=fmt, **opts)
        return base64.b64encode(out.getvalue()).decode("ascii")

    durations = (
        np.diff(np.rint(np.arange(len(images) + 1) * 1000 / FPS)).astype(int).tolist()
    )
    overlay = Image.new("RGBA", images[0].size, (169, 255, 124))
    overlay.putalpha(Image.fromarray(matte // 2))
    return {
        "animation": payload(
            images[0],
            "WEBP",
            save_all=True,
            append_images=images[1:],
            loop=0,
            duration=durations,
            quality=82,
            method=3,
        ),
        "mask": payload(overlay, "PNG"),
        "still": payload(images[0], "WEBP", quality=82),
    }


def analyze(source, folder, start=0, region=None):
    frames, valid = stabilize(decode(source, folder, start), region)
    stack, mask = variation(frames, valid)
    begin, end, kind = find_loop(stack, mask)
    return {
        "start": start + begin / FPS,
        "duration": (end - begin) / FPS,
        "analyzed": len(frames) / FPS,
        "kind": kind,
        **encode(frames, mask, valid, begin, end),
    }
