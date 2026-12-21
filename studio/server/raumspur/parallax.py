"""Estimate residual motion after accounting for camera travel and relative depth."""

import cv2 as cv
import numpy as np


def residual_flow(flow, depth, reliable):
    """Fit the motion of the static background with iteratively reweighted least squares.

    Image rotation and projective warp are shared by all depths. Translation
    along each axis is proportional to inverse depth. Constant terms absorb
    the unknown offset of a relative depth prediction.
    """
    height, width = depth.shape
    y, x = np.indices(depth.shape, dtype=np.float32)
    x = (x - width * 0.5) / max(width, height)
    y = (y - height * 0.5) / max(width, height)
    z = np.zeros_like(x)
    one = np.ones_like(x)
    design = np.stack(
        [
            np.stack([one, z, x, -y, x * x, x * y, depth, z, x * depth], axis=-1),
            np.stack([z, one, y, x, x * y, y * y, z, depth, y * depth], axis=-1),
        ],
        axis=2,
    )
    sample = np.s_[::3, ::3]
    valid = reliable[sample]
    if valid.sum() < 40:
        return np.zeros_like(depth)
    matrix = design[sample][valid]
    observed = flow[sample][valid]
    weights = np.ones(len(matrix), np.float32)
    for _ in range(5):
        a = (matrix * weights[:, None, None]).reshape(-1, 9)
        b = (observed * weights[:, None]).reshape(-1)
        coeff = np.linalg.lstsq(a, b, rcond=1e-4)[0]
        errors = np.linalg.norm(observed - matrix @ coeff, axis=1)
        scale = max(0.22, float(np.median(errors)) * 1.6)
        weights = 1 / np.sqrt(1 + (errors / scale) ** 2)
    predicted = design @ coeff
    error = np.linalg.norm(flow - predicted, axis=2)
    # A bad global fit makes local residuals ambiguous.
    threshold = max(0.48, 3 * float(np.median(errors))) + 0.24 * np.linalg.norm(
        predicted, axis=2
    )
    strength = np.clip((error - threshold) / np.maximum(0.8, threshold), 0, 1)
    return np.where(reliable, strength, 0)


def movement(gray, depth, previous, prior):
    if previous is None:
        return np.zeros_like(depth)
    flow = cv.calcOpticalFlowFarneback(gray, previous, None, 0.5, 3, 13, 3, 5, 1.1, 0)
    y, x = np.indices(gray.shape, dtype=np.float32)
    coords = flow + np.stack([x, y], axis=-1)
    diff = cv.absdiff(gray, cv.remap(previous, coords, None, cv.INTER_LINEAR))
    if np.median(diff) > 22:
        return np.zeros_like(depth)
    texture = cv.dilate(gray, np.ones((5, 5), np.uint8)) - cv.erode(
        gray, np.ones((5, 5), np.uint8)
    )
    reliable = (
        (texture > 12)
        & (diff < 32)
        & (coords[:, :, 0] > 1)
        & (coords[:, :, 0] < gray.shape[1] - 2)
        & (coords[:, :, 1] > 1)
        & (coords[:, :, 1] < gray.shape[0] - 2)
    )
    # Occluded pixels often have no consistent return path.
    forward = cv.calcOpticalFlowFarneback(
        previous, gray, None, 0.5, 3, 13, 3, 5, 1.1, 0
    )
    round_trip = flow + cv.remap(forward, coords, None, cv.INTER_LINEAR)
    reliable &= np.linalg.norm(round_trip, axis=2) < 0.9
    strength = residual_flow(flow, depth, reliable)
    smoothed = cv.GaussianBlur(strength, (9, 9), 1.8)
    current = np.clip((smoothed - 0.12) * 1.8, 0, 1)
    return np.maximum(current, 0.52 * cv.remap(prior, coords, None, cv.INTER_LINEAR))


def add_motion(folder, info):
    """Append a small confidence plane per frame, keeping depth bytes first."""
    video = cv.VideoCapture(str(folder / "clip.mp4"))
    size = info["width"], info["height"]
    small = tuple(max(1, n // 2) for n in size)
    track = folder / "depth.bin"
    count = info["count"]
    stride = size[0] * size[1]
    raw = np.fromfile(track, dtype=np.uint8, count=stride * count).reshape(
        count, size[1], size[0]
    )
    previous = prior = None
    index = 0
    target = track.with_suffix(".tmp")
    try:
        with target.open("wb") as stream:
            raw.tofile(stream)
            for i, plane in enumerate(raw):
                while index < round(i * 30 / info["fps"]):
                    if not video.grab():
                        raise ValueError("Fehlendes Zwischenbild.")
                    index += 1
                ok, frame = video.read()
                if not ok:
                    raise ValueError("Fehlendes Videobild.")
                index += 1
                gray = cv.cvtColor(
                    cv.resize(frame, size, interpolation=cv.INTER_AREA),
                    cv.COLOR_BGR2GRAY,
                )
                prior = movement(gray, plane.astype(np.float32) / 255, previous, prior)
                previous = gray
                mask = cv.resize(prior, small, interpolation=cv.INTER_AREA)
                np.rint(mask * 255).astype(np.uint8).tofile(stream)
        target.replace(track)
    finally:
        target.unlink(missing_ok=True)
        video.release()
    info["motion"] = list(small)
