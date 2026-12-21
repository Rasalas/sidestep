"""Experimental, time-varying foreground and static RGB-D background for short clips.

Only suitable for nearly stationary phones. Leave unobserved background empty.
The estimated inverse depths are relative, not a reconstruction of hidden geometry.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np

from .media import CaptureError

SIZE = (640, 360)
OUTPUT = (1280, 720)


def plane_for_frame(track, frame, fps):
    at = min(len(track) - 1, frame * fps / 30)
    whole = int(at)
    return cv.addWeighted(
        track[whole],
        1 - at + whole,
        track[min(whole + 1, len(track) - 1)],
        at - whole,
        0,
    )


def foreground(folder, index):
    mask = cv.imread(str(folder / f"{index}.pgm"), cv.IMREAD_GRAYSCALE)
    if mask is None:
        raise CaptureError("Personenmaske fehlt.")
    return cv.resize(mask, SIZE, interpolation=cv.INTER_LINEAR)


def register(background, points, gray, mask, prior):
    # Fit one background homography, never tracks on a moving person.
    guess = cv.perspectiveTransform(points, np.linalg.inv(prior))
    matches, status, _ = cv.calcOpticalFlowPyrLK(
        background,
        gray,
        points,
        guess,
        winSize=(19, 19),
        maxLevel=3,
        flags=cv.OPTFLOW_USE_INITIAL_FLOW,
    )
    x, y = matches[:, 0].round().astype(int).T
    valid = (status[:, 0] > 0) & (x >= 0) & (x < SIZE[0]) & (y >= 0) & (y < SIZE[1])
    valid[valid] &= mask[y[valid], x[valid]] < 32
    if valid.sum() < 14:
        return prior, False
    matrix, support = cv.findHomography(matches[valid], points[valid], cv.RANSAC, 1.8)
    if matrix is None or support.sum() < max(12, valid.sum() * 0.35):
        return prior, False
    corners = np.float32([[[0, 0], [640, 0], [640, 360], [0, 360]]])
    warped = cv.perspectiveTransform(corners, matrix)
    if (
        np.max(np.abs(warped - corners)) > 260
        or not 0.55 < cv.contourArea(warped) / 230400 < 1.6
    ):
        return prior, False
    return matrix, True


def align(folder, masks, count):
    # Anchor to one real image, to avoid accumulating drift over the clip.
    video = cv.VideoCapture(str(folder / "clip.mp4"))
    frames = []
    try:
        for i in range(count):
            ok, bgr = video.read()
            if not ok:
                raise CaptureError("Abgebrochene Aufnahme.")
            frames.append(
                cv.cvtColor(
                    cv.resize(bgr, SIZE, interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
                )
            )
    finally:
        video.release()
    ref = count // 2
    valid = (foreground(masks, ref) < 16).astype(np.uint8) * 255
    pts = cv.goodFeaturesToTrack(
        frames[ref], 550, 0.003, 8, mask=cv.erode(valid, np.ones((13, 13), np.uint8))
    )
    if pts is None or len(pts) < 18:
        raise CaptureError("Zu wenig sichtbarer Hintergrund.")
    transforms = [np.eye(3)] * count
    reliable = 1
    for direction in [-1, 1]:
        prev = np.eye(3)
        for i in range(ref + direction, count if direction > 0 else -1, direction):
            matrix, ok = register(
                frames[ref], pts, frames[i], foreground(masks, i), prev
            )
            if ok:
                prev = matrix
                reliable += 1
            transforms[i] = prev
    if reliable < 0.78 * count:
        raise CaptureError(f"Hintergrund zu unstetig ({reliable}/{count}).")
    return transforms, reliable


def clip_info(folder):
    info = json.loads((folder / "info.json").read_text())
    if abs(info["aspect"] - 16 / 9) > 0.02 or info["duration"] > 30:
        raise CaptureError(
            "Das Bewegungsexperiment unterstützt bis zu 30 Sekunden in 16:9."
        )
    if info["duration"] < 0.2:
        raise CaptureError("Die Aufnahme ist zu kurz.")
    return info


def reverse_interior(cache, count, stride):
    """Repeat the measured frames in reverse without duplicating either turn."""
    for i in range(count - 2, 0, -1):
        cache.seek(stride * i)
        block = cache.read(stride)
        if len(block) != stride:
            raise CaptureError("Unvollständige Schleife.")
        yield block


def color_reference(video, transforms):
    """Estimate a colour reference and local noise floor from separated times."""
    samples = []
    for i in np.linspace(0, len(transforms) - 1, min(len(transforms), 19), dtype=int):
        video.set(cv.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = video.read()
        if not ok:
            raise CaptureError("Unvollständige Videospur.")
        reduced = cv.resize(frame, SIZE, interpolation=cv.INTER_AREA)
        samples.append(cv.warpPerspective(reduced, transforms[i], SIZE))
    video.set(cv.CAP_PROP_POS_FRAMES, 0)
    reference = np.median(samples, axis=0).astype(np.uint8)
    noise = np.median([cv.absdiff(f, reference).max(axis=2) for f in samples], axis=0)
    return reference, np.clip(3 * noise + 10, 22, 100).astype(np.uint8)


def refine_silhouette(frame, matte, depth, reference, threshold):
    """Recover attached moving parts missed by segmentation, e.g. fingertips.

    Only trust residuals connected to a strong foreground seed. Motion over
    the ground often consists of shadows, so require a receding background
    or a colour change as well as a luminance change.
    """
    diff = cv.absdiff(frame, reference)
    change = diff.max(axis=2) > threshold
    if change.mean() > 0.28:
        return matte, depth
    delta = frame.astype(np.int16) - reference
    chroma = np.ptp(delta, axis=2)
    change &= (chroma > 12) | (depth < 90) | (matte > 100)
    kernel = np.ones((5, 5), np.uint8)
    region = cv.morphologyEx(change.astype(np.uint8), cv.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv.connectedComponentsWithStats(region)
    seeds = matte > 185
    n = np.bincount(labels[seeds], minlength=count)
    accept = (n >= 24) & (n > stats[:, cv.CC_STAT_AREA] * 0.33)
    accept[0] = False
    if not accept.any():
        return matte, depth
    candidates = accept[labels]
    # The nearest measured foreground, not the distant sky, sets depth
    # for newly linked pixels. Allow a short reach along narrow structures.
    dist, owner = cv.distanceTransformWithLabels(
        (~seeds).astype(np.uint8), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    # Do not drag a shadow or a static patch of ground with the feet.
    # Limit growth near the floor of each connected foreground instance.
    _, people, boxes, _ = cv.connectedComponentsWithStats(seeds.astype(np.uint8))
    limits = np.zeros(owner.max() + 1, np.float32)
    limits[owner[seeds]] = (
        boxes[:, cv.CC_STAT_TOP] + 0.88 * boxes[:, cv.CC_STAT_HEIGHT]
    )[people[seeds]]
    above_ground = np.arange(matte.shape[0])[:, None] < limits[owner]
    added = candidates & (dist < 46) & ~seeds & above_ground
    lookup = np.zeros(owner.max() + 1, np.uint8)
    lookup[owner[seeds]] = depth[seeds]
    matte[added] = np.maximum(matte[added], 210)
    depth[added] = np.maximum(depth[added], lookup[owner[added]])
    return matte, depth


def compile_layers(folder, masks, target):
    info = clip_info(folder)
    count = round(info["duration"] * 30)
    cv.setNumThreads(3)
    transforms, aligned = align(folder, masks, count)
    track = np.fromfile(
        folder / "depth.bin",
        np.uint8,
        count=info["count"] * info["width"] * info["height"],
    ).reshape(info["count"], info["height"], info["width"])
    target.mkdir(exist_ok=True, parents=True)
    bg = np.zeros((720, 1280, 3), np.uint8)
    base = np.zeros((360, 640), np.uint8)
    score = np.full(base.shape, -1, np.float32)
    occupancy = np.zeros_like(score)
    seen = np.zeros_like(score)
    # Reserve persistent silhouettes as unknown even when a mask briefly drops.
    # Otherwise one miss can bake a second person into the static plate.
    for i, matrix in enumerate(transforms):
        occupancy += cv.warpPerspective(foreground(masks, i), matrix, SIZE) / 255
        seen += cv.warpPerspective(np.ones(base.shape, np.uint8), matrix, SIZE)
    persistent = (occupancy / np.maximum(1, seen)) > 0.62
    scale = np.diag([2.0, 2.0, 1.0])
    inv = np.linalg.inv(scale)
    video = cv.VideoCapture(str(folder / "clip.mp4"))
    reference = color_reference(video, transforms) if aligned >= 0.97 * count else None
    # Both geometry channels share the video clock. Top two thirds RGB,
    # bottom-left alpha, bottom-right inverse depth.
    encoder = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        "1280x1080",
        "-r",
        "30",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "3",
        "-crf",
        "19",
        "-maxrate",
        "2400k",
        "-bufsize",
        "3600k",
        "-g",
        "30",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target / "motion.mp4"),
    ]
    coverage = []
    # Store only packed YUV420 frames on disk, never the full sequence in RAM.
    with (
        tempfile.TemporaryFile() as frames,
        subprocess.Popen(encoder, stdin=subprocess.PIPE) as writer,
    ):
        try:
            for index, matrix in enumerate(transforms):
                ok, bgr = video.read()
                if not ok:
                    raise CaptureError("Unvollständige Videospur.")
                rgb = cv.warpPerspective(
                    cv.resize(bgr, OUTPUT, interpolation=cv.INTER_AREA),
                    scale @ matrix @ inv,
                    OUTPUT,
                )
                alpha = cv.warpPerspective(foreground(masks, index), matrix, SIZE)
                depth = cv.warpPerspective(
                    cv.resize(plane_for_frame(track, index, info["fps"]), SIZE),
                    matrix,
                    SIZE,
                )
                if reference is not None:
                    alpha, depth = refine_silhouette(
                        cv.resize(rgb, SIZE, interpolation=cv.INTER_AREA),
                        alpha,
                        depth,
                        *reference,
                    )
                valid = cv.warpPerspective(np.ones_like(alpha), matrix, SIZE)
                # Take sharp observed pixels close to the reference time.
                # Select before blending to avoid ghosting and texture loss.
                visible = (cv.dilate(alpha, np.ones((15, 15), np.uint8)) < 12) & (
                    cv.erode(valid, np.ones((3, 3), np.uint8)) > 0
                )
                visible &= ~persistent
                quality = 1 - abs(index - count // 2) / count
                if reference is not None:
                    # Prefer samples resembling the temporal consensus. A
                    # transient shadow should not become part of the ground.
                    delta = cv.absdiff(
                        cv.resize(rgb, SIZE, interpolation=cv.INTER_AREA), reference[0]
                    )
                    quality = quality - 0.58 * (delta.max(axis=2) > reference[1])
                choose = visible & (score < quality)
                if choose.any():
                    base[choose] = np.maximum(depth[choose], 1)
                    np.copyto(score, quality, where=choose)
                    cv.copyTo(
                        rgb,
                        cv.resize(
                            choose.astype(np.uint8),
                            OUTPUT,
                            interpolation=cv.INTER_NEAREST,
                        ),
                        bg,
                    )
                coverage.append(float((alpha > 128).mean()))
                # Spread foreground depth to the contour, avoiding a long sheet
                # connecting the silhouette to the distant background.
                actor = cv.dilate(
                    np.where(alpha > 115, depth, 0).astype(np.uint8),
                    np.ones((9, 9), np.uint8),
                )
                actor = cv.GaussianBlur(actor, (7, 7), 1.25)
                actor = np.where(alpha > 10, np.maximum(actor, 1), 0).astype(np.uint8)
                # Keep the co-registered visible background too: it carries
                # moving shadows, handheld objects and contact details.
                actor = np.where(alpha > 10, actor, np.maximum(depth, 1)).astype(
                    np.uint8
                )
                actor[valid == 0] = 0
                bands = cv.cvtColor(np.hstack((alpha, actor)), cv.COLOR_GRAY2BGR)
                packed = cv.cvtColor(
                    np.vstack((rgb, bands)), cv.COLOR_BGR2YUV_I420
                ).tobytes()
                frames.write(packed)
                writer.stdin.write(packed)
            for block in reverse_interior(frames, count, len(packed)):
                writer.stdin.write(block)
        finally:
            video.release()
            writer.stdin.close()
    if writer.returncode or np.median(coverage) < 0.002:
        raise CaptureError("Keine stabilen Personenmasken.")
    # Remove tiny isolated islands where unstable masks exposed a false patch.
    base = cv.morphologyEx(base, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if not cv.imwrite(
        str(target / "background.jpg"), bg, [cv.IMWRITE_JPEG_QUALITY, 96]
    ) or not cv.imwrite(str(target / "surface.png"), base):
        raise CaptureError("Hintergrund konnte nicht gespeichert werden.")
    meta = {
        "frames": count,
        "pingPong": True,
        "fps": 30,
        "duration": count / 30,
        "aligned": aligned,
        "background": round(float((base > 0).mean()), 3),
    }
    (target / "layers.json").write_text(json.dumps(meta))
    return meta


def prepare_layers(folder, target, on_memory=None):
    clip_info(folder)
    with tempfile.TemporaryDirectory() as work:
        masks = Path(work)
        subprocess.run(
            [
                "swift",
                str(Path(__file__).with_name("people.swift")),
                str(folder / "clip.mp4"),
                str(masks),
            ],
            check=True,
        )
        meta = compile_layers(folder, masks, target)
    if meta["aligned"] >= 0.97 * meta["frames"] and meta["background"] > 0.90:
        if on_memory:
            on_memory()
        try:
            from experiments.memory import prepare_memory

            memory = prepare_memory(target)
            if memory:
                meta["memory"] = memory
                (target / "layers.json").write_text(json.dumps(meta))
        except Exception:  # noqa: BLE001 - optional processing must preserve the main reconstruction
            import traceback

            traceback.print_exc()
    return meta


if __name__ == "__main__":
    from . import jobs

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene", type=Path)
    scene = cli.parse_args().scene
    if jobs.state(scene)["stage"] != "ready":
        cli.error("Die Szene ist noch nicht fertig.")
    with tempfile.TemporaryDirectory(dir=scene) as scratch:
        temp = Path(scratch)
        try:
            meta = prepare_layers(scene / "spatial", temp)
        except CaptureError as exc:
            print(json.dumps({"error": str(exc)}))
            raise SystemExit(0) from exc
        dest = scene / "layers"
        dest.mkdir(exist_ok=True)
        from .bundle import layer_files

        for name in layer_files(meta):
            (temp / name).replace(dest / name)
        jobs.update(scene, layers=meta)
    print(json.dumps(meta))
