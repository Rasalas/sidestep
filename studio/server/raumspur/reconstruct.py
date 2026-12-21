"""Sparse reconstruction, independent of the Gaussian trainer."""

import json
from pathlib import Path

import numpy as np
import pycolmap as pc
from PIL import Image

from .media import CaptureError

THREADS = 6


def best_model(result, directory, strict=False):
    candidates = []
    for index, model in result.items():
        n = model.num_reg_images()
        points = model.num_points3D()
        if n < 4 or points < 50:
            continue
        if strict and (
            n < 8
            or points < max(200, 12 * n)
            or not model.compute_mean_reprojection_error() < 1.25
            or model.compute_mean_track_length() < 2.5
        ):
            continue
        candidates.append((directory / str(index), model))
    return max(
        candidates,
        key=lambda pair: (pair[1].num_reg_images(), pair[1].num_points3D()),
        default=None,
    )


def retry_video(db, images, models, ratio):
    # The database contains only disposable extracted features and matches.
    # Each candidate model saves its own cameras for subsequent undistortion.
    with pc.Database.open(db) as store:
        for c in store.read_all_cameras():
            pin = pc.Camera.create_from_model_name(
                c.camera_id,
                "SIMPLE_PINHOLE",
                ratio * max(c.width, c.height),
                c.width,
                c.height,
            )
            pin.has_prior_focal_length = True
            store.update_camera(pin)
    opts = pc.IncrementalPipelineOptions(
        min_model_size=4, num_threads=THREADS, random_seed=42
    )
    opts.ba_refine_focal_length = opts.ba_refine_extra_params = False
    opts.mapper.init_max_forward_motion = 1.0
    opts.mapper.init_min_tri_angle = 3.0
    opts.mapper.init_min_num_inliers = 45
    opts.mapper.abs_pose_min_num_inliers = 18
    opts.mapper.abs_pose_min_inlier_ratio = 0.15
    opts.mapper.abs_pose_refine_focal_length = False
    opts.mapper.abs_pose_refine_extra_params = False
    opts.min_focal_length_ratio = 0.45
    opts.max_focal_length_ratio = 1.6
    opts.triangulation.ignore_two_view_tracks = False
    opts.triangulation.min_angle = opts.mapper.filter_min_tri_angle = 1
    opts.ba_global_max_num_iterations = 40
    opts.ba_local_max_num_iterations = 20
    directory = models / f"fixed-{ratio}"
    directory.mkdir()
    return best_model(
        pc.incremental_mapping(db, images, directory, options=opts),
        directory,
        strict=True,
    )


def disjoint_models(result, directory):
    """Retain distinct reconstructions. A second fit of the same photos is not another scene."""
    options = []
    for index, model in result.items():
        candidate = best_model({index: model}, directory)
        if candidate is not None:
            options.append(candidate)
    used = set()
    for path, model in sorted(
        options,
        key=lambda pair: (
            -pair[1].num_reg_images(),
            -pair[1].num_points3D(),
            str(pair[0]),
        ),
    ):
        names = {im.name for im in model.images.values()}
        if names and names.isdisjoint(used):
            used.update(names)
            yield path, model


def reconstruct(root, names, ordered, report, *, separate=False):
    db = root / "tracks.db"
    images = root / "images"
    report("features", "Bildmerkmale suchen", len(names))
    extraction = pc.FeatureExtractionOptions(num_threads=THREADS)
    extraction.sift.max_num_features = 5000
    pc.extract_features(
        db,
        images,
        camera_mode=pc.CameraMode.PER_FOLDER,
        extraction_options=extraction,
        device=pc.Device.cpu,
    )
    report("matching", "Gemeinsame Details abgleichen", len(names))
    matching = pc.FeatureMatchingOptions(num_threads=THREADS)
    if ordered and len(names) > 28:
        pc.match_sequential(db, matching_options=matching, device=pc.Device.cpu)
    else:
        pc.match_exhaustive(db, matching_options=matching, device=pc.Device.cpu)
    report("mapping", "Kamerapositionen berechnen", len(names))
    models = root / "models"
    models.mkdir()
    opts = pc.IncrementalPipelineOptions(
        min_model_size=4, num_threads=THREADS, random_seed=42
    )
    result = pc.incremental_mapping(db, images, models, options=opts)
    best = best_model(result, models)
    # A forward-looking clip can have plenty of tracks but fail the default
    # lateral-baseline test. Try fixed phone-like intrinsics only on weak videos.
    if (
        ordered
        and len(names) >= 10
        and (not best or best[1].num_reg_images() < 0.35 * len(names))
    ):
        for ratio in (0.84, 0.5):
            report("mapping", "Alternative Kamerabrennweite prüfen", len(names))
            candidate = retry_video(db, images, models, ratio)
            if candidate and (
                not best or candidate[1].num_reg_images() > best[1].num_reg_images()
            ):
                best = candidate
            if best and best[1].num_reg_images() >= 0.8 * len(names):
                break
    if not best:
        raise CaptureError(
            "Kein räumlicher Zusammenhang gefunden. Dieselben Details aus mehreren Positionen aufnehmen oder Tiefenvideo wählen."
        )
    if separate:
        parts = list(disjoint_models(result, models)) if not ordered else [best]
        groups = []
        for i, (path, model) in enumerate(parts):
            dest = root / f"part-{i}"
            dest.mkdir()
            report("geometry", "Aufnahmen entzerren", model.num_reg_images())
            try:
                info = undistort(path, images, dest)
            except (CaptureError, RuntimeError):
                if len(parts) == 1:
                    raise
                continue
            groups.append((dest, info))
        return groups
    report("geometry", "Aufnahmen entzerren", len(names))
    return undistort(best[0], images, root)


def undistort(model_path, images, root):
    dataset = root / "dataset"
    dataset.mkdir()
    pc.undistort_images(dataset, model_path, images, num_threads=THREADS)
    model = pc.Reconstruction(dataset / "sparse")
    return describe(model, root)


def describe(model, root):
    # Store xyz, sRGB and observation count. Counts measure support, not completeness.
    cloud = np.empty((model.num_points3D(), 7), dtype="<f4")
    for i, point in enumerate(model.points3D.values()):
        cloud[i, :3] = point.xyz
        cloud[i, 3:6] = point.color
        cloud[i, 6] = point.track.length()
    if not np.isfinite(cloud).all() or len(cloud) < 50:
        raise CaptureError(
            "Die Punktwolke ist instabil. Bitte mehr Perspektiven aufnehmen."
        )
    cloud.tofile(root / "points.bin")
    centers = np.median(cloud[:, :3], axis=0)
    cameras = []
    (root / "thumbs").mkdir()
    for i, im in enumerate(
        sorted(model.images.values(), key=lambda im: Path(im.name).name)
    ):
        world = im.cam_from_world().inverse()
        camera = model.cameras[im.camera_id]
        with Image.open(root / "dataset" / "images" / im.name) as image:
            # The handheld gallery uses the centre view as its large cover.
            image.thumbnail(
                (840, 840) if i == model.num_reg_images() // 2 else (240, 160)
            )
            image.save(root / "thumbs" / f"{i}.jpg", quality=84)
        cameras.append(
            {
                "position": world.translation.tolist(),
                "forward": world.rotation.matrix()[:, 2].tolist(),
                "up": (-world.rotation.matrix()[:, 1]).tolist(),
                "fov": float(
                    np.degrees(
                        2 * np.arctan(camera.height / (2 * camera.focal_length_y))
                    )
                ),
                "image": int(Path(im.name).stem) + 1,
            }
        )
    scene = {
        "cameras": cameras,
        "center": centers.tolist(),
        "points": len(cloud),
        "supported": int((cloud[:, 6] >= 4).sum()),
    }
    (root / "cameras.json").write_text(json.dumps(scene, allow_nan=False))
    return {
        "registered": len(cameras),
        "points": len(cloud),
        "supported": scene["supported"],
    }
