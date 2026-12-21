"""Isolate log-scale from the spatial deformation learned by motionFit."""

import argparse
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import torch

from . import motion_scene, rgb_large
from .motion_depth import agreement, learn, resize

TAG = "shape"
FILES = (*motion_scene.WORKER, "motion_anchor.py")


def preserve_scale(depth, fit):
    """Project out the shared scale, including the DC component of view and spatial terms."""
    if (
        depth.shape != fit.shape
        or not torch.isfinite(fit).all()
        or not (fit > 0).all()
        or not torch.isfinite(depth).all()
        or not (depth > 0).all()
    ):
        raise ValueError("Invalid depth field")
    scale = (fit / depth).median()
    return fit / scale, scale


def shape_only(depth, target, weights):
    fitted, stats = learn(depth, target, weights)
    anchored, scale = preserve_scale(depth, fitted)
    stats["unconstrained_agreement"] = stats.pop("agreement_after")
    stats["removed"] = float(scale)
    stats["agreement_after"] = agreement(
        resize(anchored, target.shape[-2:]), target, weights
    )
    stats["anchored_correction"] = float((anchored / depth).log().abs().mean())
    return anchored, stats


def run(net, movie, root):
    # Reuse the frozen acquisition and training code; patch only the depth rule
    # and output provenance for the duration of this isolated worker.
    with (
        patch.object(motion_scene, "learn", shape_only),
        patch.object(motion_scene, "TAGS", ("motionPrior", TAG)),
        patch.object(motion_scene, "WORKER", FILES),
    ):
        motion_scene.run(net, movie, root, TAG)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("movies", type=Path, nargs="+")
    args = cli.parse_args()
    cv.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    net = rgb_large.load(args.weights)
    for movie in args.movies:
        run(net, movie, args.root)
