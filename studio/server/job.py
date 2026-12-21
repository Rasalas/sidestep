"""SideStep pipeline (filmPi) for one Studio room: video -> Pi3X cameras/depth -> 3DGS -> scene.spz.

Started by serve.py in .venv-gpu with the room folder as its only argument.
"""
import json
import math
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2 as cv
import numpy as np

import light
from raumspur.jobs import update

from gaussian_bench import film_pi, posed_pi, stereo_fit, tangent_seed

WEIGHTS = Path(__file__).resolve().parent / ".tools/pi3x.safetensors"
MIN_FRAMES = 176
MIN_SECONDS = 3.0


class Failure(Exception):
    pass


def probe(movie):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=width,height,nb_read_packets,avg_frame_rate:stream_side_data=rotation:format=duration",
         "-of", "json", str(movie)],
        capture_output=True, text=True,
    )
    if out.returncode:
        raise Failure("This file could not be read as a video.")
    data = json.loads(out.stdout)
    if not data.get("streams"):
        raise Failure("This file has no video track.")
    s = data["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    rot = next((int(float(d.get("rotation", 0))) for d in s.get("side_data_list", []) if "rotation" in d), 0)
    if abs(rot) % 180 == 90:
        w, h = h, w
    seconds = float(data.get("format", {}).get("duration") or 0)
    frames = int(s.get("nb_read_packets") or 0)
    return w, h, seconds, frames


def normalize(src, dst):
    """Upright landscape 640x480 with enough frames. Portrait clips are turned on their side;
    filmPi's rotation probe turns them back."""
    w, h, seconds, frames = probe(src)
    if seconds < MIN_SECONDS:
        raise Failure(f"Video is {seconds:.1f} s long. Please film at least {MIN_SECONDS:.0f} seconds.")
    chain = []
    portrait = h > w
    if portrait:
        chain.append("transpose=clock")
        w, h = h, w
    # Centre crop to 4:3, the frame size the pipeline was tuned on.
    if w * 3 > h * 4:
        chain.append("crop=ih*4/3:ih")
    elif w * 3 < h * 4:
        chain.append("crop=iw:iw*3/4")
    chain.append("scale=640:480:flags=area,setsar=1")
    fps = frames / seconds if frames and seconds else 30
    target = max(min(fps, 30.0), math.ceil(MIN_FRAMES / seconds))
    chain.append(f"fps={target:.3f}")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-an", "-vf", ",".join(chain),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", str(dst)],
        check=True,
    )
    return {"portrait": portrait, "seconds": seconds, "fps": target}


def free_gpu():
    """ComfyUI on this machine keeps models in VRAM. Ask it to unload them when it is idle."""
    try:
        used = int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        ).split()[0])
    except Exception:
        return
    if used < 3000:
        return
    try:
        with urllib.request.urlopen("http://127.0.0.1:8188/queue", timeout=3) as r:
            q = json.load(r)
        if q.get("queue_running") or q.get("queue_pending"):
            return
        req = urllib.request.Request(
            "http://127.0.0.1:8188/free", data=b'{"unload_models":true,"free_memory":true}',
            headers={"Content-Type": "application/json"}, method="POST",
        )
        urllib.request.urlopen(req, timeout=10).read()
        time.sleep(2)
    except Exception:
        pass


def hook(root, start):
    """Report filmPi's stages and training steps into scene.json."""

    def wrap(fn, stage, message):
        def inner(*a, **k):
            update(root, stage=stage, message=message)
            return fn(*a, **k)
        return inner

    film_pi.decode = wrap(film_pi.decode, "prepare", "Picking 160 frames")
    film_pi.predict = wrap(film_pi.predict, "model", "Estimating cameras and depth")
    tangent_seed.seed = wrap(tangent_seed.seed, "seed", "Seeding surfaces")
    film_pi.train = wrap(film_pi.train, "training", "Training splats")
    film_pi.pack = wrap(film_pi.pack, "export", "Packing SPZ")

    def progress(*args, **kwargs):
        if len(args) > 2 and isinstance(args[2], int):
            update(root, stage="training", step=args[2], splats=int(args[3]))
        print(*args, **kwargs, flush=True)

    stereo_fit.print = progress


def export(root, built, movie, turns):
    pred = np.load(built / "prediction.npz")
    e = pred["e"].astype(np.float64)  # world-to-camera, OpenCV axes, input frames
    k = pred["k"].astype(np.float64)
    # filmPi ran the model on frames turned by `turns` quarter turns; that view's up is the true up.
    r = np.linalg.matrix_power(np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]]), turns % 4)
    cam_up = r.T @ np.array([0, -1.0, 0])
    cameras = []
    for i in range(len(e)):
        rot = e[i, :3, :3].T
        cameras.append({
            "position": (-rot @ e[i, :3, 3]).tolist(),
            "forward": rot[:, 2].tolist(),
            "up": (rot @ cam_up).tolist(),
            "fov": float(np.degrees(2 * np.arctan(480 / (2 * k[i, 1, 1])))),
            "image": int(pred["ids"][i]) + 1,
        })

    splats = np.load(built / "anchored1200" / "rgb.npy") if (built / "anchored1200").exists() else None
    if splats is None:
        raise Failure("Training output is missing.")
    keep = splats[splats[:, 9] > 0.5]
    rng = np.random.default_rng(0)
    if len(keep) > 80000:
        keep = keep[rng.choice(len(keep), 80000, replace=False)]
    cloud = np.empty((len(keep), 7), dtype="<f4")
    cloud[:, :3] = keep[:, :3]
    cloud[:, 3:6] = np.clip(keep[:, 6:9] * 255, 0, 255)
    cloud[:, 6] = 1
    cloud.tofile(root / "points.bin")
    (root / "cameras.json").write_text(json.dumps({
        "cameras": cameras,
        "center": np.median(cloud[:, :3], axis=0).tolist(),
        "points": len(cloud),
        "supported": len(cloud),
        "pipeline": "sidestep",
    }, allow_nan=False))

    # Thumbnails of the selected frames; the middle one doubles as the cover.
    thumbs = root / "thumbs"
    thumbs.mkdir(exist_ok=True)
    wanted = {int(f): j for j, f in enumerate(pred["ids"])}
    cap = cv.VideoCapture(str(movie))
    i = 0
    mid = len(wanted) // 2
    while wanted:
        ok, bgr = cap.read()
        if not ok:
            break
        if i in wanted:
            j = wanted.pop(i)
            size = (840, 630) if j == mid else (240, 180)
            small = np.rot90(cv.resize(bgr, size, interpolation=cv.INTER_AREA), turns)  # upright, as the model saw it
            cv.imwrite(str(thumbs / f"{j}.jpg"), np.ascontiguousarray(small), [cv.IMWRITE_JPEG_QUALITY, 84])
        i += 1
    cap.release()
    light.write(splats, root / "scene-light.spz")
    shutil.move(built / "scene.spz", root / "scene.spz")
    return len(cameras), len(splats)


def main(root):
    start = time.time()
    try:
        sources = sorted((root / "sources").iterdir())
        if len(sources) != 1 or sources[0].suffix.lower() not in {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}:
            raise Failure("The SideStep pipeline takes exactly one video.")
        extract = root / "extract"
        extract.mkdir(exist_ok=True)
        movie = extract / "clip.mp4"
        update(root, stage="prepare", message="Normalizing video")
        info = normalize(sources[0], movie)
        shutil.rmtree(root / "sources")
        free_gpu()
        update(root, stage="model", message="Loading Pi3X")
        cv.setNumThreads(1)
        net = posed_pi.load(WEIGHTS)
        hook(root, start)
        work = root / "train"
        film_pi.run(net, movie, work)
        built = work / film_pi.TAG / movie.stem
        rec = json.loads((built / "times.json").read_text())
        registered, splats = export(root, built, movie, rec["model"]["turns"])
        (root / "sidestep.json").write_text(json.dumps({
            "turns": rec["model"]["turns"], "seconds": rec["seconds"], "total": rec["total"],
            "peak_mb": rec["peak_mb"], "frames": rec["frames"], **info,
        }))
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(extract, ignore_errors=True)
        update(root, stage="ready", message="Ready", registered=registered, splats=splats,
               seconds=round(time.time() - start))
    except Failure as exc:
        update(root, stage="error", message=str(exc))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        text = str(exc)
        if "out of memory" in text.lower():
            text = "The GPU ran out of memory. Another program may be using it."
        elif "decoded frames" in text:
            text = "The video has too few frames."
        update(root, stage="error", message=text[:300] or "Reconstruction failed")
        sys.exit(1)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
