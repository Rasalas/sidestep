"""SideStep Studio: the Studio UI at /, the reconstruction API at /api.

Run `studio/server/setup.sh` once, then `studio/server/start.sh`.
"""
import asyncio
import json
import os
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TOOLS = HERE / ".tools"
os.environ.setdefault("RAUMSPUR_LIBRARY", str(HERE / "scenes"))
os.environ.setdefault("RAUMSPUR_BRUSH", str(TOOLS / "brush-app-x86_64-unknown-linux-gnu/brush_app"))

import uvicorn  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.responses import FileResponse, JSONResponse, RedirectResponse  # noqa: E402
from starlette.routing import Mount, Route  # noqa: E402
from starlette.staticfiles import StaticFiles  # noqa: E402

from raumspur import jobs, server  # noqa: E402
from raumspur.server import app as backend  # noqa: E402

# Extra host names the Studio answers to, e.g. the machine's LAN and Tailscale names.
HOSTS = [h for h in os.getenv("SIDESTEP_HOSTS", "").replace(",", " ").split() if h]
for middleware in backend.user_middleware:
    if middleware.cls.__name__ == "TrustedHostMiddleware":
        middleware.kwargs["allowed_hosts"] = [*middleware.kwargs["allowed_hosts"], *HOSTS]

GPU_PYTHON = HERE / ".venv-gpu/bin/python"
JOB = HERE / "job.py"
DEMOS_LIGHT = TOOLS / "demos-light"

# The SideStep pipeline (filmPi) is a profile next to the COLMAP ones. It needs torch and gsplat,
# so it runs in its own venv; cancel, delete and recovery stay with the Raumspur worker.
jobs.PROFILES["sidestep"] = jobs.Profile(640, 160, 1200, 600000)
_start = server.worker.start


def job_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{HERE}:{TOOLS / 'pi3repo'}"
    env["PATH"] = f"{TOOLS / 'ffmpeg/bin'}:{env.get('PATH', '/usr/bin:/bin')}"
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    return env


def start(root):
    worker = server.worker
    if jobs.state(root).get("profile") != "sidestep":
        return _start(root)
    worker.collect()
    if worker.process is not None:
        raise RuntimeError("Es läuft bereits eine Berechnung.")
    with (root / "process.log").open("wb") as stream:
        worker.process = subprocess.Popen(
            [str(GPU_PYTHON), "-u", str(JOB), str(root)], cwd=HERE, env=job_env(),
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
        )
    worker.root = root


server.worker.start = start


async def home(request):
    return RedirectResponse("/studio/" + (("?" + request.url.query) if request.url.query else ""))


async def orient(request):
    # Per-room roll correction (0-3 quarter turns), stored inside the room folder so delete removes it.
    scene_id = request.path_params["scene_id"]
    root = jobs.LIBRARY / scene_id
    host = request.headers.get("host", "").split(":")[0]
    if host not in [*HOSTS, "localhost", "127.0.0.1"]:
        return JSONResponse({"detail": "Host not allowed"}, 400)
    if not re.fullmatch("[a-f0-9]{32}", scene_id) or not (root / "scene.json").is_file():
        return JSONResponse({"detail": "Room not found"}, 404)
    target = root / "orient.json"
    if request.method == "PUT":
        if request.headers.get("x-raumspur") != "local":
            return JSONResponse({"detail": "Local requests only"}, 403)
        roll = (await request.json()).get("roll")
        if roll not in (0, 1, 2, 3):
            return JSONResponse({"detail": "roll must be 0-3"}, 400)
        target.write_text(json.dumps({"roll": roll}))
    data = json.loads(target.read_text()) if target.is_file() else {"roll": 0}
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


async def spz(request):
    scene_id, name = request.path_params["scene_id"], request.path_params["name"]
    target = jobs.LIBRARY / scene_id / f"{name}.spz"
    if not re.fullmatch("[a-f0-9]{32}", scene_id) or name not in ("scene", "scene-light") or not target.is_file():
        return JSONResponse({"detail": "Room not found"}, 404)
    return FileResponse(target, headers={"Cache-Control": "no-store"})


async def light_demo(request):
    # 150k-splat copies of the demo rooms, made by setup.sh with light.py.
    target = DEMOS_LIGHT / f"room-{request.path_params['demo_id']}.spz"
    if not re.fullmatch("[0-9]{8}", request.path_params["demo_id"]) or not target.is_file():
        return JSONResponse({"detail": "Demo not found"}, 404)
    return FileResponse(target)


site = Starlette(
    routes=[
        Route("/", home),
        Route("/studio-api/orient/{scene_id}", orient, methods=["GET", "PUT"]),
        Route("/studio-api/rooms/{scene_id}/{name}.spz", spz),
        Route("/studio-api/demos/room-{demo_id}.spz", light_demo),
        Mount("/studio", StaticFiles(directory=REPO / "studio", html=True)),
        Mount("/viewer", StaticFiles(directory=REPO / "viewer", html=True)),
        Mount("/docs", StaticFiles(directory=REPO / "docs", html=True)),
    ]
)


async def app(scope, receive, send):
    if scope["type"] == "lifespan" or scope.get("path", "").startswith("/api/"):
        await backend(scope, receive, send)
    else:
        await site(scope, receive, send)


async def main():
    host = os.getenv("SIDESTEP_LISTEN", "127.0.0.1")
    port = int(os.getenv("SIDESTEP_PORT", "8750"))
    await uvicorn.Server(uvicorn.Config(app, host=host, port=port, access_log=False)).serve()


if __name__ == "__main__":
    asyncio.run(main())
