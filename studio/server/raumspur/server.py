"""Loopback-only desktop API. No arbitrary paths or network URLs are accepted."""

import asyncio
import fcntl
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import FiniteFloat
from starlette.datastructures import UploadFile
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import bundle, jobs
from .media import MAX_FILES, PHOTOS, VIDEOS, CaptureError

worker = jobs.Worker()
max_bytes = 4 * 1024**3


def scenes():
    return [
        p.parent
        for p in jobs.LIBRARY.glob("*/scene.json")
        if re.fullmatch("[a-f0-9]{32}", p.parent.name)
    ]


@asynccontextmanager
async def lifespan(app):
    # A second instance must never mark a running job abandoned.
    jobs.LIBRARY.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (jobs.LIBRARY / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Die Szenenbibliothek ist schon geöffnet.") from exc
        recover()
        try:
            yield
        finally:
            worker.cancel()


def recover():
    for root in scenes():
        if jobs.state(root)["stage"] not in jobs.TERMINAL:
            jobs.update(
                root, stage="error", message="Die letzte Berechnung wurde unterbrochen."
            )
            jobs.clean_scratch(root)


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)


@app.middleware("http")
async def local_only(request: Request, call_next):
    if request.method not in {"GET", "HEAD"}:
        if request.headers.get("x-raumspur") != "local":
            return JSONResponse({"detail": "Nur lokale Anfragen zulässig."}, 403)
        if int(request.headers.get("content-length", 0)) > max_bytes + 1024**2:
            return JSONResponse({"detail": "Maximal 4 GiB pro Import."}, 413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["X-Frame-Options"] = (
        "SAMEORIGIN"
        if request.url.path.startswith("/live/") or request.url.path == "/spatial.html"
        else "DENY"
    )
    if request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-store"
    return response


def machine():
    if platform.system() == "Darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    return platform.machine()


CHIP = machine()


def missing():
    tools = [tool for tool in ("ffmpeg", "ffprobe") if not shutil.which(tool)]
    if not os.access(jobs.BRUSH, os.X_OK):
        tools.append("Brush")
    return tools


@app.get("/api/scenes")
async def library():
    worker.collect()
    entries = sorted(
        (jobs.state(root) for root in scenes()),
        key=lambda entry: entry["created"],
        reverse=True,
    )
    return {"chip": CHIP, "scenes": entries, "missing": missing()}


def store_uploads(folder, files):
    folder.mkdir()
    for i, file in enumerate(files):
        target = folder / f"{i:04d}{Path(file.filename).suffix.lower()}"
        with target.open("wb") as stream:
            shutil.copyfileobj(file.file, stream, 1024**2)


import_lock = asyncio.Lock()
extracting = set()


@app.post("/api/motion")
async def motion(request: Request):
    """Preview a short video loop without storing it in the scene library."""
    worker.collect()
    if import_lock.locked() or worker.process is not None:
        raise HTTPException(409, "Eine Berechnung läuft bereits.")
    async with import_lock, request.form(max_files=1, max_fields=2) as data:
        movie = data.get("media")
        if (
            not isinstance(movie, UploadFile)
            or not movie.filename
            or Path(movie.filename).suffix.lower() not in VIDEOS
        ):
            raise HTTPException(400, "Bitte ein einzelnes Video auswählen.")
        if movie.size > max_bytes:
            raise HTTPException(413, "Maximal 4 GiB pro Video.")
        try:
            start = float(data.get("start", "0"))
            region = None
            if not 0 <= start <= 86400:
                raise ValueError
            if data.get("region"):
                x, y, w, h = map(float, str(data["region"]).split(","))
                if not (
                    0 <= x and 0 <= y and 0.05 <= w <= 1 - x and 0.05 <= h <= 1 - y
                ):
                    raise ValueError
                region = (x, y, w, h)
        except (ValueError, TypeError):
            raise HTTPException(400, "Bitte Startzeit und Auswahl prüfen.") from None
        from .motion import analyze

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            await asyncio.to_thread(store_uploads, folder / "sources", [movie])
            source = next((folder / "sources").iterdir())
            try:
                return await asyncio.to_thread(analyze, source, folder, start, region)
            except CaptureError as exc:
                raise HTTPException(422, str(exc)) from exc


@app.post("/api/scenes", status_code=202)
async def create(request: Request):
    worker.collect()
    if import_lock.locked() or worker.process is not None:
        raise HTTPException(409, "Eine Berechnung läuft bereits.")
    async with import_lock, request.form(max_files=MAX_FILES, max_fields=3) as data:
        files = data.getlist("media")
        title = str(data.get("title", "")).strip()
        profile = data.get("profile", "quick")
        if not title or len(title) > 80 or profile not in jobs.PROFILES:
            raise HTTPException(400, "Bitte Szenenname und Profil prüfen.")
        if not files or any(
            not isinstance(f, UploadFile)
            or not f.filename
            or Path(f.filename).suffix.lower() not in PHOTOS | VIDEOS
            for f in files
        ):
            raise HTTPException(
                400, "Bitte nur unterstützte Bilder und Videos auswählen."
            )
        if sum(f.size for f in files) > max_bytes:
            raise HTTPException(413, "Maximal 4 GiB pro Import.")
        videos = sum(Path(f.filename).suffix.lower() in VIDEOS for f in files)
        needed = missing()
        if profile == "depth":
            from .depth import WEIGHTS

            if videos != 1 or len(files) != 1:
                raise HTTPException(
                    400, "Für Tiefenvideo ein einzelnes Video auswählen."
                )
            needed = [tool for tool in needed if tool != "Brush"]
            if not WEIGHTS.is_file():
                needed.append("Depth Anything V2 (setup.sh ausführen)")
        if needed:
            raise HTTPException(503, "Für die Berechnung fehlt " + ", ".join(needed))
        if not videos and len(files) < 5:
            raise HTTPException(400, "Mindestens fünf Fotos oder ein Video auswählen.")
        if (
            profile != "depth"
            and len(files) + 3 * videos > jobs.PROFILES[profile].frames
        ):
            raise HTTPException(
                400, "Zu viele Aufnahmen für dieses Profil. Bitte Auswahl verkleinern."
            )
        root = jobs.new_scene(title, profile, len(files))
        try:
            await asyncio.to_thread(store_uploads, root / "sources", files)
            worker.start(root)
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise
        return jobs.state(root)


def scene_root(scene_id):
    root = jobs.LIBRARY / scene_id
    if (
        not re.fullmatch("[a-f0-9]{32}", scene_id)
        or not (root / "scene.json").is_file()
    ):
        raise HTTPException(404, "Szene nicht gefunden.")
    return root


@app.post("/api/scenes/{scene_id}/cancel")
async def cancel(scene_id: str):
    root = scene_root(scene_id)
    if worker.root != root:
        raise HTTPException(409, "Keine laufende Berechnung.")
    worker.cancel()
    return jobs.state(root)


@app.post("/api/scenes/{scene_id}/subject")
async def extract_subject(scene_id: str):
    root = scene_root(scene_id)
    worker.collect()
    current = jobs.state(root)
    if current.get("profile") in {"depth", "synthetic"}:
        raise HTTPException(422, "Freistellung benötigt eine Fotorekonstruktion.")
    if current.get("subject") and (root / "subject.ply").is_file():
        return current["subject"]
    return await extract(root, "subject")


@app.post("/api/scenes/{scene_id}/layers")
async def extract_layers(scene_id: str):
    root = scene_root(scene_id)
    current = jobs.state(root)
    if current.get("layers") and (root / "layers/motion.mp4").is_file():
        return current["layers"]
    info = current.get("spatial") or {}
    if (
        abs(info.get("aspect", 0) - 16 / 9) > 0.02
        or not 0.2 <= info.get("duration", 0) <= 30
    ):
        raise HTTPException(
            422,
            "Der 4D-Versuch braucht ein Tiefenvideo in 16:9 mit höchstens 30 Sekunden.",
        )
    return await extract(root, "layers")


async def extract(root, kind):
    current = jobs.state(root)
    worker.collect()
    label = "4D-Versuch" if kind == "layers" else "Freistellung"
    if (
        current["stage"] != "ready"
        or import_lock.locked()
        or worker.process is not None
    ):
        raise HTTPException(409, "Bitte zuerst die laufende Berechnung abschließen.")
    if platform.system() != "Darwin" or not shutil.which("swift"):
        raise HTTPException(503, f"{label} benötigt macOS und die Swift-Werkzeuge.")
    async with import_lock:
        extracting.add(root)
        try:
            with (root / "process.log").open("ab") as log:
                process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "raumspur." + kind,
                    str(root),
                    cwd=jobs.BASE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=log,
                )
                output, _ = await process.communicate()
            if process.returncode:
                raise HTTPException(
                    422,
                    f"{label} fehlgeschlagen. Prüfe macOS Vision und Swift. Details in process.log.",
                )
            result = json.loads(output)
            if "error" in result:
                raise HTTPException(422, result["error"])
            if kind == "subject":
                jobs.update(root, subject=result)
            return result
        finally:
            extracting.discard(root)


@app.delete("/api/scenes/{scene_id}")
async def delete(scene_id: str):
    worker.collect()
    root = scene_root(scene_id)
    if (
        jobs.state(root)["stage"] not in jobs.TERMINAL
        or worker.root == root
        or root in extracting
    ):
        raise HTTPException(409, "Bitte zuerst die Berechnung beenden.")
    shutil.rmtree(root)
    return {"deleted": scene_id}


@app.get("/api/scenes/{scene_id}/viewer.zip")
async def viewer_archive(
    scene_id: str,
    cm: int = 160,
    reference: FiniteFloat | None = None,
    ground: FiniteFloat | None = None,
    floor: FiniteFloat | None = None,
    video: bool = False,
):
    root = scene_root(scene_id)
    if jobs.state(root)["stage"] != "ready":
        raise HTTPException(409, "Bitte zuerst die Berechnung abschließen.")
    if video and not jobs.state(root).get("spatial"):
        raise HTTPException(404, "Kein Tiefenvideo verfügbar.")
    if jobs.state(root)["profile"] == "depth":
        video = True
    if not 30 <= cm <= 250:
        raise HTTPException(400, "Ungültige Kamerahöhe.")
    values = {"cm": cm, "reference": reference, "ground": ground, "floor": floor}
    archive = tempfile.TemporaryFile()  # noqa: SIM115 - streamed after the route returns, closed by chunks()
    try:
        await asyncio.to_thread(
            bundle.pack_video if video else bundle.pack,
            root,
            archive,
            {k: v for k, v in values.items() if v is not None},
        )
        length = archive.tell()
        archive.seek(0)
    except BaseException:
        archive.close()
        raise

    def chunks():
        with archive:
            while chunk := archive.read(1024**2):
                yield chunk

    return StreamingResponse(
        chunks(),
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="Raumspur-Viewer.zip"',
            "Content-Length": str(length),
        },
    )


@app.get("/api/scenes/{scene_id}/{asset:path}")
async def asset(scene_id: str, asset: str):
    root = scene_root(scene_id)
    if asset == "preview.ply":
        current = jobs.state(root)
        if current["stage"] == "training" and (root / "train" / asset).exists():
            return FileResponse(root / "train" / asset)
        if current["stage"] == "ready":
            return FileResponse(root / "scene.ply")
    if (
        not re.fullmatch(
            r"instances/(?:index\.json|\d{1,2}\.(?:jpg|splat))|structure/[0-4]\.webp|"
            r"detail/\d{1,3}(?:-small\.jpg|\.bin|\.jpg)|"
            r"layers/(?:motion\.mp4|background\.jpg|surface\.png|memory\.(?:json|png)|layers\.json)|"
            r"cameras\.json|points\.bin|scene\.ply|subject\.ply|thumbs/\d{1,3}\.jpg|spatial/(?:cover\.jpg|clip\.mp4|info\.json|depth\.bin)",
            asset,
        )
        or not (root / asset).is_file()
    ):
        raise HTTPException(404, "Datei nicht verfügbar.")
    return FileResponse(root / asset)


modules = jobs.BASE / "node_modules"
for name, folder in {
    "three": "three/build",
    "addons": "three/examples/jsm",
    "spark": "@sparkjsdev/spark/dist",
    "icons": "lucide/dist/umd",
    "manrope": "@fontsource-variable/manrope/files",
    "newsreader": "@fontsource-variable/newsreader/files",
}.items():
    if (modules / folder).is_dir():
        app.mount("/vendor/" + name, StaticFiles(directory=modules / folder))
# SideStep Studio serves its own UI; the Raumspur desktop UI is only mounted where it exists.
if (jobs.BASE / "web").is_dir():
    app.mount("/", StaticFiles(directory=jobs.BASE / "web", html=True))
