"""A single local process group keeps memory use predictable and supports cancellation."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

BASE = Path(__file__).resolve().parents[1]
LIBRARY = Path(os.getenv("RAUMSPUR_LIBRARY", BASE / "scenes")).expanduser().resolve()
BRUSH = Path(
    os.getenv(
        "RAUMSPUR_BRUSH", BASE / ".tools/brush-app-aarch64-apple-darwin/brush_app"
    )
).resolve()
TERMINAL = {"ready", "error", "cancelled"}


@dataclass(frozen=True)
class Profile:
    size: int
    frames: int
    steps: int
    splats: int


PROFILES = {
    "depth": Profile(1920, 1, 0, 0),
    "quick": Profile(864, 64, 1200, 250000),
    "detail": Profile(1440, 140, 4800, 720000),
}


def state(root):
    return json.loads((root / "scene.json").read_text())


def update(root, **values):
    current = state(root) if (root / "scene.json").exists() else {}
    current.update(values)
    tmp = root / "scene.tmp"
    tmp.write_text(json.dumps(current, ensure_ascii=False))
    tmp.replace(root / "scene.json")
    return current


def clean_scratch(root):
    for folder in ("sources", "extract", "train", "models", "images"):
        shutil.rmtree(root / folder, ignore_errors=True)
    for file in root.glob("tracks.db*"):
        file.unlink(missing_ok=True)


class Worker:
    """All control operations happen on one ASGI event loop, with no awaits inside."""

    def __init__(self):
        self.process = None
        self.root = None

    def start(self, root):
        self.collect()
        if self.process is not None:
            raise RuntimeError("Es läuft bereits eine Berechnung.")
        with (root / "process.log").open("wb") as stream:
            self.process = subprocess.Popen(
                [sys.executable, "-m", "raumspur.pipeline", str(root)],
                cwd=BASE,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.root = root

    def collect(self):
        if self.process is not None and self.process.poll() is not None:
            if state(self.root)["stage"] not in TERMINAL:
                update(
                    self.root,
                    stage="error",
                    message="Berechnung abgebrochen. Details stehen in process.log im Szenenordner.",
                )
            clean_scratch(self.root)
            self.process = self.root = None

    def cancel(self):
        self.collect()
        if self.process is None:
            return
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        except ProcessLookupError:
            pass
        if state(self.root)["stage"] not in TERMINAL:
            update(
                self.root, stage="cancelled", message="Die Berechnung wurde angehalten."
            )
        self.collect()


def new_scene(title, profile, count):
    root = LIBRARY / uuid4().hex
    root.mkdir(mode=0o700, parents=True)
    update(
        root,
        id=root.name,
        title=title,
        created=time.time(),
        profile=profile,
        steps=PROFILES[profile].steps,
        sources=count,
        stage="start",
        message="Import vorbereiten",
    )
    return root
